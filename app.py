"""Local savings planner. Start it with: python -m streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pipeline import config
from pipeline import savings_planner as pl

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
EXAMPLES = {p.name: p for p in pl.PEOPLE if p is not pl.SAM_TRIMMED}
LOSSES = {"Less than 15%": 0.10, "About 15%": 0.15, "About 30%": 0.30, "45% or more": 0.45}

st.set_page_config(page_title="Savings planner", page_icon=":material/savings:", layout="wide")


def read_rows(table: pd.DataFrame, what: str) -> list[list]:
    """Complete rows of an editable table. Says so when a half-filled row is skipped."""
    rows = table.dropna(how="all")
    numbers = rows.iloc[:, 1:]
    complete = rows[numbers.notna().all(axis=1)]
    if len(complete) < len(rows):
        st.info(f"A {what} with an empty cell is not counted yet.")
    return [[(r[0] if isinstance(r[0], str) and r[0].strip() else what.capitalize()), *map(float, r[1:])]
            for r in complete.itertuples(index=False)]


def ask() -> pl.Person | str:
    """Show the form and return the person, or what is wrong with the numbers."""
    name = st.selectbox("Start from a made-up person, then change anything", list(EXAMPLES))
    e = EXAMPLES[name]
    key = lambda field: f"{name}-{field}"   # a new person gets fresh fields

    st.subheader("Each month")
    a, b = st.columns(2)
    money = dict(min_value=0, step=50)
    income = a.number_input("Income after tax", value=int(e.income), key=key("income"), **money)
    essentials = b.number_input("Essentials", value=int(e.essentials), key=key("essentials"), **money,
                                help="Rent, food, bills, transport. Leave out debt payments.")
    wants = a.number_input("Wants", value=int(e.wants), key=key("wants"), **money,
                           help="Eating out, hobbies, holidays, subscriptions.")
    savings = b.number_input("Savings you have now", value=int(e.savings), key=key("savings"), **money)
    steady = a.checkbox("My income is steady", value=e.income_is_steady, key=key("steady"))
    depend = b.checkbox("Others depend on my income", value=e.dependents > 0, key=key("dependents"))

    st.subheader("Debts")
    number = st.column_config.NumberColumn
    debts = st.data_editor(
        pd.DataFrame([[d.name, d.balance, d.rate * 100, d.min_payment] for d in e.debts],
                     columns=["Debt", "Balance", "Rate %", "Payment"]).astype(
            {"Debt": "object", "Balance": float, "Rate %": float, "Payment": float}),
        num_rows="dynamic", hide_index=True, width="stretch", key=key("debts"),
        column_config={"Balance": number(min_value=0, format="localized", width=70),
                       "Rate %": number(min_value=0, max_value=100, help="Yearly interest", width=60),
                       "Payment": number(min_value=0, format="localized", help="Paid each month", width=70)})
    debt_rows = read_rows(debts, "debt")

    st.subheader("Goals, most important first")
    goals = st.data_editor(
        pd.DataFrame([[g.name, g.amount, g.years] for g in e.goals], columns=["Goal", "Amount today", "Years"]).astype(
            {"Goal": "object", "Amount today": float, "Years": float}),
        num_rows="dynamic", hide_index=True, width="stretch", key=key("goals"),
        column_config={"Amount today": number(min_value=1, format="localized", help="What it would cost today"),
                       "Years": number(min_value=0.5, max_value=40, step=0.5)})
    goal_rows = read_rows(goals, "goal")

    st.subheader("Feelings about risk")
    default = min(LOSSES, key=lambda k: abs(LOSSES[k] - e.max_loss))
    loss = st.select_slider("The biggest fall in your investments you could sit through", list(LOSSES),
                            value=default, key=key("loss"))
    sell = st.radio("If they fell that much, you would", ["Wait for a recovery", "Sell to stop the loss"],
                    index=int(e.would_sell), key=key("sell"))
    try:
        return pl.Person(
            name=name, about="your plan", income=income, essentials=essentials, wants=wants, savings=savings,
            income_is_steady=steady, dependents=int(depend), max_loss=LOSSES[loss], would_sell=sell.startswith("Sell"),
            debts=[pl.Debt(n, bal, rate / 100, pay) for n, bal, rate, pay in debt_rows],
            goals=[pl.Goal(n, amount, years) for n, amount, years in goal_rows])
    except ValueError as error:
        return str(error)


def month_text(m: int | None) -> str:
    return "Not in this plan" if m is None else "Nothing owed" if m == 0 else "Now" if m == 1 else f"Month {m}"


def steps_chart(plan: dict) -> alt.Chart:
    s = plan["steps"]
    ends = [g["months"] for g in plan["goals"]] + [s["fund_full_month"] or 120, s["costly_debt_gone_month"] or 0]
    n = min(len(s["fund"]), max(24, *ends))
    put = sum((np.pad(g["deposits"], (0, max(0, n - g["months"])))[:n] for g in plan["goals"]), np.zeros(n))
    lines = {"Emergency fund": s["fund"][:n], "Put aside for goals": put.cumsum()}
    colors = {"Emergency fund": BLUE, "Put aside for goals": AQUA, "High-interest debt": ORANGE}
    if s["costly_debt"][0] > 0 or s["costly_debt_gone_month"]:
        lines["High-interest debt"] = s["costly_debt"][:n]
    data = pd.DataFrame(lines).assign(Month=range(1, n + 1)).melt("Month", var_name="Line", value_name="Amount")
    return alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=alt.X("Month:Q", axis=alt.Axis(values=list(range(0, n + 1, 12)), grid=False)),
        y=alt.Y("Amount:Q", title=None, axis=alt.Axis(format=",.0f")),
        color=alt.Color("Line:N", scale=alt.Scale(domain=list(lines), range=[colors[k] for k in lines]),
                        legend=alt.Legend(orient="top", title=None, columns=2)),
        tooltip=["Line", "Month", alt.Tooltip("Amount:Q", format=",.0f")]).properties(height=260)


def goal_chart(goal: dict, level: int) -> alt.LayerChart:
    q = np.percentile(pl.simulate_balance(goal, level), [5, 25, 50, 75, 95], axis=0)
    d = pd.DataFrame(q.T, columns=["low", "q1", "typical", "q3", "high"]).assign(Year=np.arange(1, q.shape[1] + 1) / 12)
    base = alt.Chart(d).encode(x=alt.X("Year:Q", axis=alt.Axis(grid=False), scale=alt.Scale(nice=False)))
    tips = [alt.Tooltip("Year:Q", format=".1f")] + [
        alt.Tooltip(f"{c}:Q", title=t, format=",.0f") for c, t in
        (("low", "Bad luck (1 in 20)"), ("typical", "Typical"), ("high", "Good luck (1 in 20)"))]
    axis = alt.Axis(format=",.0f")
    return alt.layer(
        base.mark_area(color=BLUE, opacity=.12).encode(y=alt.Y("low:Q", title=None, axis=axis), y2="high:Q", tooltip=tips),
        base.mark_area(color=BLUE, opacity=.25).encode(y="q1:Q", y2="q3:Q", tooltip=tips),
        base.mark_line(color=BLUE, strokeWidth=2).encode(y="typical:Q", tooltip=tips),
        alt.Chart(pd.DataFrame({"y": [goal["target"]]})).mark_rule(color=GREY, strokeDash=[6, 4], strokeWidth=1.5).encode(y="y:Q"),
    ).properties(height=220)


def show_goal(goal: dict, level: int) -> None:
    g = goal["goal"]
    with st.container(border=True):
        st.markdown(f"**{g.name}**: {g.amount:,.0f} in {g.years:g} years")
        paid = goal["deposits"][1:]
        monthly = float(np.median(paid[paid > 0.5])) if (paid > 0.5).any() else 0
        a, b, c = st.columns(3)
        a.metric("Chance of reaching it", f"{goal['chance']:.0%}")
        b.metric("Put in each month", f"{monthly:,.0f}")
        c.metric("From savings now", f"{goal['first']:,.0f}")
        if goal["on_track"]:
            st.success("On track", icon=":material/check_circle:")
        else:
            smaller = goal["safe_amount"] / goal["target"] * g.amount
            fixes = [f"- find {goal['extra_needed']:,.0f} more a month for this goal alone, starting now"]
            fixes += [f"- take {goal['extra_months']} more months"] if goal["extra_months"] else []
            fixes += [f"- aim for about {smaller:,.0f} instead"] if smaller > 0.5 else []
            if goal["deposits"].sum() <= 0.5:
                st.write("No money is free for this goal in time: debts, the emergency fund and goals above it come first.")
            st.warning("Not on track yet. Any one of these would fix it:\n" + "\n".join(fixes), icon=":material/warning:")
        if goal["deposits"].sum() > 0.5:
            st.altair_chart(goal_chart(goal, level), width="stretch")
            st.caption(f"Dashed line: the goal after inflation, {goal['target']:,.0f}. Dark band: the middle half of "
                       f"{pl.N_SIMS:,} simulated futures. Light band: 9 in 10. Starts as "
                       f"{pl.LEVELS[goal['start_level']]} and moves to cash near the end.")


def show_risk(plan: dict) -> None:
    level = plan["level"]
    st.subheader(f"Risk level: {pl.LEVELS[level]}")
    st.write(f"At most **{pl.STOCK_SHARE[level]:.0%} in stocks**. If stocks halved, as in 2007-2009, this mix would "
             f"fall about **{-pl.CRASH_STOCKS * pl.STOCK_SHARE[level]:.0%}**. Goals with less time use a calmer mix.")
    st.markdown("\n".join(f"- {w[0].upper() + w[1:]}" for w in plan["level_why"]))
    path = config.DATA / "risk_groups.csv"
    if path.exists():
        with st.expander("How much do single stocks swing?"):
            t = pd.read_csv(path)
            st.dataframe(pd.DataFrame({
                "Risk group": t["group"], "Stocks": t["stocks"],
                "Typical move in a month": [f"±{v / 12 ** .5:.0%}" for v in t["volatility"]],
                "Fits this risk level": ["Yes" if g in pl.RISK_GROUPS[level] else "No" for g in t["group"]]}),
                hide_index=True, width="stretch")
            st.caption(f"From this project's risk model, for {t['as_of'][0]}. It measures price swings, not which stocks "
                       "will do well. A fund that holds the whole market is a simpler choice than picking stocks.")


def show(plan: dict) -> None:
    left = plan["budget"]["left over"]
    st.subheader("Your month")
    if not plan["ok"]:
        st.error(f"Spending is **{-left:,.0f} a month more** than income. Bring this to zero first: no savings plan "
                 f"works until then. Your wants are {plan['budget']['wants']:,.0f}.", icon=":material/error:")
        return
    s = plan["steps"]
    a, b, c = st.columns(3)
    a.metric("Left over each month", f"{left:,.0f}")
    b.metric("High-interest debt gone", month_text(s["costly_debt_gone_month"]))
    c.metric("Emergency fund full", month_text(s["fund_full_month"]),
             help=f"{s['full_fund']:,.0f}: {plan['emergency'][0]} months of essentials, because {plan['emergency'][1]}.")
    st.altair_chart(steps_chart(plan), width="stretch")
    show_risk(plan)
    st.subheader("Your goals")
    if not plan["goals"]:
        st.write("Add a goal on the left to see how likely it is.")
    for goal in plan["goals"]:
        show_goal(goal, plan["level"])
    st.download_button("Download this plan as text", pl.report(plan), "savings_plan.txt", icon=":material/download:")


st.title("Savings planner")
st.caption("A learning project, not financial advice. Everything stays on this computer and nothing is saved. "
           "Use any currency, as long as it is the same everywhere.")
form, result = st.columns([2, 3], gap="large")
with form:
    person = ask()
with result:
    if isinstance(person, str):   # shown where the plan would be, so it cannot be missed
        st.error(f"Please check your numbers. {person}.", icon=":material/error:")
    else:
        show(pl.make_plan(person))
with st.expander("How it works, and what it leaves out"):
    st.markdown(f"""
Spare money goes, in order, to: one month of essentials, debts above {pl.HIGH_INTEREST:.0%} interest, an emergency fund of
3 or 6 months, and then your goals from top to bottom.

**Assumed, not forecast:** stocks grow {pl.STOCKS[0]:.0%} a year, bonds {pl.BONDS[0]:.1%}, cash {pl.CASH[0]:.1%}, and prices
rise {pl.INFLATION:.1%}. Goals aim to succeed in {pl.CONFIDENCE:.0%} of simulated futures. For goals more than 10 years
away, the chance is only a rough guide.

**Left out:** taxes, pensions, employer contributions, pay rises and fees. Talk to a qualified adviser before big decisions.
""")
