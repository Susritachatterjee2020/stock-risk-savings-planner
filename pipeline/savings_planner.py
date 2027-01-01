"""A savings planner made of plain rules and a simulation. No machine learning.

For learning with made-up people, not financial advice. Order in which spare money is used:
  1. a starter emergency fund (one month of essentials)
  2. debts with high interest, the most expensive first
  3. the full emergency fund
  4. goals, in the person's own order
"""
from dataclasses import dataclass, field, replace

import numpy as np

# ---- Assumptions: all editable, and none of them a forecast ----
INFLATION = 0.025
# (typical yearly growth, yearly volatility). Stocks are set well below 2011-2024, which was unusually good.
STOCKS, BONDS, CASH = (0.06, 0.16), (0.035, 0.06), (0.025, 0.0)
STOCK_BOND_CORR = 0.1
CRASH_STOCKS = -0.50       # roughly the fall of 2007-2009
HIGH_INTEREST = 0.08       # above this, paying debt beats the growth assumed for stocks
CONFIDENCE = 0.75          # goals are funded to succeed in 75% of simulated futures
N_SIMS = 3000

LEVELS = ["Cash only", "Cautious", "Balanced", "Growth"]
STOCK_SHARE = [0.0, 0.30, 0.60, 0.85]                          # the rest is bonds
RISK_GROUPS = [[], ["Low"], ["Low", "Medium"], ["Low", "Medium", "High"]]  # from the risk model
HORIZONS = [(3, 0), (5, 1), (10, 2), (float("inf"), 3)]        # years left -> highest level allowed


@dataclass
class Debt:
    name: str
    balance: float
    rate: float          # yearly, 0.22 = 22%
    min_payment: float


@dataclass
class Goal:
    name: str
    amount: float        # in today's money
    years: float


@dataclass
class Person:
    name: str
    about: str
    income: float        # per month, after tax
    essentials: float    # rent, food, bills, transport; not debt payments
    wants: float
    savings: float
    income_is_steady: bool
    dependents: int
    max_loss: float      # largest fall they say they could sit through, 0.30 = 30%
    would_sell: bool     # would they sell after a big fall?
    debts: list[Debt] = field(default_factory=list)
    goals: list[Goal] = field(default_factory=list)   # most important first

    def __post_init__(self):
        amounts = [self.income, self.essentials, self.wants, self.savings, self.max_loss]
        amounts += [x for d in self.debts for x in (d.balance, d.rate, d.min_payment)]
        if min(amounts) < 0 or any(g.amount <= 0 or g.years <= 0 for g in self.goals):
            raise ValueError("amounts cannot be negative, and goals need an amount and a time")
        for d in self.debts:
            if d.balance and d.min_payment <= d.balance * d.rate / 12:
                raise ValueError(f"{d.name}: a payment of {d.min_payment:,.0f} does not cover the monthly interest of "
                                 f"{d.balance * d.rate / 12:,.0f}, so the debt never ends")


# ---- Budget ----
def budget(p: Person) -> dict[str, float]:
    debt = sum(d.min_payment for d in p.debts)
    return {"income": p.income, "essentials": p.essentials, "debt payments": debt, "wants": p.wants,
            "left over": p.income - p.essentials - debt - p.wants}


def emergency_months(p: Person) -> tuple[int, str]:
    if not p.income_is_steady:
        return 6, "income goes up and down"
    if p.dependents:
        return 6, "other people depend on this income"
    return 3, "income is steady and nobody depends on it"


# ---- Risk ----
def risk_level(p: Person) -> tuple[int, list[str]]:
    """The most cautious answer wins. Goals lower it further when time is short."""
    level = max(i for i, s in enumerate(STOCK_SHARE) if s * -CRASH_STOCKS <= p.max_loss + 1e-9)
    why = [f"could sit through a {p.max_loss:.0%} fall: {LEVELS[level]}"]
    if p.would_sell and level > 1:
        level = 1
        why.append("would sell after a big fall, which locks in the loss: lowered to Cautious")
    if not p.income_is_steady and level > 2:
        level = 2
        why.append("income is not steady: lowered to Balanced")
    return level, why


def level_for_time(level: int, years_left: float) -> int:
    return min(level, next(cap for limit, cap in HORIZONS if years_left < limit))


def mix_stats(level: int) -> tuple[float, float]:
    """Typical yearly growth and volatility of a mix."""
    if level == 0:
        return CASH
    s, b = STOCK_SHARE[level], 1 - STOCK_SHARE[level]
    vol = np.sqrt((s * STOCKS[1]) ** 2 + (b * BONDS[1]) ** 2 + 2 * s * b * STOCK_BOND_CORR * STOCKS[1] * BONDS[1])
    return s * STOCKS[0] + b * BONDS[0], float(vol)


# ---- Debts and emergency fund, month by month ----
def first_steps(p: Person, months: int) -> dict:
    """Follow steps 1-3 and return what is left for goals each month."""
    spare = budget(p)["left over"]
    if spare < 0:
        raise ValueError("spending is higher than income; fix the budget first")
    balance = [d.balance for d in p.debts]
    costly = sorted((i for i, d in enumerate(p.debts) if d.rate > HIGH_INTEREST), key=lambda i: -p.debts[i].rate)
    full = emergency_months(p)[0] * p.essentials
    fund, interest = p.savings, 0.0
    out = {"debt": [], "costly_debt": [], "fund": [], "for_goals": [], "extra_debt": [], "from_savings": 0.0}
    for t in range(months):
        money = spare
        for i, d in enumerate(p.debts):
            charge = balance[i] * d.rate / 12
            interest += charge
            balance[i] += charge
            pay = min(d.min_payment, balance[i])
            balance[i] -= pay
            money += d.min_payment - pay   # payments that have ended become spare money
        owing = any(balance[i] > 0.005 for i in costly)
        keep = p.essentials if owing else full
        if fund > keep:                    # savings above the target are put to work
            released, fund = fund - keep, keep
            money += released
            if not owing:
                out["from_savings"] += released
        top_up = min(money, max(0.0, p.essentials - fund))
        fund, money = fund + top_up, money - top_up
        extra = 0.0
        for i in costly:
            pay = min(money, balance[i])
            balance[i], money, extra = balance[i] - pay, money - pay, extra + pay
        if all(balance[i] <= 0.005 for i in costly):
            top_up = min(money, max(0.0, full - fund))
            fund, money = fund + top_up, money - top_up
        for k, v in (("debt", sum(balance)), ("costly_debt", sum(balance[i] for i in costly)), ("fund", fund), ("for_goals", money), ("extra_debt", extra)):
            out[k].append(v)
    out = {k: np.array(v) if isinstance(v, list) else v for k, v in out.items()}

    def first(ok):
        return int(np.argmax(ok)) + 1 if ok.any() else None

    return out | {"interest": interest, "full_fund": full,
                  "fund_full_month": first(out["fund"] >= full - 0.005),
                  "costly_debt_gone_month": first(out["costly_debt"] <= 0.005) if costly else 0,
                  "debt_free_month": first(out["debt"] <= 0.005) if p.debts else 0}


# ---- Goals ----
def growth(level: int, months: int, seed: int) -> np.ndarray:
    """What 1 put in at the start of each month is worth at the deadline: simulations x months.

    The mix moves towards cash as the deadline gets close.
    """
    z = np.random.default_rng(seed).standard_normal((N_SIMS, months))
    stats = [mix_stats(level_for_time(level, (months - t) / 12)) for t in range(months)]
    typical, vol = np.array(stats).T
    monthly = np.log1p(typical) / 12 + vol / 12 ** 0.5 * z
    return np.exp(np.cumsum(monthly[:, ::-1], axis=1)[:, ::-1])


def _smallest(ok, high: float) -> float | None:
    """Smallest amount for which ok(amount) is true, to the nearest cent."""
    if not ok(high):
        return None
    low = 0.0
    if ok(low):
        return low
    while high - low > 0.005:
        mid = (low + high) / 2
        low, high = (low, mid) if ok(mid) else (mid, high)
    return high


def fund_goal(goal: Goal, level: int, money: np.ndarray, lump: float, seed: int = 0) -> dict:
    """Decide the deposits for one goal from the money still available each month.

    `money` includes `lump` in its first month: savings beyond the emergency fund.
    """
    months = max(1, round(goal.years * 12))
    target = goal.amount * (1 + INFLATION) ** goal.years
    grow, free = growth(level, months, seed), money[:months].copy()
    free[0] -= lump

    def deposits(monthly, first=0.0):
        d = np.minimum(monthly, free)
        d[0] += first
        return d

    def enough(d):
        return (grow @ d >= target).mean() >= CONFIDENCE

    first = _smallest(lambda x: enough(deposits(0, x)), lump)
    first = lump if first is None else first
    monthly = _smallest(lambda x: enough(deposits(x, first)), max(free.max(), 0.01))
    plan = deposits(free.max() if monthly is None else monthly, first)

    # Judge the plan on futures that were not used to choose it
    final = growth(level, months, seed + 1000) @ plan
    out = {"goal": goal, "months": months, "target": target, "deposits": plan, "first": first,
           "start_level": level_for_time(level, goal.years), "chance": float((final >= target).mean()),
           "typical": float(np.median(final)), "safe_amount": float(np.quantile(final, 1 - CONFIDENCE)),
           "on_track": monthly is not None, "extra_needed": 0.0, "extra_months": 0}
    if monthly is None:
        out["extra_needed"] = _smallest(lambda x: enough(plan + x), target)
        out["extra_months"] = _extra_months(goal, level, money, seed)
    return out


def _extra_months(goal: Goal, level: int, money: np.ndarray, seed: int) -> int | None:
    """How much longer the goal needs with the same money, in steps of 3 months, up to 10 years."""
    months = round(goal.years * 12)
    for more in range(3, 121, 3):
        n = months + more
        saved = np.pad(money, (0, max(0, n - len(money))), mode="edge")[:n]
        target = goal.amount * (1 + INFLATION) ** (n / 12)
        if (growth(level, n, seed) @ saved >= target).mean() >= CONFIDENCE:
            return more
    return None


def simulate_balance(result: dict, level: int, seed: int = 2000) -> np.ndarray:
    """Value of a goal's money at the end of each month: simulations x months."""
    grow = growth(level, result["months"], seed)
    step = grow / np.c_[grow[:, 1:], np.ones(len(grow))]  # growth within each single month
    out, now = np.empty_like(step), np.zeros(len(step))
    for t, d in enumerate(result["deposits"]):
        now = (now + d) * step[:, t]
        out[:, t] = now
    return out


def make_plan(p: Person) -> dict:
    money = budget(p)
    level, why = risk_level(p)
    plan = {"person": p, "budget": money, "level": level, "level_why": why, "emergency": emergency_months(p),
            "ok": money["left over"] >= 0, "goals": []}
    if not plan["ok"]:
        return plan
    horizon = max([120] + [round(g.years * 12) for g in p.goals])
    steps = first_steps(p, horizon)
    left, lump = steps["for_goals"].copy(), min(steps["from_savings"], steps["for_goals"][0])
    for i, g in enumerate(p.goals):
        result = fund_goal(g, level, left, lump, seed=i)
        left[:result["months"]] -= result["deposits"]
        lump = max(0.0, lump - result["first"])
        plan["goals"].append(result)
    return plan | {"steps": steps, "unused": np.maximum(left, 0)}


def report(plan: dict) -> str:
    """The plan in plain words."""
    p, b = plan["person"], plan["budget"]
    months, reason = plan["emergency"]
    text = [f"{p.name.upper()} - {p.about}", "",
            f"Budget: {b['income']:,.0f} in, {b['income'] - b['left over']:,.0f} out, {b['left over']:,.0f} left over each month."]
    if not plan["ok"]:
        return "\n".join(text + [
            f"Spending is {-b['left over']:,.0f} a month more than income, so there is nothing to plan with yet.",
            f"First step: free up at least {-b['left over']:,.0f} a month. Wants are {b['wants']:,.0f}."])
    s = plan["steps"]
    when = lambda m: "not within this plan" if m is None else "already done" if m == 0 else f"month {m}"
    text.append(f"Emergency fund: {s['full_fund']:,.0f} ({months} months, because {reason}). Full: {when(s['fund_full_month'])}.")
    if s["costly_debt_gone_month"]:
        text.append(f"High-interest debt gone: {when(s['costly_debt_gone_month'])}.")
    if p.debts:
        text.append(f"All debt gone: {when(s['debt_free_month'])}, after {s['interest']:,.0f} of interest.")
    text.append(f"Risk level: {LEVELS[plan['level']]} ({'; '.join(plan['level_why'])}).")
    for g in plan["goals"]:
        paid = g["deposits"][1:]
        usual = np.median(paid[paid > 0.5]) if (paid > 0.5).any() else 0
        start = int(np.argmax(g["deposits"] > 0.5)) + 1
        put = [f"{g['first']:,.0f} from savings"] if g["first"] > 0.5 else []
        put += [f"about {usual:,.0f} a month from month {start}"] if usual else []
        text += ["", f"Goal: {g['goal'].name}, {g['goal'].amount:,.0f} in {g['goal'].years:g} years "
                     f"({g['target']:,.0f} after inflation)",
                 f"  Starts as: {LEVELS[g['start_level']]}. "
                 + (f"Put in {', then '.join(put)}." if put else "No money is free in time: earlier steps come first."),
                 f"  Chance of reaching it: {g['chance']:.0%}."]
        if not g["on_track"]:
            smaller = g["safe_amount"] / g["target"] * g["goal"].amount
            fixes = [f"{g['extra_needed']:,.0f} more a month from today"]
            fixes += [f"{g['extra_months']} more months"] if g["extra_months"] else []
            fixes += [f"a smaller goal of about {smaller:,.0f} in today's money"] if smaller > 0.5 else []
            text.append(f"  Not on track. Any one of these would fix it: {'; or '.join(fixes)}.")
    return "\n".join(text)


# ---- Made-up people ----
MAYA = Person("Maya", "24, first job, credit card debt", income=3200, essentials=1700, wants=750, savings=1500,
              income_is_steady=True, dependents=0, max_loss=0.45, would_sell=False,
              debts=[Debt("Credit card", 4000, 0.22, 120), Debt("Student loan", 12000, 0.05, 130)],
              goals=[Goal("Home deposit", 30000, 7)])
LOPEZ = Person("The Lopez family", "two parents, two children", income=7200, essentials=4000, wants=1200, savings=14000,
               income_is_steady=True, dependents=2, max_loss=0.30, would_sell=False,
               debts=[Debt("Car loan", 9000, 0.07, 280)],
               goals=[Goal("College fund", 60000, 12), Goal("Retirement pot", 500000, 27)])
RUTH = Person("Ruth", "59, close to retirement", income=5200, essentials=2600, wants=1100, savings=45000,
              income_is_steady=True, dependents=0, max_loss=0.15, would_sell=True,
              goals=[Goal("New roof", 12000, 2), Goal("Retirement top-up", 120000, 6)])
SAM = Person("Sam", "31, freelancer, spends more than they earn", income=2900, essentials=2000, wants=950, savings=600,
             income_is_steady=False, dependents=0, max_loss=0.50, would_sell=False,
             debts=[Debt("Credit card", 6500, 0.24, 200)], goals=[Goal("New laptop", 1800, 3)])
SAM_TRIMMED = replace(SAM, name="Sam, after trimming", about="same person, wants cut from 950 to 450", wants=450)
PEOPLE = [MAYA, LOPEZ, RUTH, SAM, SAM_TRIMMED]

if __name__ == "__main__":
    print(f"\n\n{'-' * 70}\n\n".join(report(make_plan(p)) for p in PEOPLE))
