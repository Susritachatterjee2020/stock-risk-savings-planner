from dataclasses import replace

import numpy as np
import pytest

from pipeline import savings_planner as pl
from pipeline.savings_planner import Debt, Goal, Person


def person(**kw):
    base = dict(name="X", about="", income=3000, essentials=1000, wants=1000, savings=0, income_is_steady=True,
                dependents=0, max_loss=0.5, would_sell=False)
    return Person(**(base | kw))


def test_steps_happen_in_order():
    p = person(debts=[Debt("card", 2000, 0.24, 100)])
    s = pl.first_steps(p, 12)  # 900 spare a month
    # Month 1 builds the starter fund; the card only gets its minimum
    assert s["fund"][0] == 900 and s["extra_debt"][0] == 0
    assert s["debt"][0] == pytest.approx(2000 * 1.02 - 100)
    # Month 2: 100 completes the starter fund, 800 goes to the card
    assert s["fund"][1] == 1000 and s["extra_debt"][1] == pytest.approx(800)
    full, clear = s["fund_full_month"], s["debt_free_month"]
    assert clear < full and s["full_fund"] == 3000
    assert (s["for_goals"][:full - 1] == 0).all() and s["for_goals"][-1] == pytest.approx(1000)


def test_most_expensive_debt_first_and_cheap_debt_waits():
    p = person(savings=1000, debts=[Debt("a", 3000, 0.10, 50), Debt("b", 3000, 0.25, 70), Debt("loan", 9000, 0.04, 80)])
    s = pl.first_steps(p, 60)
    only_b = pl.first_steps(replace(p, debts=p.debts[1:]), 60)
    assert s["extra_debt"][0] == pytest.approx(800) and s["interest"] > only_b["interest"]
    assert s["extra_debt"].sum() < 6000  # the 4% loan never gets extra


@pytest.mark.parametrize("p", [x for x in pl.PEOPLE if pl.budget(x)["left over"] >= 0], ids=lambda p: p.name)
def test_no_money_appears_or_disappears(p):
    plan, s = pl.make_plan(p), None
    s, n = plan["steps"], len(plan["steps"]["fund"])
    money_in = n * (p.income - p.essentials - p.wants) + p.savings
    debt_paid = sum(d.balance for d in p.debts) + s["interest"] - s["debt"][-1]
    used = np.zeros(n)
    for g in plan["goals"]:
        used[:g["months"]] += g["deposits"]
        assert (g["deposits"] >= -1e-6).all()
    assert (used <= s["for_goals"] + 0.01).all()  # never spends the same money twice
    assert money_in == pytest.approx(s["fund"][-1] + debt_paid + used.sum() + plan["unused"].sum(), abs=1)


def test_extra_savings_pay_costly_debt_but_keep_a_starter_fund():
    s = pl.first_steps(person(savings=5000, debts=[Debt("card", 2000, 0.24, 100)]), 6)
    assert s["debt_free_month"] == 1 and s["fund"].min() >= 1000


def test_risk_level_takes_the_most_cautious_answer():
    level = lambda **kw: pl.LEVELS[pl.risk_level(person(**kw))[0]]
    assert [level(max_loss=x) for x in (.05, .15, .30, .45)] == pl.LEVELS
    assert level(would_sell=True) == "Cautious"
    assert level(income_is_steady=False) == "Balanced"
    assert level(max_loss=.05, would_sell=True) == "Cash only"
    assert [pl.level_for_time(3, y) for y in (1, 4, 7, 20)] == [0, 1, 2, 3]
    assert pl.level_for_time(1, 20) == 1


def test_cash_goal_matches_hand_calculation():
    g = pl.fund_goal(Goal("trip", 2400, 2), 3, np.full(24, 500.0), 0)
    r = 1.025 ** (1 / 12)
    need = 2400 * 1.025 ** 2 / sum(r ** k for k in range(1, 25))
    assert g["deposits"] == pytest.approx(np.full(24, need), abs=0.01) and g["chance"] == 1


def test_funded_goal_succeeds_about_as_often_as_promised():
    for years in (7, 15, 30):
        g = pl.fund_goal(Goal("x", 100000, years), 3, np.full(years * 12, 5000.0), 0)
        assert g["on_track"] and g["chance"] == pytest.approx(pl.CONFIDENCE, abs=0.04)


def test_shortfall_is_reported_and_the_fix_works():
    money = np.full(120, 100.0)
    g = pl.fund_goal(Goal("x", 50000, 10), 2, money, 0)
    assert not g["on_track"] and g["chance"] < 0.1
    fixed = pl.fund_goal(Goal("x", 50000, 10), 2, money + g["extra_needed"] + 1, 0)
    assert fixed["on_track"]
    later = pl.fund_goal(Goal("x", 9000, 5), 1, money, 0)
    assert later["extra_months"] and not later["on_track"]
    assert pl.fund_goal(Goal("x", 9000, 5 + later["extra_months"] / 12), 1, money, 0)["on_track"]
    small = pl.fund_goal(Goal("x", 50000 * g["safe_amount"] / g["target"] * .97, 10), 2, money, 0)
    assert small["on_track"]


def test_balance_paths_end_where_the_plan_does():
    g = pl.fund_goal(Goal("x", 30000, 8), 3, np.full(96, 900.0), 1000)
    path = pl.simulate_balance(g, 3, seed=5)
    assert path[:, -1] == pytest.approx(pl.growth(3, 96, 5) @ g["deposits"])


def test_first_goal_has_priority():
    a, b = Goal("a", 12000, 5), Goal("b", 12000, 5)
    one, two = (pl.make_plan(person(goals=g, wants=1700))["goals"] for g in ([a, b], [b, a]))
    assert one[0]["chance"] > one[1]["chance"] and two[0]["goal"].name == "b"
    assert two[0]["chance"] == one[0]["chance"]


def test_overspending_gets_no_plan():
    plan = pl.make_plan(pl.SAM)
    assert not plan["ok"] and plan["goals"] == [] and "250" in pl.report(plan)
    with pytest.raises(ValueError, match="higher than income"):
        pl.first_steps(pl.SAM, 12)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="never ends"):
        person(debts=[Debt("card", 10000, 0.24, 150)])
    with pytest.raises(ValueError):
        person(income=-1)
    with pytest.raises(ValueError):
        person(goals=[Goal("x", 100, 0)])
