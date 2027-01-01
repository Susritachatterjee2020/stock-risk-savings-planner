from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def start(person=None):
    at = AppTest.from_file(APP, default_timeout=60).run()
    return at.selectbox[0].select(person).run() if person else at


def metrics(at):
    return {m.label: m.value for m in at.metric}


@pytest.mark.parametrize("person", ["Maya", "The Lopez family", "Ruth"])
def test_examples_show_a_full_plan(person):
    at = start(person)
    assert not at.exception and not at.error
    assert metrics(at)["Chance of reaching it"].endswith("%")


def test_changing_a_number_changes_the_plan():
    at = start()
    assert metrics(at)["Left over each month"] == "500"
    at.number_input(key="Maya-wants").set_value(500).run()
    assert metrics(at)["Left over each month"] == "750" and not at.exception


def test_overspending_is_explained_and_can_be_fixed():
    at = start("Sam")
    assert "250 a month more" in at.error[0].value and not at.metric
    at.number_input(key="Sam-wants").set_value(450).run()
    assert not at.error and metrics(at)["High-interest debt gone"] == "Month 22"


def test_risk_answers_change_the_level():
    at = start()
    level = lambda: next(s.value for s in at.subheader if s.value.startswith("Risk level"))
    assert level() == "Risk level: Growth"
    at.radio(key="Maya-sell").set_value("Sell to stop the loss").run()
    assert level() == "Risk level: Cautious"


def test_zero_income_and_empty_person_do_not_crash():
    at = start("Ruth")
    for field in ("income", "essentials", "wants", "savings"):
        at.number_input(key=f"Ruth-{field}").set_value(0)
    at.run()
    assert not at.exception


def test_impossible_debt_is_explained_in_place_of_the_plan(monkeypatch):
    from dataclasses import replace

    from pipeline import savings_planner as pl
    bad = replace(pl.MAYA, debts=[pl.Debt("Credit card", 4000, 0.22, 120)])
    bad.debts[0].min_payment = 50
    monkeypatch.setattr(pl, "PEOPLE", [bad])
    at = start()
    assert "does not cover the monthly interest of 73" in at.error[0].value
    assert not at.metric and not at.exception
