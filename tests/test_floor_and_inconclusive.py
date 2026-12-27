# SPDX-License-Identifier: Apache-2.0
"""MIN_SAMPLE_N_FLOOR = 250 per arm per cell; below it a cell is INCONCLUSIVE with no estimate.

The helper gives every case one sentence line on one statute, so each case is one case-statute unit.
"""

from __future__ import annotations

import pytest
from helpers import Tables, cells
from trial_penalty_method import MIN_SAMPLE_N_FLOOR, build_report
from trial_penalty_method.fixture import generate
from trial_penalty_method.report import build_report_from_units


def _report(n_plea: int, n_trial: int) -> dict:
    t = Tables()
    t.add_cases(n_plea, method="plea", years=4.0, life_every=50)
    t.add_cases(n_trial, method="trial", years=9.0, life_every=20)
    return build_report(**t.as_kwargs())


def test_floor_constant_is_250() -> None:
    assert MIN_SAMPLE_N_FLOOR == 250


@pytest.mark.parametrize("outcome", ["finite_sentence_years", "life_death_share"])
def test_249_in_one_arm_is_inconclusive(outcome: str) -> None:
    # Life cases are excluded from the finite-term arm, so give the finite outcome
    # exactly 249 finite cases in the trial arm and the share outcome 249 cases.
    if outcome == "life_death_share":
        rep = _report(400, 249)
    else:
        t = Tables()
        t.add_cases(400, method="plea")
        t.add_cases(249, method="trial")
        t.add_cases(10, method="trial", life_every=1)  # 259 trial cases, 249 finite
        rep = build_report(**t.as_kwargs())
    (cell,) = cells(rep, dimension="all", outcome=outcome)
    assert cell["status"] == "INCONCLUSIVE"
    assert cell["estimate"] is None


@pytest.mark.parametrize("outcome", ["finite_sentence_years", "life_death_share"])
def test_250_in_both_arms_is_ok(outcome: str) -> None:
    rep = _report(250, 250) if outcome == "life_death_share" else None
    if rep is None:
        t = Tables()
        t.add_cases(250, method="plea")
        t.add_cases(250, method="trial", years=8.0)
        rep = build_report(**t.as_kwargs())
    (cell,) = cells(rep, dimension="all", outcome=outcome)
    assert cell["status"] == "OK"
    assert cell["estimate"] is not None


def _all_arm_counts(rep: dict) -> list[dict]:
    return [arm for c in rep["cells"] for arm in c["arms"].values()] + [
        arm
        for c in rep["group_contrasts"]
        for side in c["sides"].values()
        for arm in side.values()
    ]


def test_an_arm_below_the_floor_shows_its_size_and_no_outcome_count() -> None:
    t = Tables()
    for race, n_trial in (("Synthetic Group A", 250), ("Synthetic Group B", 249)):
        t.add_cases(300, method="plea", race=race, life_every=50)
        t.add_cases(n_trial, method="trial", race=race, life_every=10)
    rep = build_report(**t.as_kwargs())
    assert rep["group_contrasts"]
    seen = set()
    for arm in _all_arm_counts(rep):
        seen.add(arm["n_units"])
        outcome_counts = (arm["n_life_death"], arm["n_finite_term"])
        assert arm["n_lines"] is not None
        if arm["n_units"] < 250:
            assert outcome_counts == (None, None)
        else:
            assert None not in outcome_counts
            assert sum(outcome_counts) == arm["n_units"]
    assert {249, 250} <= seen


def test_a_raised_floor_also_covers_the_outcome_counts() -> None:
    t = Tables()
    t.add_cases(300, method="plea")
    t.add_cases(300, method="trial")
    rep = build_report(**t.as_kwargs(), floor=301)
    assert {arm["n_life_death"] for arm in _all_arm_counts(rep)} == {None}


def test_finite_floor_counts_finite_terms_not_cases() -> None:
    t = Tables()
    t.add_cases(300, method="plea")
    t.add_cases(260, method="trial", life_every=5)  # 52 life cases -> 208 finite
    rep = build_report(**t.as_kwargs())
    (finite,) = cells(rep, dimension="all", outcome="finite_sentence_years")
    (share,) = cells(rep, dimension="all", outcome="life_death_share")
    assert finite["arms"]["trial"]["n_finite_term"] == 208
    assert finite["status"] == "INCONCLUSIVE"
    assert share["status"] == "OK"  # 260 trial units clear the floor on n_units


def test_floor_applies_per_group_not_per_stratum() -> None:
    t = Tables()
    t.add_cases(300, method="plea", race="Synthetic Group A")
    t.add_cases(300, method="trial", race="Synthetic Group A")
    t.add_cases(300, method="plea", race="Synthetic Group B")
    t.add_cases(100, method="trial", race="Synthetic Group B")
    rep = build_report(**t.as_kwargs())
    a = cells(rep, dimension="race", group="Synthetic Group A")
    b = cells(rep, dimension="race", group="Synthetic Group B")
    assert {c["status"] for c in a} == {"OK"}
    assert {c["status"] for c in b} == {"INCONCLUSIVE"}


def test_floor_cannot_be_lowered() -> None:
    t = Tables()
    t.add_cases(5, method="plea")
    with pytest.raises(ValueError):
        build_report(**t.as_kwargs(), floor=249)


@pytest.mark.parametrize("floor", [float("nan"), float("inf"), 300.5, "300"])
def test_floor_must_be_an_integer(floor: object) -> None:
    # NaN compares False against everything, so `floor < 250` let it through and
    # every later `n < floor` was False too: each cell read OK however small it
    # was. The report schema types min_sample_n_floor as an integer.
    t = Tables()
    t.add_cases(5, method="plea")
    t.add_cases(5, method="trial")
    with pytest.raises(ValueError, match="min_sample_n_floor"):
        build_report(**t.as_kwargs(), floor=floor)
    with pytest.raises(ValueError, match="min_sample_n_floor"):
        build_report_from_units([], [], floor=floor)


def test_floor_may_be_raised() -> None:
    rep = _report(300, 300)
    assert {c["status"] for c in rep["cells"]} == {"OK"}
    t = Tables()
    t.add_cases(300, method="plea", years=4.0, life_every=50)
    t.add_cases(300, method="trial", years=9.0, life_every=20)
    raised = build_report(**t.as_kwargs(), floor=301)
    assert raised["min_sample_n_floor"] == 301
    assert {c["status"] for c in raised["cells"]} == {"INCONCLUSIVE"}


def test_no_inconclusive_cell_anywhere_carries_an_estimate() -> None:
    rep = build_report(**generate())
    statuses = {c["status"] for c in rep["cells"]}
    assert statuses == {"OK", "INCONCLUSIVE"}  # the fixture exercises both
    for c in rep["cells"]:
        if c["status"] == "INCONCLUSIVE":
            assert c["estimate"] is None
        else:
            arms = c["arms"]
            key = c["floor_applies_to"]
            assert arms["plea"][key] >= 250 and arms["trial"][key] >= 250
