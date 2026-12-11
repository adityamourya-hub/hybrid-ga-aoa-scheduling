"""
Regression tests: the model must reproduce every deterministic number of the
report, and the algorithms must respect the fair-comparison protocol.

Run with:  python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dsm.algorithms import BudgetedObjective, aoa, ga, hybrid, run_algorithm  # noqa: E402
from dsm.exact import greedy, solve_milp  # noqa: E402
from dsm.model import Battery, Problem, household_load, search_space_size  # noqa: E402

# Table 5.3, MILP F
MILP_F = {("S1", "flat"): 0.7211, ("S1", "rules_tod"): 0.6958, ("S1", "derc_tod"): 0.7240,
          ("S2", "flat"): 0.6418, ("S2", "rules_tod"): 0.5927, ("S2", "derc_tod"): 0.6402,
          ("S3", "flat"): 0.6767, ("S3", "rules_tod"): 0.6270, ("S3", "derc_tod"): 0.6770}
# Table 5.3, greedy gap (%)
GREEDY_GAP = {("S1", "flat"): 3.31, ("S1", "rules_tod"): 1.53, ("S1", "derc_tod"): 2.65,
              ("S2", "flat"): 14.78, ("S2", "rules_tod"): 22.15, ("S2", "derc_tod"): 10.81,
              ("S3", "flat"): 12.10, ("S3", "rules_tod"): 17.25, ("S3", "derc_tod"): 7.47}


def test_search_space_and_battery():
    assert search_space_size() == 92_664_000
    assert Battery().c_deg == pytest.approx(1.5625)


@pytest.mark.parametrize("tariff,cost", [("flat", 188.65), ("rules_tod", 200.41), ("derc_tod", 187.39)])
def test_unscheduled_baseline(tariff, cost):
    b = Problem("S1", tariff).baseline()
    assert b["energy"] == pytest.approx(26.95)
    assert b["peak"] == pytest.approx(3.95)
    assert round(b["par"], 2) == 3.52
    assert b["cost"] == pytest.approx(cost, abs=0.005)
    # every unscheduled case has F = 0.5 + 0.3 = 0.80
    p = Problem("S1", tariff)
    assert p.evaluate(p.pref)[0] == pytest.approx(0.80)


@pytest.mark.parametrize("case", list(MILP_F))
def test_milp_and_greedy_match_report(case):
    p = Problem(*case)
    m = solve_milp(p)
    assert round(m["F"], 4) == MILP_F[case]
    assert m["F"] == pytest.approx(m["milp_objective"], abs=1e-9)
    if p.has_battery:
        assert (m["n_vars"], m["n_binary"]) == (223, 126)
        soc = np.array(m["soc"])
        assert soc.min() >= 0.1 - 1e-9 and soc.max() <= 0.9 + 1e-9 and soc[-1] >= 0.5 - 1e-9
        assert np.all(np.array(m["pdis"]) <= np.array(m["load"]) + 1e-9)       # no export
    g = greedy(p)
    assert round(100 * (g["F"] - m["F"]) / m["F"], 2) == pytest.approx(GREEDY_GAP[case], abs=0.011)


def test_table_5_1_rows():
    s3 = solve_milp(Problem("S3", "rules_tod"))
    assert (round(s3["energy_cost"], 2), round(s3["wear"], 2), round(s3["true_cost"], 2)) == (182.57, 9.92, 192.49)
    assert (round(s3["peak"], 2), round(s3["W"], 3)) == (1.47, 0.176)
    g = greedy(Problem("S3", "rules_tod"))
    assert (round(g["energy_cost"], 2), round(g["wear"], 2), round(g["peak"], 2), round(g["W"], 3)) == \
        (191.27, 4.47, 2.45, 0.304)


def test_energy_conservation_and_soc_repair():
    p = Problem("S3", "rules_tod")
    rng = np.random.default_rng(0)
    X = p.random_population(200, rng, integer=False)
    starts = p.decode_starts(X)
    load = household_load(starts)
    assert np.allclose(load.sum(axis=1), 26.95)
    pch, pdis = p.dispatch(X, starts, load)
    e = Battery().e0 + np.cumsum(0.95 * pch - pdis / 0.95, axis=1)
    assert e.min() >= Battery().e_min - 1e-9 and e.max() <= Battery().e_max + 1e-9
    assert np.all(pdis <= load + 1e-12) and np.all(pch <= 2.5 + 1e-12)


def test_inner_lp_matches_milp_for_optimal_schedule():
    for scn in ("S2", "S3"):
        m = solve_milp(Problem(scn, "rules_tod"))
        p_lp = Problem(scn, "rules_tod", encoding="lp")
        assert p_lp.evaluate(np.array(m["starts"], float))[0] == pytest.approx(m["F"], abs=1e-7)


@pytest.mark.parametrize("alg", ["GA", "AOA", "Hybrid"])
def test_equal_budget(alg):
    r = run_algorithm(alg, Problem("S3", "rules_tod"), budget=4000, seed=1000)
    assert r.n_evals == 4000
    assert np.all(np.diff(r.history) <= 1e-15)          # best-so-far never increases
    assert r.best_f == pytest.approx(r.history[-1])


def test_hybrid_ga_stage_equals_ga():
    p = Problem("S1", "rules_tod")
    r_ga = run_algorithm("GA", p, 4000, 1003)
    r_h = run_algorithm("Hybrid", p, 4000, 1003)
    assert np.array_equal(r_ga.history[:2000], r_h.history[:2000])
    assert r_h.extra["handover"] == 2000


def test_metaheuristics_never_beat_milp():
    p = Problem("S1", "rules_tod")
    f_opt = solve_milp(p)["F"]
    for alg in ("GA", "AOA", "Hybrid"):
        assert run_algorithm(alg, p, 4000, 1000).best_f >= f_opt - 1e-9
