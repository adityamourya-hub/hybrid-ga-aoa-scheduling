"""
Experiments E1-E5 of the report (Tables 5.1-5.4, 5.6, 5.7; Figs. 5.1-5.7, 5.9, 5.10).

    E1  unscheduled baseline, MILP optimum and greedy scheduler in all nine cases
    E2  GA vs AOA vs hybrid: 3 scenarios x 3 tariffs x 30 runs x 4,000 evaluations
    E3  evaluation budget (1k-32k) and hybrid hand-over point (25/50/75 %)
    E4  weight sensitivity (Table 5.6) and cost-peak trade-off (Fig. 5.9)
    E5  battery size (Fig. 5.10) and installed battery cost (Table 5.7)

Usage
    python run_experiments.py                 # everything, 30 runs (a few minutes on 2 cores)
    python run_experiments.py --only E1 E2    # a subset
    python run_experiments.py --runs 5        # quick smoke test with 5 runs per point
    python run_experiments.py --workers 4     # number of parallel processes

Raw results are written as JSON files to ./results.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np

from dsm.algorithms import ALGORITHMS
from dsm.exact import greedy, solve_milp
from dsm.model import (APPLIANCES, BASE_WEIGHTS, FIXED_LOAD, SCENARIOS, TARIFFS, Battery,
                       Problem, search_space_size)
from dsm.runner import (BUDGET, SEEDS, case_key, make_task, run_parallel, save_json,
                        summarise, wilcoxon)

SCN = tuple(SCENARIOS)            # S1, S2, S3
TAR = tuple(TARIFFS)              # flat, rules_tod, derc_tod
BUDGETS = (1000, 2000, 4000, 8000, 16000, 32000)
HANDOVERS = (0.25, 0.50, 0.75)
WEIGHT_SETS = ((0.40, 0.35, 0.25), (0.50, 0.30, 0.20), (0.60, 0.25, 0.15),
               (1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.40, 0.20, 0.40))
W2_SWEEP = tuple(round(0.05 * k, 2) for k in range(17))       # 0.00 ... 0.80, w1 = 0.8 - w2, w3 = 0.2
CAPACITIES = (2.5, 5.0, 7.5, 10.0, 12.5, 15.0)
BATTERY_COSTS = (2500, 5000, 7500, 10000, 15000, 20000, 25000, 30000)
HISTORY_STEP = 10


def milp_table() -> dict:
    return {case_key(s, t): solve_milp(Problem(s, t)) for s in SCN for t in TAR}


# --------------------------------------------------------------------------
def e1(milp) -> dict:
    print("E1: baseline, MILP optimum and greedy scheduler")
    baseline = {t: Problem("S1", t).baseline() for t in TAR}
    greedy_res = {case_key(s, t): greedy(Problem(s, t)) for s in SCN for t in TAR}
    data = dict(
        appliances=[a.__dict__ | dict(lo=a.lo, hi=a.hi, n_options=a.n_options, energy=a.energy)
                    for a in APPLIANCES],
        fixed_load=FIXED_LOAD.tolist(), tariffs={k: v.tolist() for k, v in TARIFFS.items()},
        battery=Battery().__dict__ | dict(c_deg=Battery().c_deg),
        search_space=search_space_size(), baseline=baseline, milp=milp, greedy=greedy_res)
    for k, m in milp.items():
        print(f"  {k:14s} F_MILP={m['F']:.4f}  true cost={m['true_cost']:.2f}  peak={m['peak']:.2f}"
              f"  W={m['W']:.3f}  greedy F={greedy_res[k]['F']:.4f}  ({m['time']:.2f}s)")
    save_json(data, "e1_baseline_milp.json")
    return data


# --------------------------------------------------------------------------
def e2(milp, seeds, workers) -> dict:
    print("E2: algorithm comparison at an equal budget of 4,000 evaluations")
    tasks = [make_task(s, t, a, seed, keep_history=True, keep_x=True)
             for s in SCN for t in TAR for a in ALGORITHMS for seed in seeds]
    runs = run_parallel(tasks, workers, "E2")
    grouped = defaultdict(list)
    for r in runs:
        grouped[(case_key(r["scenario"], r["tariff"]), r["alg"])].append(r)
    out = {}
    for s in SCN:
        for t in TAR:
            k = case_key(s, t)
            f_opt = milp[k]["F"]
            entry = dict(milp_F=f_opt, milp_time=milp[k]["time"], algorithms={}, wilcoxon={})
            finals = {}
            for a in ALGORITHMS:
                rs = sorted(grouped[(k, a)], key=lambda r: r["seed"])
                finals[a] = [r["best_f"] for r in rs]
                stats = summarise(finals[a], f_opt, [r["time"] for r in rs])
                hist = np.mean([r["history"] for r in rs], axis=0)
                idx = np.unique(np.r_[np.arange(0, len(hist), HISTORY_STEP), len(hist) - 1])
                best_run = min(rs, key=lambda r: r["best_f"])
                stats.update(seeds=[r["seed"] for r in rs],
                             history_evals=(idx + 1).tolist(), history=hist[idx].round(6).tolist(),
                             best_solution=Problem(s, t).describe_x(np.array(best_run["best_x"])))
                entry["algorithms"][a] = stats
            entry["wilcoxon"] = {
                "Hybrid vs GA": wilcoxon(finals["Hybrid"], finals["GA"], "Hybrid", "GA"),
                "Hybrid vs AOA": wilcoxon(finals["Hybrid"], finals["AOA"], "Hybrid", "AOA"),
                "GA vs AOA": wilcoxon(finals["GA"], finals["AOA"], "GA", "AOA"),
            }
            out[k] = entry
            g = {a: entry["algorithms"][a]["mean_gap"] for a in ALGORITHMS}
            print(f"  {k:14s} mean gap  GA {g['GA']:6.2f}%  AOA {g['AOA']:6.2f}%  Hybrid {g['Hybrid']:6.2f}%")
    save_json(dict(budget=BUDGET, n_runs=len(seeds), cases=out), "e2_comparison.json")
    return out


# --------------------------------------------------------------------------
def e3(milp, seeds, workers) -> dict:
    print("E3: evaluation budget and hand-over point (Rules-based ToD)")
    tasks = [make_task(s, "rules_tod", a, seed, budget=b) | dict(kind="budget")
             for s in ("S1", "S3") for b in BUDGETS for a in ALGORITHMS for seed in seeds]
    # the 50 % hand-over is the hybrid of the budget study at 4,000 evaluations
    tasks += [make_task(s, "rules_tod", "Hybrid", seed, split=h) | dict(kind="handover")
              for s in ("S1", "S3") for h in HANDOVERS if h != 0.5 for seed in seeds]
    # largest budgets first for better load balancing
    tasks.sort(key=lambda t: -t["budget"])
    runs = run_parallel(tasks, workers, "E3")
    budget_out, hand_out = {}, {}
    for s in ("S1", "S3"):
        f_opt = milp[case_key(s, "rules_tod")]["F"]
        budget_out[s] = {a: {} for a in ALGORITHMS}
        for a in ALGORITHMS:
            for b in BUDGETS:
                vals = [r["best_f"] for r in runs if r["kind"] == "budget" and r["scenario"] == s
                        and r["alg"] == a and r["budget"] == b]
                budget_out[s][a][str(b)] = summarise(vals, f_opt)
        hand_out[s] = {}
        for h in HANDOVERS:
            vals = [r["best_f"] for r in runs if r["scenario"] == s and r["alg"] == "Hybrid"
                    and r["budget"] == BUDGET and r["split"] == h]
            hand_out[s][str(h)] = summarise(vals, f_opt)
        line = "  ".join(f"{b // 1000}k: " + "/".join(f"{budget_out[s][a][str(b)]['mean_gap']:.2f}"
                                                        for a in ALGORITHMS) for b in BUDGETS)
        print(f"  {s} gap GA/AOA/Hybrid  {line}")
        print(f"  {s} hand-over 25/50/75 %: " + ", ".join(f"{hand_out[s][str(h)]['mean']:.4f}" for h in HANDOVERS))
    save_json(dict(budgets=BUDGETS, handovers=HANDOVERS, n_runs=len(seeds),
                   milp_F={s: milp[case_key(s, "rules_tod")]["F"] for s in ("S1", "S3")},
                   budget=budget_out, handover=hand_out), "e3_budget.json")
    return budget_out


# --------------------------------------------------------------------------
def e4(seeds, workers) -> dict:
    print("E4: weight sensitivity and cost-peak trade-off (Rules-based ToD)")
    table = {}
    tasks = []
    for s in ("S1", "S3"):
        for w in WEIGHT_SETS:
            m = solve_milp(Problem(s, "rules_tod", w))
            table[f"{s}|{w}"] = dict(scenario=s, weights=w, milp=m)
            tasks += [make_task(s, "rules_tod", "Hybrid", seed, weights=w) for seed in seeds]
    runs = run_parallel(tasks, workers, "E4")
    for key, row in table.items():
        vals = [r["best_f"] for r in runs if r["scenario"] == row["scenario"]
                and tuple(r["weights"]) == tuple(row["weights"])]
        row["hybrid"] = summarise(vals, row["milp"]["F"])
        m = row["milp"]
        print(f"  {row['scenario']} w={row['weights']}  F_MILP={m['F']:.4f} cost={m['true_cost']:.2f} "
              f"peak={m['peak']:.2f} W={m['W']:.3f}  hybrid {row['hybrid']['mean']:.4f}"
              f"+-{row['hybrid']['std']:.4f} gap {row['hybrid']['mean_gap']:.2f}%")
    sweep = {}
    for s in ("S1", "S3"):
        sweep[s] = []
        for w2 in W2_SWEEP:
            w = (round(0.8 - w2, 2), w2, 0.2)
            m = solve_milp(Problem(s, "rules_tod", w))
            sweep[s].append(dict(w2=w2, weights=w, F=m["F"], true_cost=m["true_cost"],
                                 peak=m["peak"], W=m["W"]))
        print(f"  trade-off {s}: " + ", ".join(f"{d['w2']:.2f}->({d['true_cost']:.1f},{d['peak']:.2f})"
                                              for d in sweep[s][::4]))
    save_json(dict(weight_sets=list(table.values()), tradeoff=sweep, n_runs=len(seeds)), "e4_weights.json")
    return table


# --------------------------------------------------------------------------
def e5() -> dict:
    print("E5: battery size and installed battery cost (MILP, Rules-based ToD)")
    s1 = solve_milp(Problem("S1", "rules_tod"))
    size = {"S1": dict(capacity=0.0, true_cost=s1["true_cost"], peak=s1["peak"], throughput=0.0)}
    for s in ("S2", "S3"):
        size[s] = []
        for cap in CAPACITIES:
            m = solve_milp(Problem(s, "rules_tod", battery=Battery().resized(cap)))
            size[s].append(dict(capacity=cap, true_cost=m["true_cost"], energy_cost=m["energy_cost"],
                                wear=m["wear"], peak=m["peak"], throughput=m["throughput"], F=m["F"]))
        print(f"  {s}: " + ", ".join(f"{d['capacity']}kWh->({d['true_cost']:.2f},{d['peak']:.2f})" for d in size[s]))
    s1_cost_only = solve_milp(Problem("S1", "rules_tod", (1.0, 0.0, 0.0)))
    cost_rows = []
    for c in BATTERY_COSTS:
        bat = Battery().with_cost(c)
        base = solve_milp(Problem("S3", "rules_tod", BASE_WEIGHTS, battery=bat))
        only = solve_milp(Problem("S3", "rules_tod", (1.0, 0.0, 0.0), battery=bat))
        saving = 365.0 * (s1_cost_only["true_cost"] - only["true_cost"])
        cost_rows.append(dict(cost_per_kwh=c, c_deg=bat.c_deg, base_true_cost=base["true_cost"],
                              base_peak=base["peak"], base_throughput=base["throughput"],
                              cost_only_true_cost=only["true_cost"],
                              cost_only_throughput=only["throughput"], saving_per_year=saving))
        print(f"  Rs {c:>6}/kWh  c_deg={bat.c_deg:.3f}  base {base['true_cost']:.2f} / {base['peak']:.2f} kW"
              f" / {base['throughput']:.1f} kWh   cost-only {only['true_cost']:.2f} / "
              f"{only['throughput']:.1f} kWh   saving Rs {saving:,.0f}/yr")
    out = dict(size=size, cost=cost_rows, s1_cost_only=s1_cost_only["true_cost"])
    save_json(out, "e5_battery.json")
    return out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="subset of E1 E2 E3 E4 E5")
    ap.add_argument("--runs", type=int, default=len(SEEDS), help="runs per point (default 30)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all cores)")
    args = ap.parse_args()
    which = {e.upper() for e in (args.only or ["E1", "E2", "E3", "E4", "E5"])}
    seeds = SEEDS[:args.runs]
    t0 = time.perf_counter()
    milp = milp_table()
    if "E1" in which:
        e1(milp)
    if "E2" in which:
        e2(milp, seeds, args.workers)
    if "E3" in which:
        e3(milp, seeds, args.workers)
    if "E4" in which:
        e4(seeds, args.workers)
    if "E5" in which:
        e5()
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
