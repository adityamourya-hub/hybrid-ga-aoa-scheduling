"""
Experiment E8: battery-encoding study (Table 5.5, Fig. 5.8).

Three ways of handling the battery inside the metaheuristic search (Sec. 4.1):
    direct - 24 extra genes u(t) in [-1, 1] with a forward SOC repair (31 dims)
    rule   - the price-and-peak rule; only the 7 appliance genes are searched
    lp     - an inner LP finds the optimal battery schedule for each candidate
             appliance schedule (bi-level); results are cached per run

Scenarios S2 and S3 under the Rules-based ToD tariff, GA / AOA / hybrid,
30 runs of 4,000 evaluations each. The inner-LP runs dominate the run time
(a few seconds per run), so expect roughly 10-15 minutes on two cores.

Usage
    python run_encoding.py [--runs 30] [--workers N]
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

from dsm.algorithms import ALGORITHMS
from dsm.exact import solve_milp
from dsm.model import Problem
from dsm.runner import SEEDS, make_task, run_parallel, save_json, summarise, wilcoxon

ENCODINGS = ("direct", "rule", "lp")
ENC_LABELS = {"direct": "24 battery genes", "rule": "Price-and-peak rule", "lp": "Inner LP"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=len(SEEDS))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    seeds = SEEDS[:args.runs]
    t0 = time.perf_counter()

    milp = {s: solve_milp(Problem(s, "rules_tod")) for s in ("S2", "S3")}
    tasks = [make_task(s, "rules_tod", a, seed, encoding=e)
             for e in ("lp", "direct", "rule")          # slow LP runs first for load balancing
             for s in ("S2", "S3") for a in ALGORITHMS for seed in seeds]
    print(f"E8: battery-encoding study, {len(tasks)} runs")
    runs = run_parallel(tasks, args.workers, "E8")

    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["scenario"], r["encoding"], r["alg"])].append(r)
    out = {}
    for s in ("S2", "S3"):
        f_opt = milp[s]["F"]
        out[s] = dict(milp_F=f_opt, milp_time=milp[s]["time"], encodings={})
        for e in ENCODINGS:
            enc = {}
            for a in ALGORITHMS:
                rs = sorted(grouped[(s, e, a)], key=lambda r: r["seed"])
                st = summarise([r["best_f"] for r in rs], f_opt, [r["time"] for r in rs])
                st["mean_lp_solves"] = sum(r["lp_solves"] for r in rs) / len(rs)
                enc[a] = st
                print(f"  {s} {ENC_LABELS[e]:20s} {a:6s} mean F {st['mean']:.4f} +- {st['std']:.4f}"
                      f"  gap {st['mean_gap']:6.2f}%  at opt {st['at_opt']}/{st['n']}  {st['time']:.2f} s/run")
            enc["Hybrid vs GA"] = wilcoxon(enc["Hybrid"]["values"], enc["GA"]["values"], "Hybrid", "GA")
            out[s]["encodings"][e] = enc
    save_json(dict(n_runs=len(seeds), labels=ENC_LABELS, results=out), "e8_encoding.json")
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
