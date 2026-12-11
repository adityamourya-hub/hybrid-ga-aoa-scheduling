"""Shared helpers for the experiment scripts: parallel runs, statistics, JSON I/O."""
from __future__ import annotations

import json
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from scipy.stats import ranksums

from .algorithms import run_algorithm
from .model import BASE_WEIGHTS, Battery, Problem

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEEDS = tuple(range(1000, 1030))         # 30 independent runs (Sec. 4.7)
BUDGET = 4000
ALPHA = 0.05
OPT_TOL = 1e-6                           # |F - F_MILP| below this counts as "at optimum"


# --------------------------------------------------------------------------
# Running many metaheuristic runs in parallel
# --------------------------------------------------------------------------
def make_task(scenario, tariff, alg, seed, budget=BUDGET, weights=BASE_WEIGHTS,
              encoding="direct", split=0.5, capacity=None, cost_per_kwh=None,
              keep_history=False, keep_x=False):
    return dict(scenario=scenario, tariff=tariff, alg=alg, seed=int(seed), budget=int(budget),
                weights=tuple(float(w) for w in weights), encoding=encoding, split=float(split),
                capacity=capacity, cost_per_kwh=cost_per_kwh,
                keep_history=keep_history, keep_x=keep_x)


def build_problem(task) -> Problem:
    bat = Battery()
    if task.get("capacity") is not None:
        bat = bat.resized(task["capacity"])
    if task.get("cost_per_kwh") is not None:
        bat = bat.with_cost(task["cost_per_kwh"])
    return Problem(task["scenario"], task["tariff"], task["weights"], battery=bat,
                   encoding=task["encoding"])


def run_task(task) -> dict:
    p = build_problem(task)
    r = run_algorithm(task["alg"], p, task["budget"], task["seed"], task["split"])
    out = dict(task)
    out.update(best_f=float(r.best_f), time=float(r.time), n_evals=int(r.n_evals),
               lp_solves=int(p.lp_solves))
    if task["keep_history"]:
        out["history"] = r.history
    if task["keep_x"]:
        out["best_x"] = r.best_x.tolist()
    return out


def run_parallel(tasks: Sequence[dict], workers: int | None = None, desc: str = "") -> List[dict]:
    workers = workers or os.cpu_count() or 1
    results = []
    total = len(tasks)
    step = max(1, total // 10)
    if workers == 1:
        it = map(run_task, tasks)
        pool = None
    else:
        pool = Pool(workers)
        it = pool.imap(run_task, tasks, chunksize=max(1, total // (workers * 8)))
    try:
        for i, res in enumerate(it, 1):
            results.append(res)
            if i % step == 0 or i == total:
                print(f"  {desc} {i}/{total} runs", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return results


# --------------------------------------------------------------------------
# Statistics (Sec. 4.7)
# --------------------------------------------------------------------------
def summarise(values: Iterable[float], f_opt: float, times: Iterable[float] = ()) -> dict:
    v = np.asarray(list(values), float)
    t = np.asarray(list(times), float)
    gaps = 100.0 * (v - f_opt) / f_opt
    gaps = np.where(np.abs(gaps) < 1e-7, 0.0, gaps)          # floating-point round-off
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                best=float(v.min()), worst=float(v.max()),
                mean_gap=float(gaps.mean()), std_gap=float(gaps.std(ddof=1)) if len(v) > 1 else 0.0,
                at_opt=int(np.sum(v - f_opt < OPT_TOL)), n=int(len(v)),
                time=float(t.mean()) if len(t) else None, values=v.tolist())


def wilcoxon(a: Sequence[float], b: Sequence[float], name_a: str, name_b: str) -> dict:
    """Two-sided Wilcoxon rank-sum test; says which method is better if significant."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if np.allclose(a, a[0]) and np.allclose(b, b[0]) and np.isclose(a[0], b[0]):
        p = 1.0
    else:
        p = float(ranksums(a, b).pvalue)
    better = None
    if p < ALPHA:
        better = name_a if np.median(a) < np.median(b) or (
            np.isclose(np.median(a), np.median(b)) and a.mean() < b.mean()) else name_b
    return dict(p=p, significant=bool(p < ALPHA), better=better)


# --------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_json(obj, name: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with open(path, "w") as fh:
        json.dump(_clean(obj), fh, indent=1)
    print(f"  saved {path.relative_to(ROOT)}")
    return path


def load_json(name: str):
    with open(RESULTS / name) as fh:
        return json.load(fh)


def case_key(scenario: str, tariff: str) -> str:
    return f"{scenario}|{tariff}"
