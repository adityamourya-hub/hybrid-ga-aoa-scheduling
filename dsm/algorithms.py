"""
Metaheuristics of Chapter 4: GA (Sec. 4.2), AOA (Sec. 4.3) and the hybrid
GA->AOA scheduler of El-Afifi et al. (Sec. 4.4).

Every algorithm draws its objective values through a `BudgetedObjective`,
which counts each evaluated solution against a shared budget and records the
best-so-far value after every single evaluation (Sec. 4.7). In the hybrid,
the GA and AOA stages share one counter, so all three methods receive
exactly the same number of objective-function evaluations.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from .model import Problem


# --------------------------------------------------------------------------
# Evaluation counter
# --------------------------------------------------------------------------
class BudgetedObjective:
    def __init__(self, problem: Problem, budget: int):
        self.problem = problem
        self.budget = int(budget)
        self.n_evals = 0
        self.best_f = np.inf
        self.best_x: Optional[np.ndarray] = None
        self.history = np.full(self.budget, np.nan)   # best-so-far after each evaluation

    @property
    def remaining(self) -> int:
        return self.budget - self.n_evals

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        k = min(len(X), self.remaining)
        if k <= 0:
            return np.empty(0)
        X = X[:k]
        f = self.problem.evaluate(X)
        i = int(np.argmin(f))
        if f[i] < self.best_f:
            self.best_f = float(f[i])
            self.best_x = X[i].copy()
        running = np.minimum.accumulate(f)
        prev = self.history[self.n_evals - 1] if self.n_evals > 0 else np.inf
        self.history[self.n_evals:self.n_evals + k] = np.minimum(running, prev)
        self.n_evals += k
        return f


@dataclass
class RunResult:
    algorithm: str
    best_f: float
    best_x: np.ndarray
    history: np.ndarray
    n_evals: int
    time: float
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Genetic Algorithm
# --------------------------------------------------------------------------
@dataclass
class GAParams:
    pop_size: int = 40
    tournament: int = 3
    pc: float = 0.9            # uniform crossover probability
    elite: int = 2
    int_reset_prob: float = 0.5  # integer mutation: reset vs. shift by +-1/+-2
    sigma_frac: float = 0.25   # Gaussian noise for continuous genes (fraction of range)


def _mutate(children: np.ndarray, problem: Problem, rng: np.random.Generator, p: GAParams) -> np.ndarray:
    n, D = children.shape
    pm = 1.0 / D
    hit = rng.random((n, D)) < pm
    lb, ub = problem.lb, problem.ub
    imask = problem.int_mask
    # Integer genes: reset to a random feasible hour, or move by +-1 / +-2 hours
    reset = rng.random((n, D)) < p.int_reset_prob
    rand_hour = rng.integers(np.floor(lb).astype(int), np.floor(ub).astype(int) + 1, size=(n, D))
    shift = rng.choice(np.array([-2, -1, 1, 2]), size=(n, D))
    int_new = np.where(reset, rand_hour, np.rint(children) + shift)
    # Continuous genes: Gaussian noise with sd = 25 % of the range
    cont_new = children + rng.normal(0.0, 1.0, (n, D)) * p.sigma_frac * (ub - lb)
    new = np.where(imask[None, :], int_new, cont_new)
    children = np.where(hit, new, children)
    return np.clip(children, lb, ub)                 # repair into the bounds


def ga(problem: Problem, budget: int, seed: int, params: GAParams = GAParams(),
       obj: Optional[BudgetedObjective] = None, rng: Optional[np.random.Generator] = None,
       stop_at: Optional[int] = None) -> Tuple[RunResult, np.ndarray, np.ndarray, np.random.Generator]:
    """Genetic Algorithm. Returns (result, final population, its F values, rng)."""
    t0 = time.perf_counter()
    rng = rng or np.random.default_rng(seed)
    obj = obj or BudgetedObjective(problem, budget)
    stop = obj.budget if stop_at is None else min(stop_at, obj.budget)
    n = params.pop_size
    X = problem.random_population(n, rng, integer=True)
    f = obj(X[:max(0, stop - obj.n_evals)])
    X = X[:len(f)]
    n_child = n - params.elite
    while obj.n_evals < stop and len(f) > 0:
        # Tournament selection (size 3)
        n_par = 2 * int(np.ceil(n_child / 2))
        cand = rng.integers(0, len(f), size=(n_par, params.tournament))
        winners = cand[np.arange(n_par), np.argmin(f[cand], axis=1)]
        p1, p2 = X[winners[0::2]], X[winners[1::2]]
        # Uniform crossover with probability pc
        do_cx = rng.random(len(p1)) < params.pc
        swap = (rng.random(p1.shape) < 0.5) & do_cx[:, None]
        c1 = np.where(swap, p2, p1)
        c2 = np.where(swap, p1, p2)
        children = np.vstack([c1, c2])[:n_child]
        children = _mutate(children, problem, rng, params)
        k = min(n_child, stop - obj.n_evals)
        children = children[:k]
        fc = obj(children)
        # Elitism: the two best survive unchanged; fill up to the population size
        order = np.argsort(f, kind="stable")
        elite = order[:params.elite]
        X_new = [X[elite], children]
        f_new = [f[elite], fc]
        short = n - params.elite - len(fc)
        if short > 0:                                    # last, trimmed generation
            rest = order[params.elite:params.elite + short]
            X_new.append(X[rest])
            f_new.append(f[rest])
        X = np.vstack(X_new)
        f = np.concatenate(f_new)
    res = RunResult("GA", obj.best_f, obj.best_x, obj.history, obj.n_evals, time.perf_counter() - t0)
    return res, X, f, rng


# --------------------------------------------------------------------------
# Archimedes Optimization Algorithm (Hashim et al., 2021)
# --------------------------------------------------------------------------
@dataclass
class AOAParams:
    pop_size: int = 40
    C1: float = 2.0
    C2: float = 6.0
    C3: float = 2.0
    C4: float = 0.5
    u: float = 0.9
    l: float = 0.1


def aoa(problem: Problem, budget: int, seed: int, params: AOAParams = AOAParams(),
        obj: Optional[BudgetedObjective] = None, rng: Optional[np.random.Generator] = None,
        init: Optional[Tuple[np.ndarray, np.ndarray]] = None):
    """Archimedes Optimization Algorithm.

    `init` = (X, F) seeds the population with solutions whose objective values
    are already known (the hand-over in the hybrid); otherwise a random
    population is drawn and evaluated.
    """
    t0 = time.perf_counter()
    rng = rng or np.random.default_rng(seed)
    obj = obj or BudgetedObjective(problem, budget)
    lb, ub = problem.lb, problem.ub
    span = ub - lb
    eps = np.finfo(float).eps
    if init is None:
        X = problem.random_population(params.pop_size, rng, integer=False)
        f = obj(X)
        X = X[:len(f)]
    else:
        X, f = init[0].copy(), init[1].copy()
    n, D = X.shape
    if n == 0:
        res = RunResult("AOA", obj.best_f, obj.best_x, obj.history, obj.n_evals, time.perf_counter() - t0)
        return res, X, f, rng

    den = rng.random((n, D))
    vol = rng.random((n, D))
    acc = lb + rng.random((n, D)) * span
    ib = int(np.argmin(f))
    x_best, f_best = X[ib].copy(), float(f[ib])
    den_b, vol_b, acc_b = den[ib].copy(), vol[ib].copy(), acc[ib].copy()

    t_max = max(1, obj.remaining // n)               # about 100 iterations for 4,000 evaluations
    t = 0
    while obj.remaining > 0:
        t += 1
        TF = min(1.0, np.exp((t - t_max) / t_max))                       # Eq. 4.1
        d = np.exp((t_max - t) / t_max) - t / t_max
        den = den + rng.random((n, D)) * (den_b - den)                    # Eq. 4.2
        vol = vol + rng.random((n, D)) * (vol_b - vol)
        if TF <= 0.5:                                                     # exploration: collision
            mr = rng.integers(0, n, n)
            acc = (den[mr] + vol[mr] * acc[mr]) / (den * vol + eps)       # Eq. 4.3
        else:                                                             # exploitation
            acc = (den_b + vol_b * acc_b) / (den * vol + eps)
        a_min, a_max = acc.min(axis=0), acc.max(axis=0)
        acc_norm = params.u * (acc - a_min) / (a_max - a_min + eps) + params.l   # Eq. 4.4
        if TF <= 0.5:
            x_rand = X[rng.integers(0, n, n)]
            X_new = X + params.C1 * rng.random((n, D)) * acc_norm * d * (x_rand - X)
        else:
            P = 2.0 * rng.random((n, D)) - params.C4
            Fdir = np.where(P <= 0.5, 1.0, -1.0)
            Tt = params.C3 * TF
            X_new = x_best + Fdir * params.C2 * rng.random((n, D)) * acc_norm * d * (Tt * x_best - X)  # Eq. 4.5
        X_new = np.clip(X_new, lb, ub)
        f_new = obj(X_new)
        k = len(f_new)
        X[:k], f[:k] = X_new[:k], f_new
        acc = acc_norm                    # store the normalised acceleration for the next iteration
        i = int(np.argmin(f_new)) if k else -1
        if k and f_new[i] < f_best:
            f_best, x_best = float(f_new[i]), X[i].copy()
            den_b, vol_b, acc_b = den[i].copy(), vol[i].copy(), acc[i].copy()
    res = RunResult("AOA", obj.best_f, obj.best_x, obj.history, obj.n_evals,
                    time.perf_counter() - t0, extra=dict(iterations=t))
    return res, X, f, rng


# --------------------------------------------------------------------------
# Hybrid GA -> AOA (El-Afifi et al., 2024)
# --------------------------------------------------------------------------
def hybrid(problem: Problem, budget: int, seed: int, split: float = 0.5,
           ga_params: GAParams = GAParams(), aoa_params: AOAParams = AOAParams()) -> RunResult:
    """GA for the first `split` of the budget, then AOA seeded with the GA population."""
    t0 = time.perf_counter()
    obj = BudgetedObjective(problem, budget)
    rng = np.random.default_rng(seed)
    ga_budget = int(round(split * budget))
    _, X, f, rng = ga(problem, budget, seed, ga_params, obj=obj, rng=rng, stop_at=ga_budget)
    handover = obj.n_evals
    aoa(problem, budget, seed, aoa_params, obj=obj, rng=rng, init=(X, f))
    return RunResult("Hybrid", obj.best_f, obj.best_x, obj.history, obj.n_evals,
                     time.perf_counter() - t0, extra=dict(handover=handover))


# --------------------------------------------------------------------------
# Convenience wrapper used by the experiment scripts
# --------------------------------------------------------------------------
ALGORITHMS = ("GA", "AOA", "Hybrid")


def run_algorithm(name: str, problem: Problem, budget: int = 4000, seed: int = 1000,
                  split: float = 0.5) -> RunResult:
    problem.reset_cache()
    if name == "GA":
        return ga(problem, budget, seed)[0]
    if name == "AOA":
        return aoa(problem, budget, seed)[0]
    if name == "Hybrid":
        return hybrid(problem, budget, seed, split=split)
    raise ValueError(f"unknown algorithm {name!r}")
