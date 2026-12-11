"""
Exact MILP benchmark (Sec. 4.6) and the rule-based greedy scheduler (Sec. 4.5).

The MILP optimises exactly the same objective F as the metaheuristics, so its
optimum F_MILP measures every algorithm's optimality gap (Eq. 4.9).
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .model import DT, T, Problem, household_load


def solve_milp(problem: Problem, time_limit: float = 120.0, mip_rel_gap: float = 1e-9,
               verbose: bool = False) -> dict:
    """Solve the day-ahead problem to proven optimality with HiGHS (scipy.optimize.milp).

    Variables (battery case, 223 in total, 126 binary):
        y[a,s]  binary, appliance a starts at hour s         (102)
        b[t]    binary, 1 = charging allowed in hour t        (24)
        pch[t], pdis[t]  battery charge / discharge power     (48)
        E[t]    stored energy at the end of hour t (t=1..24)  (24)
        pimp[t] grid import                                   (24)
        ppk     peak import                                   (1)
    """
    p = problem
    apps = p.appliances
    bat = p.battery if p.has_battery else None

    # ---- variable indexing ---------------------------------------------
    idx = 0
    y_index = []                         # list of (a, s, column)
    for a, app in enumerate(apps):
        for s in range(app.lo, app.hi + 1):
            y_index.append((a, s, idx))
            idx += 1
    n_y = idx
    if bat is not None:
        ib = idx; idx += T
        ich = idx; idx += T
        idis = idx; idx += T
        ie = idx; idx += T
    iimp = idx; idx += T
    ipk = idx; idx += 1
    nv = idx

    # ---- objective: F = w1*C/C0 + w2*Ppk/Pk0 + w3*W ----------------------
    c = np.zeros(nv)
    c[iimp:iimp + T] = p.w1 / p.C0 * p.price * DT
    if bat is not None and p.wear_in_obj:
        c[ich:ich + T] = p.w1 / p.C0 * bat.c_deg * DT
        c[idis:idis + T] = p.w1 / p.C0 * bat.c_deg * DT
    c[ipk] = p.w2 / p.Pk0
    for a, s, col in y_index:              # waiting time as a constant cost on y[a,s]
        c[col] = p.w3 / p.n_app * abs(s - apps[a].pref) / apps[a].dmax

    # ---- bounds and integrality -----------------------------------------
    lb = np.zeros(nv)
    ub = np.full(nv, np.inf)
    integrality = np.zeros(nv)
    ub[:n_y] = 1.0
    integrality[:n_y] = 1
    if bat is not None:
        ub[ib:ib + T] = 1.0
        integrality[ib:ib + T] = 1
        ub[ich:ich + T] = bat.p_max
        ub[idis:idis + T] = bat.p_max
        lb[ie:ie + T] = bat.e_min
        ub[ie:ie + T] = bat.e_max
        lb[ie + T - 1] = max(bat.e_min, bat.e0)          # E(24) >= E(0)   (Eq. 3.7)

    # ---- constraints ---------------------------------------------------
    rows, lo_r, hi_r = [], [], []
    A = lil_matrix((len(apps) + 6 * T + (T if bat is not None else 0), nv))
    r = 0

    def add(lo_v, hi_v):
        nonlocal r
        lo_r.append(lo_v)
        hi_r.append(hi_v)
        r += 1

    # each appliance starts exactly once (Eq. 4.6)
    for a in range(len(apps)):
        for a2, s, col in y_index:
            if a2 == a:
                A[r, col] = 1.0
        add(1.0, 1.0)

    def add_load_terms(row, t, sign):
        for a, s, col in y_index:
            if s <= t < s + apps[a].length:
                A[row, col] = sign * apps[a].power

    # power balance: pimp - pch + pdis - shiftable load = P_fixed   (Eq. 4.7)
    for t in range(T):
        A[r, iimp + t] = 1.0
        if bat is not None:
            A[r, ich + t] = -1.0
            A[r, idis + t] = 1.0
        add_load_terms(r, t, -1.0)
        add(p.fixed_load[t], p.fixed_load[t])
    # peak: pimp - ppk <= 0
    for t in range(T):
        A[r, iimp + t] = 1.0
        A[r, ipk] = -1.0
        add(-np.inf, 0.0)
    if bat is not None:
        # no export: pdis <= household load
        for t in range(T):
            A[r, idis + t] = 1.0
            add_load_terms(r, t, -1.0)
            add(-np.inf, p.fixed_load[t])
        # no simultaneous charge and discharge (Eq. 4.8)
        for t in range(T):
            A[r, ich + t] = 1.0
            A[r, ib + t] = -bat.p_max
            add(-np.inf, 0.0)
        for t in range(T):
            A[r, idis + t] = 1.0
            A[r, ib + t] = bat.p_max
            add(-np.inf, bat.p_max)
        # SOC dynamics (Eq. 3.5): E(t+1) - E(t) - eta_c pch + pdis/eta_d = 0
        for t in range(T):
            A[r, ie + t] = 1.0
            if t > 0:
                A[r, ie + t - 1] = -1.0
            A[r, ich + t] = -bat.eta_c * DT
            A[r, idis + t] = DT / bat.eta_d
            rhs = bat.e0 if t == 0 else 0.0
            add(rhs, rhs)
    A = A[:r].tocsr()

    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, np.array(lo_r), np.array(hi_r)),
               integrality=integrality, bounds=Bounds(lb, ub),
               options=dict(disp=verbose, time_limit=time_limit, mip_rel_gap=mip_rel_gap))
    elapsed = time.perf_counter() - t0
    if res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    x = res.x

    starts = np.zeros(len(apps), int)
    for a in range(len(apps)):
        cols = [(s, col) for a2, s, col in y_index if a2 == a]
        starts[a] = max(cols, key=lambda sc: x[sc[1]])[0]
    if bat is not None:
        pch = np.clip(x[ich:ich + T], 0, None)
        pdis = np.clip(x[idis:idis + T], 0, None)
        # remove solver round-off so that the reported SOC respects the limits exactly
        pch[pch < 1e-9] = 0.0
        pdis[pdis < 1e-9] = 0.0
    else:
        pch = pdis = None

    out = problem.describe(starts, pch, pdis)
    out.update(milp_objective=float(res.fun), time=elapsed, status=int(res.status),
               message=str(res.message), n_vars=int(nv), n_binary=int(integrality.sum()),
               mip_gap=float(getattr(res, "mip_gap", np.nan) or 0.0))
    return out


def greedy(problem: Problem) -> dict:
    """Rule-based scheduler a microcontroller could run (Sec. 4.5).

    Appliances are placed one at a time, largest energy first, each at the
    start hour that minimises the objective of the partial schedule (cost,
    peak and waiting of the appliances placed so far). The battery then
    follows the price-and-peak rule. About a hundred evaluations, no random
    numbers.
    """
    p = problem
    apps = p.appliances
    t0 = time.perf_counter()
    order = sorted(range(len(apps)), key=lambda a: -apps[a].energy)   # stable for ties
    load = p.fixed_load.astype(float).copy()
    starts = p.pref.astype(int).copy()
    dev_sum = 0.0
    n_eval = 0
    for a in order:
        app = apps[a]
        best = None
        for s in range(app.lo, app.hi + 1):
            trial = load.copy()
            trial[s:s + app.length] += app.power
            dev = abs(s - app.pref) / app.dmax
            F = (p.w1 * float(np.dot(p.price, trial)) * DT / p.C0
                 + p.w2 * trial.max() / p.Pk0
                 + p.w3 * (dev_sum + dev) / p.n_app)
            n_eval += 1
            key = (round(F, 12), abs(s - app.pref), s)
            if best is None or key < best[0]:
                best = (key, s, dev)
        _, s, dev = best
        starts[a] = s
        load[s:s + app.length] += app.power
        dev_sum += dev
    if p.has_battery:
        pch, pdis = p.rule_dispatch(load[None])
        pch, pdis = pch[0], pdis[0]
    else:
        pch = pdis = None
    out = p.describe(starts, pch, pdis)
    out.update(time=time.perf_counter() - t0, n_evals=n_eval + 1)
    return out
