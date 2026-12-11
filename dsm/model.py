"""
System model of the smart home (Chapter 3 of the report).

Contents
--------
* Household data: the seven shiftable appliances (Table 3.1) and the hourly
  non-shiftable demand P_fixed(t) (Fig. 3.2a).
* The three day-ahead tariffs (Table 3.2).
* The battery and its throughput-based degradation cost (Sec. 3.4, Table 3.3).
* The weighted objective F (Eq. 3.13) with a vectorised evaluator that scores
  a whole population at once.
* The three ways of handling the battery inside a metaheuristic (Sec. 4.1):
    "direct" - 24 extra genes u(t) in [-1, 1] with a forward SOC repair,
    "rule"   - the price-and-peak rule,
    "lp"     - an inner linear programme (bi-level) with a cache.

All quantities use T = 24 one-hour slots (t = 0..23, slot t covers t:00 to
(t+1):00 IST) and dt = 1 h, so a power in kW equals the energy of the slot in
kWh.

To use a different household, edit APPLIANCES and FIXED_LOAD below; to use a
different battery, change the defaults of the Battery class.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

T = 24          # number of hourly slots
DT = 1.0        # slot length (h)
HOURS = np.arange(T)


# --------------------------------------------------------------------------
# Household data (Sec. 3.2)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Appliance:
    """A shiftable, non-interruptible appliance.

    The whole run of `length` hours must fit inside the window
    [alpha, beta], so the start hour s satisfies alpha <= s <= beta - length
    (Eq. 3.1).
    """
    name: str
    power: float     # P_a (kW)
    length: int      # L_a (h)
    alpha: int       # window opens (h)
    beta: int        # window closes (h)
    pref: int        # preferred start s_a^pref (h)

    @property
    def lo(self) -> int:
        return self.alpha

    @property
    def hi(self) -> int:
        return self.beta - self.length

    @property
    def energy(self) -> float:
        return self.power * self.length * DT

    @property
    def n_options(self) -> int:
        return self.hi - self.lo + 1

    @property
    def dmax(self) -> int:
        """Largest deviation from the preferred start that the window allows (Eq. 3.12)."""
        return max(self.pref - self.alpha, self.beta - self.length - self.pref)


#: Table 3.1 - shiftable appliances of the simulated household.
APPLIANCES: Tuple[Appliance, ...] = (
    Appliance("Washing machine",   0.50, 2, 6, 22, 19),
    Appliance("Water pump",        0.75, 1, 5, 21, 18),
    Appliance("Dishwasher",        1.20, 2, 8, 24, 20),
    Appliance("Iron",              1.00, 1, 7, 22, 19),
    Appliance("Water heater",      2.00, 1, 5, 11, 7),
    Appliance("E-scooter charger", 0.80, 3, 0, 24, 20),
    Appliance("Vacuum cleaner",    0.80, 1, 8, 21, 18),
)

#: Fig. 3.2a - non-shiftable demand (refrigerator, lights, fans, TV, small
#: appliances), kW per hour, 16.6 kWh/day in total.
FIXED_LOAD = np.array([
    0.45, 0.40, 0.40, 0.40, 0.40, 0.45,   # 00-05
    0.60, 0.80, 0.75, 0.55, 0.50, 0.50,   # 06-11
    0.55, 0.60, 0.55, 0.50, 0.55, 0.70,   # 12-17
    1.00, 1.30, 1.45, 1.40, 1.10, 0.70,   # 18-23
])


# --------------------------------------------------------------------------
# Tariffs (Sec. 3.3, Table 3.2)
# --------------------------------------------------------------------------
NORMAL_RATE = 7.00          # Rs/kWh, DERC domestic 801-1,200 units, FY 2019-20
LOW_FACTOR, HIGH_FACTOR = 0.80, 1.20


def _tariff(low_hours: Sequence[int], high_hours: Sequence[int]) -> np.ndarray:
    price = np.full(T, NORMAL_RATE)
    price[list(low_hours)] = NORMAL_RATE * LOW_FACTOR
    price[list(high_hours)] = NORMAL_RATE * HIGH_FACTOR
    return price


TARIFFS: Dict[str, np.ndarray] = {
    # Rs 7.00/kWh in every hour
    "flat": _tariff([], []),
    # 2023 Rules minimum differentials: 09:00-17:00 at -20 %, 18:00-22:00 at +20 %
    "rules_tod": _tariff(range(9, 17), range(18, 22)),
    # DERC summer ToD slots: 04:00-10:00 at -20 %; 14:00-17:00 and 22:00-01:00 at +20 %
    "derc_tod": _tariff(range(4, 10), [14, 15, 16, 22, 23, 0]),
}

TARIFF_LABELS = {
    "flat": "Flat",
    "rules_tod": "Rules-based ToD",
    "derc_tod": "DERC-slot ToD",
}


# --------------------------------------------------------------------------
# Battery and degradation (Sec. 3.4, Table 3.3)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Battery:
    capacity: float = 5.0           # E_cap (kWh)
    p_max: float = 2.5              # converter power (kW), 0.5C
    eta_c: float = 0.95             # charge efficiency
    eta_d: float = 0.95             # discharge efficiency
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc0: float = 0.50
    cost_per_kwh: float = 15000.0   # installed cost (Rs/kWh)
    cycle_life: float = 6000.0      # cycles at DoD = soc_max - soc_min

    @property
    def dod(self) -> float:
        return self.soc_max - self.soc_min

    @property
    def e_min(self) -> float:
        return self.soc_min * self.capacity

    @property
    def e_max(self) -> float:
        return self.soc_max * self.capacity

    @property
    def e0(self) -> float:
        return self.soc0 * self.capacity

    @property
    def c_bat(self) -> float:
        """Replacement cost of the whole battery (Rs)."""
        return self.cost_per_kwh * self.capacity

    @property
    def c_deg(self) -> float:
        """Degradation cost per kWh of throughput (Eq. 3.8)."""
        return self.c_bat / (2.0 * self.cycle_life * self.capacity * self.dod)

    def resized(self, capacity: float, c_rate: float = 0.5) -> "Battery":
        return replace(self, capacity=capacity, p_max=c_rate * capacity)

    def with_cost(self, cost_per_kwh: float) -> "Battery":
        return replace(self, cost_per_kwh=cost_per_kwh)


# --------------------------------------------------------------------------
# Scenarios (Sec. 3.8, Table 3.4)
# --------------------------------------------------------------------------
SCENARIOS = {
    "S1": dict(battery=False, wear_in_obj=False),   # grid only
    "S2": dict(battery=True, wear_in_obj=False),    # battery, wear reported only
    "S3": dict(battery=True, wear_in_obj=True),     # battery, wear in objective
}

BASE_WEIGHTS = (0.5, 0.3, 0.2)
RHO = 5.0                         # SOC-shortfall penalty weight (Eq. 3.13)
ENCODINGS = ("direct", "rule", "lp")


# --------------------------------------------------------------------------
# Helper functions shared by the problem and the exact methods
# --------------------------------------------------------------------------
def household_load(starts: np.ndarray,
                   appliances: Sequence[Appliance] = APPLIANCES,
                   fixed_load: np.ndarray = FIXED_LOAD) -> np.ndarray:
    """Hourly household load for one or many start vectors (Eqs. 3.2-3.3).

    starts : (n, N) integer array (or (N,)) -> returns (n, 24) (or (24,)).
    """
    s = np.asarray(starts)
    single = s.ndim == 1
    s = np.atleast_2d(s)
    load = np.tile(fixed_load, (s.shape[0], 1)).astype(float)
    for a, app in enumerate(appliances):
        on = (HOURS[None, :] >= s[:, a:a + 1]) & (HOURS[None, :] < s[:, a:a + 1] + app.length)
        load += app.power * on
    return load[0] if single else load


def simulate_soc(pch: np.ndarray, pdis: np.ndarray, battery: Battery) -> np.ndarray:
    """Stored energy E(0..24) for a battery schedule (Eq. 3.5); returns (..., 25)."""
    pch = np.asarray(pch, float)
    pdis = np.asarray(pdis, float)
    delta = battery.eta_c * pch * DT - pdis * DT / battery.eta_d
    e = battery.e0 + np.cumsum(delta, axis=-1)
    e0 = np.full(e.shape[:-1] + (1,), battery.e0)
    return np.concatenate([e0, e], axis=-1)


# --------------------------------------------------------------------------
# The optimisation problem
# --------------------------------------------------------------------------
class Problem:
    """One case: scenario x tariff x weights x battery x battery representation.

    The decision vector x has the 7 appliance start hours first (real-valued,
    rounded and clipped when evaluated) followed, for the direct encoding with
    a battery, by 24 battery genes u(t) in [-1, 1].
    """

    def __init__(self,
                 scenario: str = "S1",
                 tariff: str = "rules_tod",
                 weights: Sequence[float] = BASE_WEIGHTS,
                 battery: Optional[Battery] = None,
                 encoding: str = "direct",
                 rho: float = RHO,
                 appliances: Sequence[Appliance] = APPLIANCES,
                 fixed_load: np.ndarray = FIXED_LOAD,
                 check_energy: bool = True):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        if encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding {encoding!r}")
        self.scenario = scenario
        self.tariff = tariff
        self.price = np.asarray(TARIFFS[tariff], float) if isinstance(tariff, str) else np.asarray(tariff, float)
        self.w1, self.w2, self.w3 = map(float, weights)
        self.has_battery = SCENARIOS[scenario]["battery"]
        self.wear_in_obj = SCENARIOS[scenario]["wear_in_obj"]
        self.battery = (battery or Battery()) if self.has_battery else None
        self.encoding = encoding if self.has_battery else "none"
        self.rho = rho
        self.appliances = tuple(appliances)
        self.fixed_load = np.asarray(fixed_load, float)
        self.check_energy = check_energy

        self.n_app = len(self.appliances)
        self.power = np.array([a.power for a in self.appliances])
        self.length = np.array([a.length for a in self.appliances])
        self.lo = np.array([a.lo for a in self.appliances], float)
        self.hi = np.array([a.hi for a in self.appliances], float)
        self.pref = np.array([a.pref for a in self.appliances], float)
        self.dmax = np.array([a.dmax for a in self.appliances], float)
        self.total_energy = self.fixed_load.sum() * DT + float(np.sum(self.power * self.length)) * DT

        # Unscheduled reference (no battery, every appliance at its preferred hour)
        base_load = household_load(self.pref.astype(int), self.appliances, self.fixed_load)
        self.base_load = base_load
        self.C0 = float(np.dot(self.price, base_load) * DT)
        self.Pk0 = float(base_load.max())

        # Decision-vector bounds
        lb, ub = list(self.lo), list(self.hi)
        if self.encoding == "direct":
            lb += [-1.0] * T
            ub += [1.0] * T
        self.lb = np.array(lb, float)
        self.ub = np.array(ub, float)
        self.dim = len(self.lb)
        self.int_mask = np.zeros(self.dim, bool)
        self.int_mask[:self.n_app] = True

        # Inner-LP data and cache
        self.lp_cache: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray]] = {}
        self.lp_solves = 0
        if self.encoding == "lp":
            self._build_lp()

    # ------------------------------------------------------------------
    @property
    def c_deg_obj(self) -> float:
        """Degradation cost that enters the objective (0 in S1 and S2)."""
        return self.battery.c_deg if (self.has_battery and self.wear_in_obj) else 0.0

    @property
    def label(self) -> str:
        return f"{self.scenario}/{self.tariff}/{self.encoding}"

    def reset_cache(self) -> None:
        self.lp_cache.clear()
        self.lp_solves = 0

    # ------------------------------------------------------------------
    # Populations
    # ------------------------------------------------------------------
    def random_population(self, n: int, rng: np.random.Generator, integer: bool = True) -> np.ndarray:
        """Random feasible population; appliance genes are integers if `integer`."""
        X = self.lb + rng.random((n, self.dim)) * (self.ub - self.lb)
        if integer:
            k = self.n_app
            X[:, :k] = rng.integers(self.lo.astype(int), self.hi.astype(int) + 1, size=(n, k))
        return X

    def decode_starts(self, X: np.ndarray) -> np.ndarray:
        """Round and clip the appliance genes into their windows (the only repair needed)."""
        X = np.atleast_2d(X)
        return np.clip(np.rint(X[:, :self.n_app]), self.lo, self.hi).astype(int)

    # ------------------------------------------------------------------
    # Battery dispatch for the three representations
    # ------------------------------------------------------------------
    def dispatch(self, X: np.ndarray, starts: np.ndarray, load: np.ndarray):
        n = load.shape[0]
        if not self.has_battery:
            z = np.zeros((n, T))
            return z, z.copy()
        if self.encoding == "direct":
            return self._dispatch_direct(X[:, self.n_app:self.n_app + T], load)
        if self.encoding == "rule":
            return self.rule_dispatch(load)
        return self._dispatch_lp(starts, load)

    def _dispatch_direct(self, U: np.ndarray, load: np.ndarray):
        """Forward pass that clips each request u(t)*Pmax to power, SOC and load limits."""
        b = self.battery
        n = load.shape[0]
        pch = np.zeros((n, T))
        pdis = np.zeros((n, T))
        e = np.full(n, b.e0)
        for t in range(T):
            req = U[:, t] * b.p_max
            ch_room = np.maximum(b.e_max - e, 0.0) / (b.eta_c * DT)
            dis_room = np.maximum(e - b.e_min, 0.0) * b.eta_d / DT
            ch = np.where(req > 0, np.minimum(req, ch_room), 0.0)
            dis = np.where(req < 0, np.minimum(np.minimum(-req, dis_room), load[:, t]), 0.0)
            pch[:, t] = ch
            pdis[:, t] = dis
            e = e + b.eta_c * ch * DT - dis * DT / b.eta_d
        return pch, pdis

    def rule_dispatch(self, load: np.ndarray):
        """Price-and-peak rule (Sec. 4.1b).

        P* is halfway between the day's mean and peak household load. In the
        cheapest-price hours the battery charges without lifting the import
        above P*; in any hour where the load exceeds P* it discharges the
        excess, never going below its starting energy. Wear is ignored.
        """
        b = self.battery
        load = np.atleast_2d(load)
        n = load.shape[0]
        pstar = 0.5 * (load.mean(axis=1) + load.max(axis=1))
        cheap = np.isclose(self.price, self.price.min())
        pch = np.zeros((n, T))
        pdis = np.zeros((n, T))
        e = np.full(n, b.e0)
        for t in range(T):
            excess = load[:, t] - pstar
            dis_room = np.maximum(e - b.e0, 0.0) * b.eta_d / DT
            dis = np.where(excess > 0, np.minimum(np.minimum(excess, b.p_max), dis_room), 0.0)
            ch = np.zeros(n)
            if cheap[t]:
                ch_room = np.maximum(b.e_max - e, 0.0) / (b.eta_c * DT)
                ch = np.where(excess < 0, np.minimum(np.minimum(-excess, b.p_max), ch_room), 0.0)
            pch[:, t] = ch
            pdis[:, t] = dis
            e = e + b.eta_c * ch * DT - dis * DT / b.eta_d
        return pch, pdis

    # ---- inner LP (bi-level representation) ---------------------------
    def _build_lp(self) -> None:
        """Static part of the inner LP: x = [pch(24), pdis(24), E(1..24), Ppk]."""
        b = self.battery
        nv = 3 * T + 1
        self._lp_nv = nv
        ich, idis, ie, ipk = 0, T, 2 * T, 3 * T
        c = np.zeros(nv)
        c[ich:ich + T] = self.w1 / self.C0 * (self.price + self.c_deg_obj) * DT
        c[idis:idis + T] = self.w1 / self.C0 * (-self.price + self.c_deg_obj) * DT
        c[ipk] = self.w2 / self.Pk0
        A_eq = np.zeros((T, nv))
        b_eq = np.zeros(T)
        for t in range(T):
            A_eq[t, ie + t] = 1.0
            if t > 0:
                A_eq[t, ie + t - 1] = -1.0
            A_eq[t, ich + t] = -b.eta_c * DT
            A_eq[t, idis + t] = DT / b.eta_d
        b_eq[0] = b.e0
        A_ub = np.zeros((T, nv))
        for t in range(T):                     # load + pch - pdis <= Ppk
            A_ub[t, ich + t] = 1.0
            A_ub[t, idis + t] = -1.0
            A_ub[t, ipk] = -1.0
        bounds = np.zeros((nv, 2))
        bounds[ich:ich + T] = (0.0, b.p_max)
        bounds[idis:idis + T] = (0.0, b.p_max)
        bounds[ie:ie + T] = (b.e_min, b.e_max)
        bounds[ie + T - 1, 0] = max(b.e_min, b.e0)      # E(24) >= E(0)  (Eq. 3.7)
        bounds[ipk] = (0.0, np.inf)
        self._lp = dict(c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, bounds=bounds)

    def lp_battery(self, load_row: np.ndarray):
        """Optimal battery schedule for a fixed appliance schedule (cost and peak terms of F)."""
        lp = self._lp
        bounds = lp["bounds"].copy()
        bounds[T:2 * T, 1] = np.minimum(self.battery.p_max, load_row)   # no export
        res = linprog(lp["c"], A_ub=lp["A_ub"], b_ub=-load_row, A_eq=lp["A_eq"],
                      b_eq=lp["b_eq"], bounds=bounds, method="highs")
        self.lp_solves += 1
        if res.status != 0:
            raise RuntimeError(f"inner LP failed: {res.message}")
        x = res.x
        pch = np.clip(x[:T], 0.0, None)
        pdis = np.clip(x[T:2 * T], 0.0, None)
        return pch, pdis

    def _dispatch_lp(self, starts: np.ndarray, load: np.ndarray):
        n = load.shape[0]
        pch = np.zeros((n, T))
        pdis = np.zeros((n, T))
        for i in range(n):
            key = tuple(int(v) for v in starts[i])
            hit = self.lp_cache.get(key)
            if hit is None:
                hit = self.lp_battery(load[i])
                self.lp_cache[key] = hit
            pch[i], pdis[i] = hit
        return pch, pdis

    # ------------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------------
    def waiting(self, starts: np.ndarray) -> np.ndarray:
        """Normalised waiting time W (Eq. 3.12)."""
        s = np.atleast_2d(starts)
        return np.mean(np.abs(s - self.pref) / self.dmax, axis=1)

    def parts(self, starts: np.ndarray, load: np.ndarray, pch: np.ndarray, pdis: np.ndarray) -> Dict[str, np.ndarray]:
        """Every metric of Chapter 3 for a batch of complete solutions."""
        imp = load + pch - pdis                                   # Eq. 3.9
        energy_cost = imp @ self.price * DT
        throughput = (pch + pdis).sum(axis=1) * DT
        c_deg = self.battery.c_deg if self.has_battery else 0.0
        wear = c_deg * throughput
        cost_obj = energy_cost + (wear if self.wear_in_obj else 0.0)  # Eq. 3.10
        peak = imp.max(axis=1)                                     # Eq. 3.11
        par = load.max(axis=1) / load.mean(axis=1)
        W = self.waiting(starts)
        if self.has_battery:
            b = self.battery
            e_end = b.e0 + (b.eta_c * pch * DT - pdis * DT / b.eta_d).sum(axis=1)
            shortfall = np.maximum(0.0, b.e0 - e_end) / b.capacity
        else:
            shortfall = np.zeros(load.shape[0])
        # Numerical noise of the forward pass must not count as a shortfall
        shortfall = np.where(shortfall < 1e-9, 0.0, shortfall)
        F = (self.w1 * cost_obj / self.C0 + self.w2 * peak / self.Pk0
             + self.w3 * W + self.rho * shortfall)                 # Eq. 3.13
        return dict(F=F, energy_cost=energy_cost, wear=wear, true_cost=energy_cost + wear,
                    cost_obj=cost_obj, peak=peak, par=par, W=W, throughput=throughput,
                    import_energy=imp.sum(axis=1) * DT, shortfall=shortfall, imp=imp)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Objective F for every row of X (vectorised over the population)."""
        X = np.atleast_2d(np.asarray(X, float))
        starts = self.decode_starts(X)
        load = household_load(starts, self.appliances, self.fixed_load)
        if self.check_energy:                                       # Eq. 3.4
            if not np.allclose(load.sum(axis=1) * DT, self.total_energy, atol=1e-9):
                raise AssertionError("energy conservation violated by a schedule")
        pch, pdis = self.dispatch(X, starts, load)
        return self.parts(starts, load, pch, pdis)["F"]

    __call__ = evaluate

    # ------------------------------------------------------------------
    # Full description of a single solution (for tables and figures)
    # ------------------------------------------------------------------
    def describe(self, starts: Sequence[int], pch=None, pdis=None) -> dict:
        starts = np.asarray(starts, int)
        load = household_load(starts, self.appliances, self.fixed_load)
        if pch is None or not self.has_battery:
            pch = np.zeros(T)
            pdis = np.zeros(T)
        pch = np.asarray(pch, float)
        pdis = np.asarray(pdis, float)
        p = self.parts(starts[None], load[None], pch[None], pdis[None])
        out = {k: float(v[0]) for k, v in p.items() if k != "imp"}
        out.update(
            starts=[int(s) for s in starts],
            load=load.round(6).tolist(),
            imp=p["imp"][0].round(6).tolist(),
            pch=pch.round(6).tolist(),
            pdis=pdis.round(6).tolist(),
            soc=(simulate_soc(pch, pdis, self.battery) / self.battery.capacity).round(6).tolist()
            if self.has_battery else None,
        )
        return out

    def describe_x(self, x: np.ndarray) -> dict:
        """Describe a decision vector found by a metaheuristic."""
        X = np.atleast_2d(np.asarray(x, float))
        starts = self.decode_starts(X)
        load = household_load(starts, self.appliances, self.fixed_load)
        pch, pdis = self.dispatch(X, starts, load)
        return self.describe(starts[0], pch[0], pdis[0])

    def baseline(self) -> dict:
        """Unscheduled household: every appliance at its preferred hour, no battery."""
        load = self.base_load
        return dict(load=load.round(6).tolist(), energy=float(load.sum() * DT),
                    cost=self.C0, peak=self.Pk0, par=float(load.max() / load.mean()),
                    starts=self.pref.astype(int).tolist())


def search_space_size(appliances: Sequence[Appliance] = APPLIANCES) -> int:
    n = 1
    for a in appliances:
        n *= a.n_options
    return n
