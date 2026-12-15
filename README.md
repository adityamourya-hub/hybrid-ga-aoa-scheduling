<div align="center">

#  Hybrid GA–AOA Smart-Home Scheduler

**Tell it what you need to run tomorrow. It tells you *when* to run it, and when to charge
your home battery, so the bill and the evening peak both come down.**

Day-ahead demand side management for an Indian household with battery storage,
benchmarked against the exact optimum.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy · SciPy](https://img.shields.io/badge/NumPy%20%C2%B7%20SciPy-numerical-013243?logo=numpy&logoColor=white)
![Solver](https://img.shields.io/badge/exact%20solver-HiGHS%20MILP-2E7D32)
![Tests](https://img.shields.io/badge/tests-21%20pytest-6A4CE2)
![Project](https://img.shields.io/badge/B.Tech%20Project-NSUT%20EE-B71C1C)

<img src="figures/fig0_overview.png" alt="One Delhi household: today's load peaks at 3.95 kW in the evening; the smart plan cuts it to 2.45 kW and, with a battery, to 1.47 kW" width="100%">

</div>

---

## 

Every evening, Indian homes switch on everything at once: lights, cooking, the geyser,
the washing machine, the e-scooter charger. That creates a sharp **evening peak**,
which is the most expensive power for the grid to supply. India's **Time-of-Day (ToD)
tariff** rules (Electricity (Rights of Consumers) Amendment Rules, 2023) now make
that peak cost more and solar-hour power cost less.

Many appliances don't care *exactly* when they run, as long as they finish inside the
hours you allow. This project builds a **home energy management system (HEMS)** that
uses that freedom. For the next day it chooses:

1. a **start time for each flexible appliance**, inside the window you allow, and
2. an hour-by-hour **charge/discharge plan for a home battery**, counting the wear each cycle causes,

so that **cost, peak demand and your inconvenience** are balanced, with weights you set.

---

## What it does for one household

The study models an upper-middle-income Delhi home: 26.95 kWh a day, seven flexible
appliances and a 5 kWh battery, on a Rules-based ToD tariff (09:00–17:00 at −20 %,
18:00–22:00 at +20 %).

| | Today (no plan) | Smart plan | Smart plan + 5 kWh battery |
|---|:---:|:---:|:---:|
| **Daily cost** | Rs 200.41 | **Rs 187.60** (−6.4 %) | Rs 192.49 ¹ |
| **Highest draw from the grid** | 3.95 kW | **2.45 kW** (−38 %) | **1.47 kW** (−63 %) |
| **Yearly saving** | – | **≈ Rs 4,700** | ≈ Rs 2,900 |

¹ Includes Rs 9.92/day of battery wear. Without counting wear the bill *looks* like
Rs 183.87, a trap the model is built to avoid.

**The plan it hands the family for tomorrow** (with the battery, and wear counted):

```text
Washing machine    18:00 - 20:00   (you asked for 19:00)
Water pump         16:00 - 17:00   (you asked for 18:00)
Dishwasher         22:00 - 24:00   (you asked for 20:00)
Iron               15:00 - 16:00   (you asked for 19:00)
Water heater       07:00 - 08:00
E-scooter charger  12:00 - 15:00   (you asked for 20:00)
Vacuum cleaner     17:00 - 18:00   (you asked for 18:00)
Bill + battery wear: Rs 192.49/day   Peak from grid: 1.47 kW
```

The battery charges in the cheap midday hours and covers the 07:00 geyser and the
late-evening dishwasher, so grid import never goes above 1.47 kW all day
([Fig. 5.4](figures/fig5_4_s3_operation.png)).

<details>
<summary>Code that prints this plan</summary>

```python
from dsm import APPLIANCES, Problem, solve_milp

plan = solve_milp(Problem("S3", "rules_tod"))   # home battery + wear cost, ToD tariff
for app, start in zip(APPLIANCES, plan["starts"]):
    note = "" if start == app.pref else f"   (you asked for {app.pref:02d}:00)"
    print(f"{app.name:18s} {start:02d}:00 - {start + app.length:02d}:00{note}")
print(f"Bill + battery wear: Rs {plan['true_cost']:.2f}/day   Peak from grid: {plan['peak']:.2f} kW")
```
</details>

---

## Who can use this

| Who | The practical question | What to run |
|---|---|---|
| 🏠 **Households & smart-home apps** | *"When should I run each appliance tomorrow?"* | `solve_milp(Problem(...))` gives the day plan in under 2 s ([example](#-plan-your-own-home)) |
| 🔋 **Anyone thinking of buying a home battery** | *"Will a battery pay for itself on my tariff?"* | Battery-cost study (E5): on bill savings alone, the battery is worth cycling only at about Rs 7,500/kWh installed or less. Even then it saves Rs 380–1,378 a year. Its real value is peak cutting and backup. |
| ⚡ **Utilities, DISCOMs & regulators** | *"How does a ToD tariff move household peaks?"* | Three tariffs compared (flat, 2023 Rules, DERC slots): shifting saves Rs 4,676/yr under the Rules tariff and Rs 1,635/yr under DERC slots, and only cuts the peak under a flat tariff |
| 🎓 **Students & researchers** | *"Is my metaheuristic actually good, or just lucky?"* | A ready fair-comparison harness: equal evaluation budgets, 30 seeds, Wilcoxon tests and the exact MILP optimum as the yardstick |
| 🚗 **EV / solar / appliance makers** | *"Can my product schedule itself around the tariff?"* | Swap in your own appliance list (e.g. a 3.3 kW EV charger) and get its best charging window |

---

## What we found

- **Smart timing alone pays.** On the ToD tariff, the optimal plan cuts cost by **6.4 %**
  and the evening peak by **38 %**, while moving appliances only modestly.
- **A battery is a peak-shaver, not a money-maker (yet).** It cuts the peak by **63 %**,
  but once wear is priced in (Rs 15,000/kWh) it adds Rs 4.89/day compared with smart timing alone.
  **Ignoring battery wear makes a loss look like a saving.**
- **The published hybrid GA→AOA is not better than plain GA** when both get the same
  4,000 evaluations. It is never significantly better than GA (Wilcoxon, 30 runs), and
  GA and the hybrid both beat AOA in 8 of 9 cases.
- **How you encode the battery matters more than which algorithm you pick.** With 24
  battery genes, every metaheuristic stays **7–18 %** from the optimum. With an exact
  inner LP for the battery, the gap falls below **0.7 %**.
- **For a single linear home, use the exact solver.** The MILP finds the *proven* optimum
  in under 2 seconds. Metaheuristics earn their place only when the model has non-linear
  parts that an MILP can't express.

---

## 🚀 Run it in 2 minutes

```bash
git clone https://github.com/adityamourya-hub/hybrid-ga-aoa-scheduling.git
cd hybrid-ga-aoa-scheduling
pip install -r requirements.txt          # NumPy, SciPy >= 1.9, Matplotlib

python run_experiments.py                # all main experiments (~2 min on 2 cores)
python run_encoding.py                   # battery-encoding study (~8 min)
python make_figures.py                   # -> figures/
python make_tables.py                    # -> results/tables.md
python -m pytest -q                      # 21 checks against the report's numbers
```

No need to run anything to look around: `results/` and `figures/` already hold a
complete run (30 seeds per point).

<details open><summary>What that looks like on a fresh clone (re-run 2026-12-12, 2-core Linux box, 2 min 21 s)</summary>

![Fresh run](figures/demo_run_log.png)

Every MILP optimum and algorithm gap above matches `results/`. All 21 tests that check the report's
numbers pass on the regenerated results.

</details>

### 🏡 Plan your own home

```python
from dsm import Appliance, FIXED_LOAD, Problem, solve_milp

my_home = [
    #          name              kW  hours  window  preferred start
    Appliance("Washing machine", 0.5,  2,   7, 23,   20),
    Appliance("EV charger",      3.3,  4,   0, 24,   19),
    Appliance("Geyser",          2.0,  1,   5, 10,    7),
    Appliance("Dishwasher",      1.2,  2,  13, 24,   21),
]
p = Problem("S1", "rules_tod", appliances=my_home, fixed_load=FIXED_LOAD)
best = solve_milp(p)
print(best["starts"], f"Rs {best['true_cost']:.2f}/day vs Rs {p.C0:.2f},",
      f"peak {best['peak']:.2f} kW vs {p.Pk0:.2f} kW")
# [20, 13, 7, 21] Rs 232.19/day vs Rs 264.53, peak 3.90 kW vs 6.40 kW
```

Here the EV charger moves from 19:00 to 13:00. That saves **Rs 32/day (~Rs 11,800 a year)**
and cuts the peak from 6.4 kW to 3.9 kW.

Options: scenario `"S1"` (no battery), `"S2"` (battery, wear ignored) or `"S3"` (battery,
wear counted); tariff `"flat"`, `"rules_tod"` or `"derc_tod"`; `weights=(cost, peak, comfort)`;
`battery=Battery(capacity=10, p_max=5)`. To compare against a metaheuristic, use
`run_algorithm("Hybrid", p, budget=4000, seed=1)`.

---

## 🧠 How it works

```mermaid
flowchart LR
    A["🧺 Appliance requests<br/>power · run time · allowed window"] --> O
    B["💰 Tomorrow's tariff<br/>flat · 2023 ToD · DERC slots"] --> O
    C["🔋 Battery<br/>5 kWh · 2.5 kW · wear cost"] --> O
    O{{"Optimiser<br/>GA · AOA · Hybrid GA→AOA<br/>Greedy rule · Exact MILP"}} --> P["📅 Day plan<br/>start times + battery schedule"]
    P --> R["📊 Report<br/>bill · peak · comfort · battery wear"]
```

**One objective, three goals.** Every plan is scored as

$$F = w_1\,\frac{\text{cost (incl. battery wear)}}{\text{cost today}} + w_2\,\frac{\text{peak}}{\text{peak today}} + w_3\,\text{waiting}$$

with default weights (0.5, 0.3, 0.2), so the unscheduled home always scores 0.80 and lower is better.
Every appliance runs its full cycle inside its window, daily energy is unchanged, and the
battery never exports and ends the day at least as full as it started.

**Five ways to solve it:**

| Method | What it is | Role here |
|---|---|---|
| **GA** | Genetic algorithm: tournament selection, uniform crossover, mutation, elitism | Strong all-rounder |
| **AOA** | Archimedes Optimization Algorithm (Hashim et al., 2021) | Physics-inspired search |
| **Hybrid GA→AOA** | GA explores for half the budget, then AOA refines (El-Afifi et al., 2024) | The method under test |
| **Greedy rule** | Places appliances one by one; the battery follows a price-and-peak rule | What a microcontroller could run |
| **Exact MILP** | Mixed-integer linear programme, HiGHS solver | Proven optimum, the yardstick |

**Fair by design:** every metaheuristic gets exactly 4,000 objective evaluations, 30
seeded runs, a Wilcoxon rank-sum test, and its gap to the MILP optimum.

---

## 📈 Results gallery

| Before vs. after (no battery) | How the battery is used |
|:---:|:---:|
| <img src="figures/fig5_1_s1_load.png" width="420"> | <img src="figures/fig5_4_s3_operation.png" width="420"> |
| **Algorithm spread over 30 runs** | **Battery encoding beats algorithm choice** |
| <img src="figures/fig5_5_final_F_boxplots.png" width="420"> | <img src="figures/fig5_8_battery_encoding.png" width="420"> |
| **Cost vs. peak trade-off** | **Is a bigger battery better?** |
| <img src="figures/fig5_9_cost_peak_tradeoff.png" width="420"> | <img src="figures/fig5_10_battery_size.png" width="420"> |

Every table of the report, regenerated with the report's own numbers alongside, is in
[`results/tables.md`](results/tables.md).

---

## 📁 Repository map

```
dsm/model.py         household, tariffs, battery + wear model, fast vectorised evaluator
dsm/algorithms.py    GA, AOA, hybrid GA->AOA with a shared evaluation counter
dsm/exact.py         exact MILP (HiGHS) and greedy rule-based scheduler
dsm/runner.py        parallel runs, statistics, JSON I/O
run_experiments.py   E1-E5: baseline, algorithm comparison, budget, weights, battery size & cost
run_encoding.py      E8: three ways of handling the battery inside the search
make_figures.py      figures/   ·   make_tables.py -> results/tables.md
tests/               21 regression tests against the report
```

To model a different home, edit `APPLIANCES` and `FIXED_LOAD` in `dsm/model.py`. For a
different battery, change the defaults of `Battery`.

<details>
<summary><b>🔬 Reproducing the report (details)</b></summary>

<br>

| Experiment | Script | Report output |
|---|---|---|
| E1 baseline, MILP optimum, greedy (9 cases) | `run_experiments.py` | Sec. 5.1, Table 5.1, Figs 5.1–5.4 |
| E2 GA / AOA / hybrid, 9 cases × 30 runs | `run_experiments.py` | Tables 5.2–5.4, Figs 5.5, 5.6 |
| E3 evaluation budget 1k–32k, hand-over 25/50/75 % | `run_experiments.py` | Fig 5.7, Sec. 5.5 |
| E4 weight sets, cost–peak trade-off | `run_experiments.py` | Table 5.6, Fig 5.9 |
| E5 battery size and battery cost | `run_experiments.py` | Table 5.7, Fig 5.10 |
| E8 battery representation (direct / rule / inner LP) | `run_encoding.py` | Table 5.5, Fig 5.8 |

Use `--runs 5` for a quick smoke test, `--workers N` to set the number of processes, and
`run_experiments.py --only E2 E3` to run a subset.

**Reproduced exactly** (deterministic): the baseline (26.95 kWh, 3.95 kW, PAR 3.52, Rs
188.65 / 200.41 / 187.39), all nine MILP optima, every row of Table 5.1 including the
greedy scheduler, all nine greedy gaps, the MILP columns of Table 5.6, and all of Table 5.7.

**Close, not identical** (random runs): of the 57 comparable GA/AOA/hybrid mean gaps, 56
are within 1 percentage point of the report (median difference 0.1). The exception is the
peak-only weight set in S3 (59.6 % vs 64.7 %), whose run-to-run spread is about 11 points.
All statistical conclusions are unchanged. Re-running this code with the same seeds
(1000–1029) gives these results exactly.

**Implementation choices where the report leaves details open:** `FIXED_LOAD` is read from
Fig. 3.2a. It sums to 16.6 kWh and reproduces every baseline cost and MILP optimum. In the
GA, integer mutation resets the hour or shifts it by ±1/±2 h with equal probability. AOA
uses T = C3·TF as in Eq. (4.5), keeps positions continuous, rounds them only when they are
evaluated, and carries the normalised acceleration to the next iteration. In the battery
rule, the "cheapest hours" are all hours at the day's minimum price. Greedy ties go to the
hour closest to the preferred start. The inner LP is cached per run, and cached look-ups
still count as evaluations.

**Run times (2-core cloud machine):** MILP 0.2–1.2 s · one metaheuristic run 0.02–0.05 s ·
one inner-LP run 3–6 s · `run_experiments.py` ~2 min · `run_encoding.py` ~7.5 min.

</details>

---

## 🎓 Project

**Day-Ahead Demand Side Management of a Smart Home with Battery Storage Using Hybrid GA–AOA Scheduling**
B.Tech Project-II (End-Semester), Department of Electrical Engineering,
Netaji Subhas University of Technology (NSUT), New Delhi, December 2026.

**Author:** Aditya Mourya · **Supervisor:** Dr. Ankit Kumar Singh

### Key references

1. M. I. El-Afifi et al., "Demand side management strategy for smart building using multi-objective hybrid optimization technique," *Results in Engineering*, vol. 22, 102265, 2024.
2. F. A. Hashim et al., "Archimedes optimization algorithm," *Applied Intelligence*, vol. 51, pp. 1531–1551, 2021.
3. V. V. Babu et al., "Multi-objective genetic algorithm based energy management system considering optimal utilization of grid and degradation of battery storage in microgrid," *Energy Reports*, vol. 9, 2023.
4. Ministry of Power, *Electricity (Rights of Consumers) Amendment Rules, 2023*; DERC Tariff Schedule FY 2019-20.
5. Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method," *Math. Prog. Comp.*, vol. 10, 2018 (HiGHS).

<div align="center">
<sub>If this helped you schedule smarter, a ⭐ on the repo is appreciated.</sub>
</div>

<!-- portfolio-context -->
**Research track — Dynamics.** Constrained optimization of household energy scheduling against numerical baselines. [Research index](https://github.com/adityamourya-hub).
<!-- /portfolio-context -->
