# Day-Ahead DSM of a Smart Home with Battery Storage — Hybrid GA–AOA Scheduling

Simulation code for the B.Tech Project-II end-semester report *"Day-Ahead Demand Side
Management of a Smart Home with Battery Storage Using Hybrid GA–AOA Scheduling"*
(Department of Electrical Engineering, NSUT, December 2026).

The code schedules the seven shiftable appliances of a grid-connected Delhi household
and a 5 kWh home battery for the next day. It minimises a weighted sum of daily cost
(including battery wear), peak grid import and user waiting time. It compares GA, AOA
and the hybrid GA→AOA scheduler at an equal budget of 4,000 evaluations over 30 runs,
and measures every method against the exact MILP optimum.

## Quick start

```bash
pip install -r requirements.txt        # Python 3.10+, NumPy, SciPy >= 1.9, Matplotlib

python run_experiments.py              # E1-E5  (~2 min on 2 cores)
python run_encoding.py                 # E8     (~7-8 min on 2 cores, inner-LP runs dominate)
python make_figures.py                 # figures/*.png
python make_tables.py                  # results/tables.md
python -m pytest -q                    # 21 regression tests (~10 s)
```

Add `--runs 5` to either experiment script for a quick smoke test, and `--workers N` to
set the number of parallel processes (default: all cores). `run_experiments.py --only E2 E3`
runs a subset.

The `results/` and `figures/` folders already contain the output of a complete run
(30 runs, seeds 1000–1029), so the tables and figures can be inspected without running anything.

## Project layout

```
btp_code/
├── dsm/
│   ├── model.py        household data, tariffs, battery + degradation model,
│   │                   vectorised evaluator, price-and-peak rule, inner LP dispatch
│   ├── algorithms.py   GA, AOA and hybrid GA->AOA with a shared evaluation counter
│   ├── exact.py        MILP benchmark (HiGHS via scipy.optimize.milp) and greedy scheduler
│   └── runner.py       parallel runs, statistics (Wilcoxon rank-sum), JSON I/O
├── run_experiments.py  E1-E5: Tables 5.1-5.4, 5.6, 5.7; Figs 5.1-5.7, 5.9, 5.10
├── run_encoding.py     E8: battery-encoding study, Table 5.5, Fig 5.8
├── make_figures.py     Figs 3.2 and 5.1-5.10 from the saved results
├── make_tables.py      Tables 3.1 and 5.1-5.7 (Markdown), with the report's values alongside
├── tests/test_model.py regression tests against the report's deterministic numbers
├── results/            raw JSON results + tables.md
└── figures/            PNG figures
```

| Experiment | Script | Report output |
|---|---|---|
| E1 baseline, MILP optimum, greedy (9 cases) | `run_experiments.py` | Sec. 5.1, Table 5.1, Figs 5.1–5.4 |
| E2 GA / AOA / hybrid, 9 cases × 30 runs | `run_experiments.py` | Tables 5.2–5.4, Figs 5.5, 5.6 |
| E3 evaluation budget 1k–32k, hand-over 25/50/75 % | `run_experiments.py` | Fig 5.7, Sec. 5.5 |
| E4 weight sets, cost–peak trade-off | `run_experiments.py` | Table 5.6, Fig 5.9 |
| E5 battery size and battery cost | `run_experiments.py` | Table 5.7, Fig 5.10 |
| E8 battery representation (direct / rule / inner LP) | `run_encoding.py` | Table 5.5, Fig 5.8 |

## Model summary (Chapter 3)

* **Time:** 24 one-hour slots (IST), Δt = 1 h.
* **Appliances (Table 3.1):** washing machine, water pump, dishwasher, iron, water heater,
  e-scooter charger, vacuum cleaner. Non-interruptible, each must run inside its window.
  10.35 kWh/day in total, 92,664,000 feasible schedules.
* **Non-shiftable load:** `FIXED_LOAD` in `dsm/model.py`, 16.6 kWh/day, 0.40 kW at night to 1.45 kW at 20:00.
* **Tariffs (Table 3.2):** flat Rs 7.00/kWh; Rules-based ToD (09–17 h −20 %, 18–22 h +20 %);
  DERC-slot ToD (04–10 h −20 %, 14–17 h and 22–01 h +20 %).
* **Battery (Table 3.3):** 5 kWh LFP, 2.5 kW, η = 0.95/0.95, SOC 10–90 %, start 50 %, end ≥ start,
  no export. Degradation c_deg = C_bat / (2 N_cyc E_cap DoD) = Rs 1.5625 per kWh of throughput.
* **Objective (Eq. 3.13):** F = w1·C/C0 + w2·Ppk/Ppk0 + w3·W + ρ·SOC-shortfall, base weights (0.5, 0.3, 0.2), ρ = 5.
* **Scenarios:** S1 grid only; S2 battery, wear reported but not optimised; S3 battery with wear in the objective.

To study another household, edit `APPLIANCES` and `FIXED_LOAD` in `dsm/model.py`. For another
battery, change the defaults of the `Battery` class.

### Using the package directly

```python
from dsm import Problem, solve_milp, run_algorithm, greedy

p = Problem("S3", "rules_tod", weights=(0.5, 0.3, 0.2), encoding="direct")  # or "rule", "lp"
opt = solve_milp(p)                       # exact optimum: opt["F"], opt["starts"], opt["soc"], ...
run = run_algorithm("Hybrid", p, budget=4000, seed=1000)
print(opt["F"], run.best_f, 100 * (run.best_f - opt["F"]) / opt["F"])
print(p.describe_x(run.best_x))           # cost, peak, PAR, W, battery schedule of the best run
```

## Reproduction status

`results/tables.md` shows every table with the report's own value in brackets.

**Reproduced exactly (deterministic):**

* Unscheduled baseline: 26.95 kWh, peak 3.95 kW, PAR 3.52; cost Rs 188.65 / 200.41 / 187.39.
* All nine MILP optima of Table 5.3 (0.7211 … 0.6770), with 223 variables (126 binary).
* Every row of Table 5.1, including the greedy scheduler (Rs 191.27 + 4.47 wear, 2.45 kW, W = 0.304).
* All nine greedy gaps of Table 5.3.
* Table 5.6 MILP columns, all of Table 5.7, and the end points of Figs 5.9 and 5.10.

**Close but not identical (random runs):** the GA/AOA/hybrid statistics of Tables 5.2–5.6.
Of the 57 mean gaps that can be compared, 56 are within 1 percentage point of the report
(77 % within 0.5; median difference 0.1). The one exception is the peak-only weight set
(0, 1, 0) in S3 (Table 5.6): 59.6 % here against 64.7 % in the report. That case has a
standard deviation of about 11 points across runs, so the difference is within run-to-run
spread. The ordering and every statistical conclusion are the same: the hybrid is never significantly better than GA, GA and the hybrid beat AOA in 8 of 9
cases, the direct battery encoding stays 7–17 % from the optimum, and the inner LP brings the
gap below 0.7 %.

The run-to-run numbers differ because the report's original source was not available. This
package was rebuilt from the report's description, so random-number usage inside the
operators is not the same. Re-running *this* code with the same seeds reproduces *these*
results exactly. If the report states that its numbers are reproduced exactly (Appendix A),
either update the metaheuristic rows of Tables 5.2–5.6 from `results/tables.md` or reword
that sentence.

**Implementation choices where the report leaves details open:**

* `FIXED_LOAD` is read from Fig. 3.2a. It sums to exactly 16.6 kWh and reproduces all three
  baseline costs and every MILP optimum, so it is consistent with the data the report used.
* GA integer mutation: a mutated start hour is reset to a random feasible hour or moved by ±1/±2 h,
  with equal probability.
* AOA: T = C3·TF as written in Eq. (4.5); positions stay continuous and are rounded only when evaluated.
  The normalised acceleration is carried to the next iteration.
* Price-and-peak rule: "cheapest hours" are all hours at the day's minimum price (every hour
  under the flat tariff). This choice reproduces the greedy row of Table 5.1 exactly.
* Greedy ties are broken by closeness to the preferred hour, then by the earlier hour.
* Inner LP: the result for each distinct appliance schedule is cached per run, and cached
  look-ups still count as evaluations.

Figures 1.1, 1.2, 3.1, 4.1 and 4.2 of the report are conceptual diagrams, not simulation
outputs, so they are not generated here.

## Measured run times (2-core cloud machine)

| Step | Time |
|---|---|
| One MILP solve | 0.2–1.2 s |
| One GA / AOA / hybrid run, 4,000 evaluations, direct encoding | 0.02–0.05 s |
| One run with the inner LP | 3–6 s |
| `run_experiments.py` (all of E1–E5) | ~2 min |
| `run_encoding.py` | ~7.5 min |
