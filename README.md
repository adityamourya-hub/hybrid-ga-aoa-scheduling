# hybrid-ga-aoa-scheduling

Day-ahead scheduling of household appliances and a battery, used to compare three metaheuristics with the exact optimum. The methods are a genetic algorithm (GA), the Archimedes optimization algorithm (AOA), a hybrid that runs GA and then AOA, a greedy rule, and a mixed-integer linear programme solved with HiGHS.

The main result is negative for the hybrid. Over the nine cases studied, GA alone had a mean optimality gap no larger than the hybrid's, and the MILP finds the proven optimum in about a second.

This is a simulation of one modelled household with hourly slots. It is not connected to appliances, meters or a live tariff.

## Problem

Seven non-interruptible appliances with fixed run lengths and allowed windows, a 16.6 kWh/day fixed load, 24 one-hour slots and an optional 5 kWh, 2.5 kW battery. The objective is

    F = w1 * cost / cost0 + w2 * peak / peak0 + w3 * waiting

normalized by the unscheduled household, with default weights 0.5, 0.3 and 0.2. The unscheduled schedule therefore scores 0.80.

- Each appliance completes its run inside its window, and daily appliance energy is constant.
- The battery stays between 10% and 90% charge, does not export, and must end the day at or above its starting energy. Metaheuristics enforce the last rule by penalty, the MILP by constraint.
- Battery wear is charged per kWh of throughput from an assumed cost of Rs 15,000/kWh and 6,000 cycles.

Scenarios are S1 (no battery), S2 (battery, wear reported but not optimized) and S3 (wear in the objective). Tariffs are flat, one derived from India's 2023 time-of-day rules, and one using DERC time slots.

## Results

Mean optimality gap over 30 seeded runs of 4,000 evaluations, in percent:

| Scenario | Tariff | GA | AOA | Hybrid | Greedy |
|---|---|---|---|---|---|
| S1 | Flat | 0.13 | 0.20 | 0.13 | 3.31 |
| | Rules-based | 0.04 | 0.22 | 0.09 | 1.53 |
| | DERC slots | 0.31 | 0.74 | 0.36 | 2.65 |
| S2 | Flat | 9.31 | 15.01 | 10.02 | 14.78 |
| | Rules-based | 10.98 | 17.46 | 12.27 | 22.15 |
| | DERC slots | 9.44 | 15.86 | 9.89 | 10.81 |
| S3 | Flat | 7.52 | 14.90 | 7.90 | 12.10 |
| | Rules-based | 9.50 | 17.68 | 10.61 | 17.25 |
| | DERC slots | 7.12 | 15.61 | 7.95 | 7.47 |

Without a battery, all methods are close to optimal. The gap appears when 24 continuous battery variables are added to the search. Replacing them with an inner linear programme or a rule affects the result more than the choice of metaheuristic does.

For the rules-based tariff, the optimal schedule lowers daily cost from Rs 200.41 to Rs 187.60 and peak demand from 3.95 kW to 2.45 kW without a battery. With a battery and wear included, the figures are Rs 192.49 and 1.47 kW, so in this model the battery reduces the peak but does not pay for its wear.

![Battery representation](figures/fig5_8_battery_encoding.png)

All tables, including significance tests and weight and battery-size sweeps, are in [results/tables.md](results/tables.md).

## Usage

Python 3.10 or newer.

    pip install -r requirements.txt pytest
    python -m pytest -q tests                      # 21 tests
    python run_experiments.py                      # E1 to E5, 2 to 4 minutes on two cores
    python run_encoding.py                         # battery representations, about 8 minutes
    python make_tables.py && python make_figures.py

`--runs 5` gives a quick check, and `--only E2 E3` selects experiments. Metaheuristic runs use seeds 1000 to 1029, and the MILP is deterministic.

To schedule a different household:

    from dsm import Appliance, FIXED_LOAD, Problem, solve_milp

    home = [Appliance("Washing machine", 0.5, 2, 7, 23, 20),   # kW, hours, window, preferred start
            Appliance("EV charger", 3.3, 4, 0, 24, 19)]
    p = Problem("S1", "rules_tod", appliances=home, fixed_load=FIXED_LOAD)
    print(solve_milp(p)["starts"])

## Implementation notes

- All metaheuristics draw objective values through one counter (`BudgetedObjective`), so each receives exactly the same number of evaluations. The hybrid's two stages share it. Cached inner-LP results still count.
- `Problem.evaluate` scores a whole population at once. Start hours are rounded and clipped when evaluated, and battery genes are repaired forward in time against power, charge and load limits.
- `dsm/exact.py` holds the MILP and the greedy scheduler, and `dsm/runner.py` the parallel runs and statistics.

## Limitations

- One synthetic load profile, read from a figure in the project report, and one appliance set. The gaps do not generalize to other households.
- Perfect day-ahead knowledge of load and price. No solar generation, export, uncertainty or intra-hour peaks.
- Wear is linear in throughput. Depth of discharge, temperature and calendar ageing are ignored.
- Metaheuristic parameters were fixed, not tuned per case.

## Background

B.Tech Project-II, Department of Electrical Engineering, Netaji Subhas University of Technology, New Delhi, December 2026. Author: Aditya Mourya. Supervisor: Dr. Ankit Kumar Singh.

- M. I. El-Afifi et al., Results in Engineering 22, 102265, 2024: the hybrid GA and AOA method.
- F. A. Hashim et al., Applied Intelligence 51, 1531-1551, 2021: AOA.
- V. V. Babu et al., Energy Reports 9, 2023: battery degradation in microgrid scheduling.
- Q. Huangfu and J. A. J. Hall, Mathematical Programming Computation 10, 2018: HiGHS.
- Ministry of Power, Electricity (Rights of Consumers) Amendment Rules, 2023. DERC Tariff Schedule FY 2019-20.

No license file is included.
