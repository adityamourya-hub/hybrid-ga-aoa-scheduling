"""Day-ahead demand side management of a smart home with battery storage.

Package layout (Appendix A of the report):
    dsm.model       household data, tariffs, battery and degradation model,
                    vectorised evaluator, battery rule, inner LP dispatch
    dsm.algorithms  GA, AOA and hybrid GA->AOA with an evaluation counter
    dsm.exact       MILP benchmark and greedy rule-based scheduler
"""
from .model import (APPLIANCES, BASE_WEIGHTS, FIXED_LOAD, SCENARIOS, TARIFF_LABELS, TARIFFS,
                    Appliance, Battery, Problem, household_load, search_space_size)
from .algorithms import ALGORITHMS, aoa, ga, hybrid, run_algorithm
from .exact import greedy, solve_milp

__all__ = [
    "APPLIANCES", "BASE_WEIGHTS", "FIXED_LOAD", "SCENARIOS", "TARIFF_LABELS", "TARIFFS",
    "Appliance", "Battery", "Problem", "household_load", "search_space_size",
    "ALGORITHMS", "aoa", "ga", "hybrid", "run_algorithm", "greedy", "solve_milp",
]
