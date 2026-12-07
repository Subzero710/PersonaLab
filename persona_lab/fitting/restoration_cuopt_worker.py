"""Isolated cuOpt GPU worker; executed with /opt/cuopt/bin/python."""
import sys
from importlib.metadata import version
import numpy as np


def main(src, dst):
    if version("cuopt-cu12") != "26.8.0":
        raise RuntimeError("Unexpected cuOpt version")
    from cuopt.linear_programming.data_model import DataModel
    from cuopt.linear_programming.solver import Solve
    from cuopt.linear_programming.solver_settings import SolverSettings, SolverMethod
    from cuopt.linear_programming.solver import solver_parameters as sp
    with np.load(src, allow_pickle=False) as z:
        a, j, offsets, rhs = (z[k] for k in ("a", "j", "offsets", "rhs"))
        upper, d = float(z["upper"]), int(z["dimension"])
    if a.dtype != np.float64 or rhs.dtype != np.float64 or j.dtype != np.int32 or offsets.dtype != np.int32:
        raise ValueError("Unexpected cuOpt input precision")
    model = DataModel()
    model.set_csr_constraint_matrix(a, j, offsets)
    model.set_constraint_lower_bounds(rhs)
    model.set_constraint_upper_bounds(np.full_like(rhs, np.inf))
    lower, upper_bounds = np.full(d+1, -np.inf), np.full(d+1, np.inf)
    lower[-1], upper_bounds[-1] = 0., upper
    objective = np.zeros(d+1, dtype=np.float64)
    objective[-1] = 1.
    model.set_variable_lower_bounds(lower)
    model.set_variable_upper_bounds(upper_bounds)
    model.set_objective_coefficients(objective)
    model.set_maximize(False)
    initial = np.zeros(d+1, dtype=np.float64)
    initial[-1] = upper
    model.set_initial_primal_solution(initial)
    settings = SolverSettings()
    for key, value in {
        "CUOPT_METHOD": SolverMethod.PDLP,
        "CUOPT_PDLP_PRECISION": 1,
        "CUOPT_NUM_GPUS": 1,
        "CUOPT_PRESOLVE": 0,
        "CUOPT_CROSSOVER": False,
        "CUOPT_INFEASIBILITY_DETECTION": False,  # known feasible epigraph origin
        "CUOPT_SAVE_BEST_PRIMAL_SOLUTION": True,
        "CUOPT_PER_CONSTRAINT_RESIDUAL": True,
        "CUOPT_TIME_LIMIT": 300.,
        "CUOPT_ABSOLUTE_PRIMAL_TOLERANCE": 1e-12,
        "CUOPT_RELATIVE_PRIMAL_TOLERANCE": 1e-14,
        "CUOPT_ABSOLUTE_DUAL_TOLERANCE": 1e-12,
        "CUOPT_RELATIVE_DUAL_TOLERANCE": 1e-14,
        "CUOPT_ABSOLUTE_GAP_TOLERANCE": 1e-12,
        "CUOPT_RELATIVE_GAP_TOLERANCE": 1e-14,
    }.items():
        settings.set_parameter(getattr(sp, key), value)
    result = Solve(model, settings)
    status = result.get_termination_status().name
    if status in ("Optimal", "PrimalFeasible", "TimeLimit", "IterationLimit") and result.get_solved_by() != SolverMethod.PDLP:
        raise RuntimeError(f"Unexpected cuOpt solver method: {result.get_solved_by()}")
    primal = np.asarray(result.get_primal_solution())
    np.savez(dst, status=np.asarray(status), primal=primal)


if __name__ == "__main__":
    main(*sys.argv[1:])
