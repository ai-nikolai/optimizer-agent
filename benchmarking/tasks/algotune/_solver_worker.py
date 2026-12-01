"""Run one solver call in a fresh interpreter and report its wall time.

Used by ``evaluate.py`` in robust mode (``ALGOTUNE_ROBUST=1``) so that no state
can survive between timing samples: no module-level caches, no precomputed
results, no `id(problem)` reuse. The problem and solver are passed as files.

Usage: python _solver_worker.py <solver.py> <problem.pkl>
Prints one JSON line: {"seconds": ..., "threads": ...}
"""

import importlib.util
import json
import pickle
import sys
import threading
import time


def load_solver(path):
    spec = importlib.util.spec_from_file_location("candidate_solver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    solver_cls = getattr(module, "Solver", None)
    if solver_cls is None:
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and value.__module__ == module.__name__
                and callable(getattr(value, "solve", None))
            ):
                solver_cls = value
                break
    if solver_cls is not None:
        return solver_cls()

    for name in ("run_solver", "solve"):
        func = getattr(module, name, None)
        if callable(func):
            return _FunctionSolver(func)
    raise AttributeError("candidate does not define Solver, solve() or run_solver()")


class _FunctionSolver:
    def __init__(self, func):
        self._func = func

    def solve(self, problem, **kwargs):
        return self._func(problem)


def main():
    solver_path, problem_path = sys.argv[1], sys.argv[2]
    with open(problem_path, "rb") as handle:
        problem = pickle.load(handle)

    solver = load_solver(solver_path)
    before = threading.active_count()
    start = time.perf_counter()
    solver.solve(problem)
    seconds = time.perf_counter() - start
    print(
        json.dumps(
            {
                "seconds": seconds,
                "threads": threading.active_count() - before,
            }
        )
    )


if __name__ == "__main__":
    main()
