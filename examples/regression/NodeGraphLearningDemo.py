"""Graph learning with one regression TM per node (tmu.models.graph.TMNodeGraph) on synthetic data.

Data: x_j = f_j(parents of x_j) + N(0, 1) on a random DAG. --sem picks f_j: linear, or one of the four nonlinear
models of NOTEARS-MLP (gp-add, mim, mlp, gp), see tmu.models.graph.utils.simulate_sem. --standardize scales every
variable to variance 1, which breaks the equal noise variance that the edge directions rest on.

Run from the repo root:
    PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --feedback cycle
"""

import argparse
import logging

import numpy as np

from tmu.models.graph import TMNodeGraph, cycle_edges
from tmu.models.graph.utils import SEMS, direction_score, shd, simulate_sem, skeleton_score
from tmu.tools import BenchmarkTimer

_LOGGER = logging.getLogger(__name__)


def metrics(args):
    return dict(val_error=[], edges=[], shd=[], train_time=[])


def score(E, B_true):
    tp, fp, fn = skeleton_score(E, B_true)
    right, _, wrong = direction_score(E, B_true)
    return (f"{int(E.sum())} edges (skeleton TP {tp} FP {fp} FN {fn}; direction right {right} wrong {wrong}; "
            f"SHD {shd(E, B_true)})")


def main(args):
    experiment_results = metrics(args)
    B_true, X, X_val = simulate_sem(args.d, args.n, args.seed, sem=args.sem)
    if args.standardize:
        _LOGGER.warning("--standardize breaks the equal noise variance assumption, edge directions are unreliable")
        mu, sd = X.mean(axis=0), X.std(axis=0)
        X, X_val = (X - mu) / sd, (X_val - mu) / sd
    _LOGGER.info(f"true graph: {args.sem} data, {args.d} nodes, {int(B_true.sum())} edges, n = {args.n}")

    tm = TMNodeGraph(
        number_of_clauses=args.num_clauses,
        T=args.T,
        s=args.s,
        max_included_literals=args.max_included_literals,
        platform=args.platform,
        weighted_clauses=args.weighted_clauses,
        feedback=args.feedback,
        min_gain=args.min_gain,
        p_max=args.p_max,
        warmup=args.warmup,
        seed=args.seed,
    )

    _LOGGER.info(f"Running {TMNodeGraph} with feedback {args.feedback} for {args.epochs} epochs")
    for epoch in range(args.epochs):
        benchmark = BenchmarkTimer(logger=None, text="Training Time")
        with benchmark:
            tm.fit(X, X_val=X_val)
        experiment_results["train_time"].append(benchmark.elapsed())

        if args.feedback in ("objective", "cycle") or epoch == args.epochs - 1:  # posthoc: W once, at the end
            E = tm.edges_
            experiment_results["val_error"].append(tm.validation_error_.mean())
            experiment_results["edges"].append(int(E.sum()))
            _LOGGER.info(f"Epoch: {epoch + 1}, val error {tm.validation_error_.mean():.3f}, {score(E, B_true)}, "
                         f"on a cycle {int(cycle_edges(E).sum())}, Training Time: {benchmark.elapsed():.2f}s")
        else:
            _LOGGER.info(f"Epoch: {epoch + 1}, Training Time: {benchmark.elapsed():.2f}s")

    graph = tm.graph_
    experiment_results["shd"].append(shd(graph, B_true))
    _LOGGER.info(f"final graph: {score(graph, B_true)}")
    _LOGGER.info(f"prediction MSE on the validation data: {np.mean((tm.predict(X_val) - X_val) ** 2):.3f}")
    print(f"true graph:\n{B_true}\nlearned graph:\n{graph}")
    return experiment_results


def default_args(**kwargs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", default=50, type=int, help="number of nodes")
    parser.add_argument("--n", default=5000, type=int, help="training samples (validation: n // 2)")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--sem", default="gp-add", choices=SEMS,
                        help="how x_j depends on its parents: linear, or nonlinear as in NOTEARS-MLP (gp-add, mim, mlp, gp)")
    parser.add_argument("--standardize", action="store_true", help="scale every variable to variance 1")
    parser.add_argument("--num_clauses", default=100, type=int)
    parser.add_argument("--T", default=500, type=int)
    parser.add_argument("--s", default=1.0, type=float)
    parser.add_argument("--max_included_literals", default=32, type=int)
    parser.add_argument("--platform", default="CPU", type=str)
    parser.add_argument("--weighted_clauses", default=True, type=bool)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--feedback", default="posthoc", choices=["objective", "cycle", "posthoc", "none"],
                        help="pruning: objective (edge kept if it pays for itself), cycle (objective, plus the h(W) "
                             "gradient on edges that lie on a cycle) or none, with the penalty set once per epoch from W; "
                             "posthoc trains with no pressure and prunes once after training")
    parser.add_argument("--min_gain", default=0.01, type=float,
                        help="least absolute error rise (raw units) an edge must buy to be kept (CORELS lambda)")
    parser.add_argument("--p_max", default=0.9, type=float, help="cap on the penalty of one edge (1 = full prune)")
    parser.add_argument("--warmup", default=2, type=int, help="first epoch whose graph sets the penalty")
    args = parser.parse_args()
    for key, value in kwargs.items():
        if key in args.__dict__:
            setattr(args, key, value)
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    results = main(default_args())
    _LOGGER.info(results)
