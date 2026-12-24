"""Graph learning with one regression TM per node (tmu.models.graph.TMNodeGraph) on synthetic data.

Data: x_j = f_j(parents of x_j) + N(0, 1) on a random DAG. --sem picks f_j: linear, or one of the four nonlinear
models of NOTEARS-MLP (gp-add, mim, mlp, gp), see tmu.models.graph.utils.simulate_sem. --standardize scales every
variable to variance 1: with --strength ratio the learned graph should not change, since W does not depend on the
variances; with --strength raw it breaks the equal noise variance that the edge directions rest on.

Run from the repo root:
    PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --feedback cycle
"""

import argparse
import logging

import numpy as np
from causallearn.graph.Dag import Dag
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.DAG2CPDAG import dag2cpdag

from tmu.models.graph import TMNodeGraph, cycle_edges
from tmu.models.graph.utils import SEMS, direction_score, moral_graph, shd, simulate_sem, skeleton_score
from tmu.tools import BenchmarkTimer

_LOGGER = logging.getLogger(__name__)


def metrics(args):
    return dict(val_error=[], edges=[], shd=[], train_time=[])


def score(E, B_true):
    tp, fp, fn = skeleton_score(E, B_true)
    right, both, wrong = direction_score(E, B_true)
    # directions ignored: a pair counts as found if either direction was
    m_tp, m_fp, m_fn = skeleton_score(E, moral_graph(B_true))
    m_f1 = 2 * m_tp / max(2 * m_tp + m_fp + m_fn, 1)
    return (f"{int(E.sum())} edges (skeleton TP {tp} FP {fp} FN {fn}; direction right {right} both {both} "
            f"wrong {wrong}; SHD {shd(E, B_true)}; moral TP {m_tp} FP {m_fp} FN {m_fn} F1 {m_f1:.2f})")


def links(graph):
    """causal-learn graph -> (d, d) 0/1: i -> j has only [i, j] = 1, a link without a clear direction has both."""
    g = graph.graph  # i -> j is g[i, j] = -1, g[j, i] = 1
    return ((g != 0) & ~((g == 1) & (g.T == -1))).astype(int)


def cpdag(B):
    """What PC finds from the DAG B with unlimited data and a perfect test: every link, but only some directions."""
    nodes = [GraphNode(f"X{i}") for i in range(len(B))]
    dag = Dag(nodes)
    for i, j in np.argwhere(B):
        dag.add_directed_edge(nodes[i], nodes[j])
    return links(dag2cpdag(dag))


def report_pc(X, B_true, graph, sem):
    """The PC algorithm (causal-learn) on the same data, to tell what the data can give apart from what the TMs miss."""
    best = direction_score(cpdag(B_true), B_true)[0]
    _LOGGER.info(f"directions that conditional independence can determine, with unlimited data: {best} of "
                 f"{int(B_true.sum())} edges")
    G = links(pc(X, alpha=0.01, indep_test="fisherz", stable=True, show_progress=False).G)
    tp, fp, fn = skeleton_score(G, B_true)
    right, both, wrong = direction_score(G, B_true)
    _LOGGER.info(f"PC graph: skeleton TP {tp} FP {fp} FN {fn}; direction right {right} open {both} wrong {wrong}; "
                 f"SHD {shd(G, B_true)}")
    if sem != "linear":
        _LOGGER.info("PC uses a linear test here, so on nonlinear data it can miss links that the data does show")
    true = np.triu(B_true | B_true.T, 1) == 1
    by_pc, by_tm = (G | G.T)[true] == 1, (graph | graph.T)[true] == 1
    _LOGGER.info(f"true links: both find {int((by_pc & by_tm).sum())}, only PC {int((by_pc & ~by_tm).sum())}, "
                 f"only TM {int((~by_pc & by_tm).sum())}, neither {int((~by_pc & ~by_tm).sum())}")


def main(args):
    experiment_results = metrics(args)
    edges = round(args.edges_per_node * args.d)
    max_edges = args.d * (args.d - 1) // 2
    if not 1 <= edges <= max_edges:
        raise ValueError(f"--edges_per_node {args.edges_per_node} gives {edges} edges, but a DAG with {args.d} nodes "
                         f"needs 1 to {max_edges} (at most {(args.d - 1) / 2} per node)")
    B_true, X, X_val = simulate_sem(args.d, args.n, args.seed, sem=args.sem, edges=edges)
    if args.standardize:
        if args.strength == "raw":
            _LOGGER.warning("--standardize breaks the equal noise variance assumption of --strength raw, edge "
                            "directions are unreliable")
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
        strength=args.strength,
        min_gain=args.min_gain,
        seed=args.seed,
        gradient_lr=args.gradient_lr,
        cycle_lr=args.cycle_lr,
        shuffle_q=args.shuffle_q,
        bipolar=args.bipolar,
        warmup=args.warmup,
    )

    _LOGGER.info(f"Running {TMNodeGraph} with feedback {args.feedback} for {args.epochs} epochs")
    for epoch in range(args.epochs):
        benchmark = BenchmarkTimer(logger=None, text="Training Time")
        with benchmark:
            tm.fit(X, X_val=X_val)
        experiment_results["train_time"].append(benchmark.elapsed())

        E = tm.edges_
        experiment_results["val_error"].append(tm.validation_error_.mean())
        experiment_results["edges"].append(int(E.sum()))
        _LOGGER.info(f"Epoch: {epoch + 1}, val error {tm.validation_error_.mean():.3f}, {score(E, B_true)}, "
                     f"on a cycle {int(cycle_edges(E).sum())}, Training Time: {benchmark.elapsed():.2f}s")

    if args.refine:
        _LOGGER.info(f"graph before refine: {score(tm.graph_, B_true)}")
        tm.refine()
        _LOGGER.info(f"refine: objective {tm.refine_scores_[0]:.3f} -> {tm.refine_scores_[-1]:.3f}, "
                     f"{len(tm.refine_scores_) - 1} moves")
    graph = tm.graph_
    experiment_results["shd"].append(shd(graph, B_true))
    _LOGGER.info(f"final graph: {score(graph, B_true)}")
    report_pc(X, B_true, graph, args.sem)
    _LOGGER.info(f"prediction MSE on the validation data: {np.mean((tm.predict(X_val) - X_val) ** 2):.3f}")
    print(f"true graph:\n{B_true}\nlearned graph:\n{graph}")
    return experiment_results


def default_args(**kwargs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", default=50, type=int, help="number of nodes")
    parser.add_argument("--edges_per_node", default=1.0, type=float,
                        help="density of the true graph: it gets edges_per_node * d edges, so this is the average "
                             "number of parents per node (at most (d - 1) / 2)")
    parser.add_argument("--n", default=1000, type=int, help="training samples (validation: n // 2)")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--sem", default="linear", choices=SEMS,
                        help="how x_j depends on its parents: linear, or nonlinear as in NOTEARS-MLP (gp-add, mim, mlp, gp)")
    parser.add_argument("--standardize", action="store_true", help="scale every variable to variance 1")
    parser.add_argument("--num_clauses", default=100, type=int)
    parser.add_argument("--T", default=1000, type=int)
    parser.add_argument("--s", default=1.0, type=float)
    parser.add_argument("--max_included_literals", default=32, type=int)
    parser.add_argument("--platform", default="CPU", type=str)
    parser.add_argument("--weighted_clauses", default=True, type=bool)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--feedback", default="cycle", choices=["shuffle", "cycle", "online", "cycle_shuffle"],
                        help="pruning: online learns the penalty during training, on every sample, over random keep "
                             "masks; cycle is online plus a penalty that builds up on the weaker edges of a cycle; shuffle "
                             "learns the penalty by shuffling variables instead of masking them, and keeps cycles; "
                             "cycle_shuffle is shuffle plus the cycle penalty of cycle")
    parser.add_argument("--bipolar", default=True, action=argparse.BooleanOptionalAction,
                        help="two clause polarities in every node's TM: half the clauses vote +, half -; "
                             "--no-bipolar for positive clauses only")
    parser.add_argument("--cycle_lr", default=0.2, type=float,
                        help="largest step on the cycle penalty per epoch, --feedback cycle and cycle_shuffle")
    parser.add_argument("--shuffle_q", default=0.03, type=float,
                        help="largest share of the other variables shuffled at the same time, --feedback shuffle "
                             "and cycle_shuffle")
    parser.add_argument("--gradient_lr", default=1.0, type=float,
                        help="step on the penalty per epoch")
    parser.add_argument("--warmup", default=10, type=int,
                        help="edges present after this many epochs are also candidates for --refine")
    parser.add_argument("--refine", action="store_true",
                        help="after training, search over variable orders with refitted TMs (slow for many nodes)")
    parser.add_argument("--min_gain", default=0.05, type=float)
    parser.add_argument("--strength", default="raw", choices=["ratio", "raw"])
    args = parser.parse_args()
    for key, value in kwargs.items():
        if key in args.__dict__:
            setattr(args, key, value)
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    results = main(default_args())
    _LOGGER.info(results)
