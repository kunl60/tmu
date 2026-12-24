"""Synthetic data and scores for graph learning (TMNodeGraph)."""

import numpy as np
from scipy.special import expit

SEMS = ["linear", "gp-add", "mim", "mlp", "gp"]


def nonlinear_function(sem, k, rng, features=1000):
    """A random function of k parents, (samples, k) -> (samples,), as in simulate_nonlinear_sem of the NOTEARS code.

        gp-add: sum over the parents of one Gaussian process each (no interactions)
        mim:    index model, tanh(x @ w1) + cos(x @ w2) + sin(x @ w3)
        mlp:    one hidden layer of 100 sigmoid units
        gp:     one Gaussian process over all parents jointly (interactions)

    The Gaussian processes (RBF kernel, length scale 1) are approximated with random Fourier features: NOTEARS draws
    exact values at the sample points, which is O(n^3), while this is a fixed function that the training and
    validation sets can share.
    """
    if k == 0:
        return lambda X: np.zeros(len(X))
    weights = lambda *shape: rng.uniform(0.5, 2.0, shape) * rng.choice([-1, 1], shape)

    def gp(k):
        omega, phase = rng.standard_normal((k, features)), rng.uniform(0, 2 * np.pi, features)
        a = rng.standard_normal(features) * np.sqrt(2 / features)
        return lambda X: np.cos(X @ omega + phase) @ a

    if sem == "gp-add":
        fs = [gp(1) for _ in range(k)]
        return lambda X: sum(f(X[:, [i]]) for i, f in enumerate(fs))
    if sem == "mim":
        w1, w2, w3 = weights(k), weights(k), weights(k)
        return lambda X: np.tanh(X @ w1) + np.cos(X @ w2) + np.sin(X @ w3)
    if sem == "mlp":
        W1, w2 = weights(k, 100), weights(100)
        return lambda X: expit(X @ W1) @ w2
    if sem == "gp":
        return gp(k)
    raise ValueError(f"unknown sem {sem}")


def simulate_sem(d, n, seed, sem="linear", edges=None, n_val=None):
    """A random DAG and samples of x_j = f_j(parents of x_j) + N(0, 1).

    sem: how x_j depends on its parents, one of SEMS: linear (sum_i w_ij x_i) or one of the four nonlinear models of
        NOTEARS-MLP (Zheng et al. 2020, "Learning Sparse Nonparametric DAGs"), see nonlinear_function.
    edges: number of edges in the true graph, d by default.
    n_val: samples of a second set from the same model, n // 2 by default.
    Returns B_true (d, d) with B_true[i, j] = 1 for the edge i->j, X (n, d) and X_val (n_val, d).
    """
    rng = np.random.default_rng(seed)
    # random graph, in an order with no loops
    pairs = np.array([(i, j) for i in range(d) for j in range(i)])
    pick = pairs[rng.choice(len(pairs), size=edges or d, replace=False)]
    B = np.zeros((d, d), dtype=int)
    B[pick[:, 0], pick[:, 1]] = 1
    perm = rng.permutation(np.eye(d, dtype=int))
    B = perm.T @ B @ perm
    W_true = B * rng.uniform(0.5, 2.0, B.shape) * rng.choice([-1, 1], B.shape)
    if sem == "linear":
        fs = [lambda P, w=W_true[B[:, j] == 1, j]: P @ w for j in range(d)]
    else:
        fs = [nonlinear_function(sem, B[:, j].sum(), rng) for j in range(d)]

    def sample(m):
        X, done = np.zeros((m, d)), np.zeros(d, dtype=bool)
        while not done.all():
            for j in range(d):
                if not done[j] and done[B[:, j] == 1].all():
                    X[:, j] = fs[j](X[:, B[:, j] == 1]) + rng.standard_normal(m)
                    done[j] = True
        return X

    return B, sample(n), sample(n // 2 if n_val is None else n_val)


def skeleton_score(E, B_true):
    """Compare undirected skeletons: (true positives, false positives, false negatives)."""
    est, true = np.triu(E | E.T, 1), np.triu(B_true | B_true.T, 1)
    tp = int((est & true).sum())
    return tp, int(est.sum()) - tp, int(true.sum()) - tp


def moral_graph(B):
    """The moral graph of a DAG, (d, d) symmetric 0/1: its edges without directions, plus a link between every two
    parents of the same child. These are the pairs that need each other for prediction given all other variables."""
    B = B.astype(int)
    M = ((B + B.T + B @ B.T) > 0).astype(int)
    np.fill_diagonal(M, 0)
    return M


def direction_score(E, B_true):
    """Of the true edges found in either direction: (only the true direction, both directions, only the reverse)."""
    true = B_true.astype(bool)
    fwd, back = E.astype(bool)[true], E.T.astype(bool)[true]
    return int((fwd & ~back).sum()), int((fwd & back).sum()), int((~fwd & back).sum())


def shd(E, B_true):
    """Structural Hamming distance: node pairs whose edge is missing, extra or reversed (a reversal counts once)."""
    wrong = E != B_true
    return int(np.triu(wrong | wrong.T, 1).sum())
