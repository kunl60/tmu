"""Does regression loss reveal edge direction? Linear and nonlinear regression on 3-node graphs.

    chain:    A -> B -> C
    collider: A -> B <- C

1. Regress every node on each other node alone, then on both others.
2. Score whole candidate DAGs by regressing each node on its parents:
     sum MSE      least squares loss, assumes equal noise variances
     sum log MSE  Gaussian likelihood with a free noise variance per node (up to constants)

For linear data, this is done on the raw and on the standardized (mean 0, variance 1) data. MSEs are in-sample: with
at most 2 predictors and thousands of samples, overfitting is negligible.

For nonlinear data (every edge is a lopsided U), linear and nonlinear regression are compared on the raw data, using
held-out MSEs because the nonlinear model is flexible. The DAG is then recovered without scoring all candidates:
     a. regress every remaining node on all other remaining nodes
     b. the node with the largest MSE is the last one (no children); this assumes equal noise variances
     c. its parents are the inputs whose removal raises its MSE
     d. remove it and repeat

Run from the repo root:
    python3 examples/regression/ThreeNodeDirectionDemo.py
"""

import argparse

import numpy as np

NODES = "ABC"
A, B, C = range(3)

# DAG -> parents of each node
DAGS = {
    "A -> B -> C": {A: [], B: [A], C: [B]},
    "A <- B <- C": {A: [B], B: [C], C: []},
    "A <- B -> C": {A: [B], B: [], C: [B]},
    "A -> B <- C": {A: [], B: [A, C], C: []},
}
TRUE_DAGS = {"chain": "A -> B -> C", "collider": "A -> B <- C"}


def curve(x):
    """Lopsided U: like x^2 + 0.5 x near 0, slopes -0.5 and 1.5 far away.

    A symmetric U would not work: the child then says nothing about the sign of its parent, so the parent's MSE does
    not drop below the noise variance and the largest-MSE rule ties.
    """
    return x**2 / (1 + np.abs(x)) + 0.5 * x


def simulate(structure, n, weight, noise, rng, f=lambda x: x):
    a, b, c = noise * rng.standard_normal((3, n))
    if structure == "chain":
        b += weight * f(a)
        c += weight * f(b)
    else:
        b += weight * f(a) + weight * f(c)
    return np.column_stack([a, b, c])


def standardize(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


def regress(X, target, predictors):
    """Least squares with intercept. Returns (coefficients without intercept, MSE)."""
    D = np.column_stack([np.ones(len(X)), X[:, predictors]])
    coef, *_ = np.linalg.lstsq(D, X[:, target], rcond=None)
    return coef[1:], np.mean((X[:, target] - D @ coef) ** 2)


def regress_heldout(X, target, predictors, nonlinear, num_features=300, ridge=10):
    """Fit on the first half of the samples, return the MSE on the second half.

    The nonlinear model is ridge regression on random Fourier features, which approximates an RBF kernel.
    """
    half = len(X) // 2
    y = X[:, target]
    Z = X[:, predictors]
    D = np.column_stack([np.ones(len(X)), Z])
    if nonlinear and predictors:
        Z = (Z - Z[:half].mean(axis=0)) / Z[:half].std(axis=0)
        rng = np.random.default_rng(0)
        frequencies = rng.standard_normal((len(predictors), num_features))
        phases = rng.uniform(0, 2 * np.pi, num_features)
        D = np.column_stack([D, np.cos(Z @ frequencies + phases)])
    penalty = ridge * np.eye(D.shape[1])
    penalty[0, 0] = 0  # do not shrink the intercept
    coef = np.linalg.solve(D[:half].T @ D[:half] + penalty, D[:half].T @ y[:half])
    return np.mean((y[half:] - D[half:] @ coef) ** 2)


def print_heldout_regressions(X):
    print(f"  {'regression':<12}{'linear MSE':>12}{'nonlinear MSE':>15}")
    for target in range(3):
        others = [j for j in range(3) if j != target]
        for predictors in [[others[0]], [others[1]], others]:
            name = f"{NODES[target]} ~ {' + '.join(NODES[j] for j in predictors)}"
            linear, nonlinear = (regress_heldout(X, target, predictors, flag) for flag in (False, True))
            print(f"  {name:<12}{linear:>12.3f}{nonlinear:>15.3f}")


def print_recovery(X, nonlinear, min_increase=0.02):
    """Repeatedly remove the last node. A parent must raise the MSE by at least the fraction min_increase if dropped."""
    remaining, edges = list(range(3)), []
    while len(remaining) > 1:
        mses = {j: regress_heldout(X, j, [k for k in remaining if k != j], nonlinear) for j in remaining}
        last = max(mses, key=mses.get)
        remaining.remove(last)
        parents = []
        for j in remaining:
            without_j = regress_heldout(X, last, [k for k in remaining if k != j], nonlinear)
            if without_j > (1 + min_increase) * mses[last]:
                parents.append(j)
        edges += [f"{NODES[j]} -> {NODES[last]}" for j in parents]
        listed = ", ".join(f"{NODES[j]}: {mse:.3f}" for j, mse in mses.items())
        print(f"    MSEs {listed}  =>  last node {NODES[last]}, "
              f"parents: {', '.join(NODES[j] for j in parents) or 'none'}")
    print(f"    recovered edges: {', '.join(sorted(edges)) or 'none'}")


def print_regressions(X):
    print(f"  {'regression':<12}{'MSE':>8}{'R^2':>8}   coefficients")
    for target in range(3):
        others = [j for j in range(3) if j != target]
        for predictors in [[others[0]], [others[1]], others]:
            coef, mse = regress(X, target, predictors)
            name = f"{NODES[target]} ~ {' + '.join(NODES[j] for j in predictors)}"
            coefs = ", ".join(f"{NODES[j]}: {w:+.3f}" for j, w in zip(predictors, coef))
            print(f"  {name:<12}{mse:>8.3f}{1 - mse / X[:, target].var():>8.3f}   {coefs}")


def print_dag_scores(X, true_dag):
    print(f"  {'candidate DAG':<16}{'sum MSE':>9}{'sum log MSE':>13}")
    for name, parents in DAGS.items():
        mse = np.array([regress(X, j, parents[j])[1] for j in range(3)])
        print(f"  {name:<16}{mse.sum():>9.3f}{np.log(mse).sum():>13.3f}{'   <- true' if name == true_dag else ''}")


def main(args):
    rng = np.random.default_rng(args.seed)
    for structure, true_dag in TRUE_DAGS.items():
        X = simulate(structure, args.n, args.weight, args.noise, rng)
        for scale, data in [("raw", X), ("standardized", standardize(X))]:
            variances = ", ".join(f"{NODES[j]}: {v:.2f}" for j, v in enumerate(data.var(axis=0)))
            print(f"\n=== {structure} ({true_dag}), {scale} data, variances {variances} ===")
            print_regressions(data)
            print()
            print_dag_scores(data, true_dag)

    for structure, true_dag in TRUE_DAGS.items():
        X = simulate(structure, args.n, args.weight, args.noise, rng, f=curve)
        variances = ", ".join(f"{NODES[j]}: {v:.2f}" for j, v in enumerate(X.var(axis=0)))
        print(f"\n=== nonlinear {structure} ({true_dag}), raw data, variances {variances} ===")
        print_heldout_regressions(X)
        for name, nonlinear in [("linear", False), ("nonlinear", True)]:
            print(f"\n  recovery with {name} regression:")
            print_recovery(X, nonlinear)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", default=10000, type=int, help="number of samples")
    parser.add_argument("--weight", default=1.0, type=float, help="weight of every true edge")
    parser.add_argument("--noise", default=1.0, type=float, help="noise standard deviation of every node")
    parser.add_argument("--seed", default=42, type=int)
    main(parser.parse_args())
