"""Graph learning with one regression Tsetlin Machine per node.

TMNodeGraph learns a directed graph over d continuous variables. Each variable x_j gets its own TMRegressor (TM_j)
that predicts x_j from the threshold bits of the other variables, and the edge i->j is how much TM_j needs x_i.

Each epoch (one call of fit with epochs=1):
  1. TRAIN  every TM_j trains one epoch
  2. GRAPH  W[i, j] = how much TM_j needs x_i: absolute validation error rise (raw units of x_j) when all of x_i's
            literals are excluded from TM_j's clauses and the clause weights are adapted by one LMS pass over the
            training set (see drop_strength). Edge i->j is kept when W[i, j] >= min_gain
  3. PRUNE  feedback="objective": CORELS-style, an edge gets forget pressure on x_i's literals in TM_j only if it does
            not pay for itself, i.e. its error rise is below min_gain (see objective_penalty)
            feedback="cycle": the same, plus forget pressure on edges that lie on a cycle, from the gradient of the
            NOTEARS acyclicity function h(W) (see cycle_penalty). graph_ removes any cycle that is left (break_cycles),
            so it is a DAG.

With feedback="posthoc" the pruning happens after training instead: every TM trains with no pressure, W is measured
once when graph_ is read, and the graph is W >= min_gain with break_cycles. It is faster (one drop_strength instead
of one per epoch) but the TMs never reorganize around the pruned edges. feedback="none" also trains with no pressure,
and its graph_ is W >= min_gain, which may have cycles.

The forget pressure works inside the clause feedback (ClauseBank.set_cycle_p): with probability P[i, j], Type Ia
feedback on x_i's literals in TM_j becomes Type Ib and Type II on them is skipped. It needs the CPU clause bank.

Edge directions rest on the equal noise variance assumption: every x_j has noise of the same variance. W is in raw
units of x_j, so do not standardize the data if the directions matter (Peters & Buehlmann 2014).

Predictions count empty clauses as firing, as they do during training, where the TM learns to use them as a bias
term; TMRegressor.predict leaves them out, which shifts every prediction.

    tm = TMNodeGraph(number_of_clauses=100, T=500, s=1.0, platform="CPU", feedback="cycle")
    for epoch in range(20):
        tm.fit(X)                # X: (samples, variables), continuous
    tm.graph_                    # (variables, variables) 0/1, graph_[i, j] = 1 for the edge i->j
    X_hat = tm.predict(X_test)   # (samples, variables), each column predicted from the other variables
"""

import numpy as np
from scipy.linalg import expm

from tmu.models.regression.vanilla_regressor import TMRegressor
from tmu.tmulib import ffi, lib

FEEDBACK = ("posthoc", "objective", "cycle", "none")


class TMNodeGraph:
    def __init__(
            self,
            number_of_clauses,
            T,
            s,
            platform="CPU",
            weighted_clauses=True,
            max_included_literals=None,
            feedback="posthoc",
            min_gain=0.01,
            p_max=0.9,
            warmup=2,
            bins=10,
            validation_fraction=1 / 3,
            seed=None,
            **tm_kwargs
    ):
        """
        number_of_clauses, T, s, platform, weighted_clauses, max_included_literals: settings of every node's
            TMRegressor; other TMRegressor arguments can be passed as keywords (tm_kwargs).
        feedback: "posthoc", "objective", "cycle" or "none", see the module docstring.
        min_gain: least absolute validation error rise (raw units) an edge must buy to be kept (CORELS lambda).
        p_max: cap on the forget pressure of one edge (1 = full prune).
        warmup: first epoch whose graph sets the forget pressure.
        bins: quantile bins per variable; each variable becomes bins - 1 threshold bits.
        validation_fraction: share of X held out to measure W when fit gets no X_val.
        seed: TM_j gets seed + 1 + j, and the validation split uses seed; None for random.
        """
        assert feedback in FEEDBACK, f"feedback must be one of {FEEDBACK}"
        if feedback in ("objective", "cycle"):
            assert platform == "CPU", f"feedback=\"{feedback}\" needs platform=\"CPU\" (set_cycle_p)"
        self.number_of_clauses, self.T, self.s = number_of_clauses, T, s
        self.platform, self.weighted_clauses = platform, weighted_clauses
        self.max_included_literals = max_included_literals
        self.feedback, self.min_gain, self.p_max, self.warmup = feedback, min_gain, p_max, warmup
        self.bins, self.validation_fraction, self.seed = bins, validation_fraction, seed
        self.tm_kwargs = tm_kwargs

        self.tms = None  # TM_j, made on the first fit
        self.epoch = 0
        self._data = None  # ((X, X_val), inputs and targets of the last fit): repeated fits on the same X build them once
        self._W = self._errors = None  # from the last measure, None when training has changed the TMs since

    # ------------------------------------------------------------------ fit / predict

    def fit(self, X, X_val=None, epochs=1):
        """Train every node's TM for epochs epochs on X (samples, variables) and update the graph.

        W is measured on X_val; without it, a fixed validation_fraction of X is held out (the same rows every call).
        Call it once per epoch, like the other TMs, or once with epochs > 1.
        """
        X_tr, Y_tr, X_va, Y_va = self._prepare(X, X_val)
        for _ in range(epochs):
            self.epoch += 1
            for j, tm in enumerate(self.tms):
                tm.fit(X_tr[j], Y_tr[:, j])
            self._W = self._errors = None
            if self.feedback in ("objective", "cycle"):
                self._measure()
                if self.epoch >= self.warmup:
                    self.apply_penalty(self.penalty(self._W))
        return self

    def predict(self, X):
        """Each variable predicted from the other variables: (samples, variables), raw units."""
        assert self.tms is not None, "call fit first"
        bits = self._encode(np.asarray(X, dtype=np.float64))
        return np.stack([self._predict_node(j, self._node_input(bits, j)) for j in range(self.d)], axis=1) + self.mean_

    @property
    def strength_(self):
        """W[i, j]: validation error rise of x_j (raw units) when TM_j loses x_i. 0 for variables TM_j does not use."""
        self._measure()
        return self._W

    @property
    def validation_error_(self):
        """MSE of every node's prediction on the validation data of the last fit."""
        self._measure()
        return self._errors

    @property
    def edges_(self):
        """W >= min_gain: the edges that pay for themselves, before any cycle is broken."""
        return (self.strength_ >= self.min_gain).astype(int)

    @property
    def graph_(self):
        """The learned graph, graph_[i, j] = 1 for the edge i->j: a DAG for feedback "cycle" and "posthoc"
        (edges_ with break_cycles), edges_ itself for "objective" and "none"."""
        if self.feedback in ("cycle", "posthoc"):
            return break_cycles(self.strength_, self.edges_)
        return self.edges_

    # ------------------------------------------------------------------ data

    def _prepare(self, X, X_val):
        """Inputs and targets of every node: X_tr[j] (samples, bits of the other variables), Y_tr (samples, d)."""
        # the key holds the arrays themselves, not their ids, so a freed array's id cannot be reused by a new one
        key = (X, X_val)
        if self._data is not None and self._data[0][0] is X and self._data[0][1] is X_val:
            return self._data[1]
        X = np.asarray(X, dtype=np.float64)
        if X_val is None:
            X, X_val = self._split(X)
        X_val = np.asarray(X_val, dtype=np.float64)
        if self.tms is None:
            self._init(X)
        bits_tr, bits_va = self._encode(X), self._encode(X_val)
        prepared = ([self._node_input(bits_tr, j) for j in range(self.d)], X - self.mean_,
                    [self._node_input(bits_va, j) for j in range(self.d)], X_val - self.mean_)
        self._data = (key, prepared)
        return prepared

    def _split(self, X):
        rows = np.random.default_rng(self.seed).permutation(len(X))
        n_val = int(round(len(X) * self.validation_fraction))
        return X[rows[n_val:]], X[rows[:n_val]]

    def _init(self, X):
        """Threshold cuts and centring from the first training data, and one TM per node."""
        self.d = X.shape[1]
        q = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.cuts_ = [np.unique(np.quantile(X[:, j], q)) for j in range(self.d)]
        self.mean_ = X.mean(axis=0)
        self.cols = []  # cols[j][i]: columns of x_i in TM_j's input
        for j in range(self.d):
            cols, pos = {}, 0
            for i in range(self.d):
                if i != j:
                    cols[i], pos = slice(pos, pos + len(self.cuts_[i])), pos + len(self.cuts_[i])
            self.cols.append(cols)
        self.tms = [TMRegressor(self.number_of_clauses, self.T, self.s, platform=self.platform,
                                weighted_clauses=self.weighted_clauses,
                                max_included_literals=self.max_included_literals,
                                seed=None if self.seed is None else self.seed + 1 + j, **self.tm_kwargs)
                    for j in range(self.d)]

    def _encode(self, X):
        """Each variable -> its threshold bits, a list of (samples, bins - 1) arrays."""
        return [(X[:, [j]] > c).astype(np.uint32) for j, c in enumerate(self.cuts_)]

    def _node_input(self, bits, j):
        return np.hstack([bits[i] for i in range(self.d) if i != j])

    # ------------------------------------------------------------------ clause outputs

    def violations(self, j, X):
        """viol[i]: (samples, clauses) number of x_i's literals included in TM_j's clauses that are false.

        Only the variables that TM_j still uses, i.e. that have a literal in some clause, are in viol; for the others
        the count is 0. Also returns the total over all i: a clause fires on a sample when its total is 0, so an
        empty clause always fires (as in training). Leaving x_i out of the total gives the clause outputs with x_i's
        literals excluded.
        """
        included = self.tms[j].clause_bank.get_literals().astype(np.float32)  # literals: features, then negations
        pos, neg = np.hsplit(included, 2)
        viol, total = {}, np.zeros((len(X), len(included)), dtype=np.float32)
        for i, c in self.cols[j].items():
            if pos[:, c].any() or neg[:, c].any():
                # (1 - X) @ pos + X @ neg
                viol[i] = pos[:, c].sum(axis=1) + X[:, c].astype(np.float32) @ (neg[:, c] - pos[:, c]).T
                total += viol[i]
        return viol, total

    def _output(self, j, clause_outputs):
        """TM_j's prediction (centred units) from clause outputs, as in training: weighted sum clipped to [0, T]."""
        tm = self.tms[j]
        votes = np.clip((clause_outputs @ tm.weight_bank.get_weights()).astype(np.int32), 0, tm.T)
        return votes * (tm.max_y - tm.min_y) / tm.T + tm.min_y

    def _predict_node(self, j, X):
        return self._output(j, self.violations(j, X)[1] == 0)

    # ------------------------------------------------------------------ graph

    def _measure(self):
        """W and the validation errors of every node, unless the TMs have not changed since the last measure."""
        if self._W is not None:
            return
        assert self._data is not None, "call fit first"
        X_tr, Y_tr, X_va, Y_va = self._data[1]
        W, errors = np.zeros((self.d, self.d)), np.zeros(self.d)
        for j in range(self.d):
            errors[j] = np.mean((self._predict_node(j, X_va[j]) - Y_va[:, j]) ** 2)
            W[:, j] = self.drop_strength(j, X_tr[j], Y_tr[:, j], X_va[j], Y_va[:, j])
        self._W, self._errors = W, errors

    def drop_strength(self, j, X_tr, y_tr, X_va, y_va, lr=0.1):
        """Column j of W: absolute validation error rise (raw units of x_j) when x_i's literals are excluded.

        The clause outputs with x_i left out are exact (see violations). The clause weights are then adapted to them
        by one LMS pass (see lms_weights), so the cost counts only what the remaining clauses cannot make up for, not
        the damage of widening the clauses with their old weights. The TM with nothing left out gets the same pass,
        so that the two errors are comparable.

        Variables that TM_j does not use are not tested: removing them changes nothing, so their strength is 0.
        """
        (viol_tr, V_tr), (viol_va, V_va) = self.violations(j, X_tr), self.violations(j, X_va)
        used = list(viol_tr)
        # (models, samples, clauses); model 0 leaves nothing out, model k leaves out used[k - 1]
        C_tr = np.stack([V_tr == 0] + [V_tr - viol_tr[i] == 0 for i in used])
        C_va = np.stack([V_va == 0] + [V_va - viol_va[i] == 0 for i in used])
        tm = self.tms[j]
        scale = (tm.max_y - tm.min_y) / tm.T  # raw units of x_j per vote
        w = self.lms_weights(C_tr, (y_tr - tm.min_y) / scale, tm.weight_bank.get_weights(), lr)
        votes = np.stack([C @ w_m for C, w_m in zip(C_va, w)])
        errors = np.mean((votes * scale + tm.min_y - y_va) ** 2, axis=1)
        col = np.zeros(self.d)
        col[used] = np.maximum(0.0, errors[1:] - errors[0])
        return col

    @staticmethod
    def lms_weights(C, target, weights, lr):
        """Adapt clause weights to the clause outputs C (models, samples, clauses) by one pass of normalized LMS.

        Every model starts from the TM's current weights. For each sample, the weights of the clauses that fire move
        by lr * error / (number of firing clauses + 1), with the error in votes; the literals are not changed.
        Returns the weights averaged over the second half of the pass, which removes most of the step noise.
        The pass runs in C (cb_lms_weights in ClauseBank.c).
        """
        models, n, clauses = C.shape
        C = np.ascontiguousarray(C)
        C = C.view(np.uint8) if C.dtype == np.bool_ else C.astype(np.uint8)  # bool is one byte: no copy
        target = np.ascontiguousarray(target, dtype=np.float64)
        # fixed order, so the strengths of one epoch do not depend on a random shuffle
        order = np.ascontiguousarray(np.random.default_rng(0).permutation(n), dtype=np.uint32)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        average = np.zeros((models, clauses), dtype=np.float64)
        lib.cb_lms_weights(ffi.cast("unsigned char *", C.ctypes.data), ffi.cast("double *", target.ctypes.data),
                           ffi.cast("unsigned int *", order.ctypes.data), ffi.cast("double *", weights.ctypes.data),
                           ffi.cast("double *", average.ctypes.data), models, n, clauses, lr)
        return average

    # ------------------------------------------------------------------ forget pressure

    def penalty(self, W):
        P = self.objective_penalty(W)
        if self.feedback == "cycle":
            P = np.maximum(P, self.cycle_penalty(W))
        return P

    def objective_penalty(self, W):
        """CORELS-style pruning: an edge must pay for itself; returns the penalty matrix P[i, j].

        CORELS adds a rule only if it lowers the error by at least lambda, so the objective error + lambda * length
        drops. Here W[i, j] (from drop_strength) is what edge i->j buys in error:
            W[i, j] >= min_gain: P[i, j] = 0, the edge is needed and its literals get no forget pressure
            W[i, j] <  min_gain: P[i, j] = p_max * (1 - W[i, j] / min_gain), more pressure the less it buys
        """
        P = np.where(W < self.min_gain, self.p_max * (1.0 - W / self.min_gain), 0.0)
        np.fill_diagonal(P, 0.0)
        return P

    def cycle_penalty(self, W):
        """Penalty P[i, j] on edges that lie on a cycle, from the gradient of NOTEARS' h(A) = tr(e^(A * A)) - d.

        The gradient 2 A * (e^(A * A))^T is zero for an edge i->j with no path back from j to i. On a 2-cycle the
        weaker edge gets the larger penalty. A is W without the edges below min_gain, scaled to a maximum of 1 so
        that the exponential stays small; the gradient is scaled so that the largest penalty is p_max.
        """
        A = np.where(W >= self.min_gain, W, 0.0)
        A = A / max(A.max(), 1e-12)
        G = 2 * A * expm(A * A).T
        np.fill_diagonal(G, 0.0)
        return self.p_max * G / max(G.max(), 1e-12)

    def apply_penalty(self, P):
        """Use P[i, j] in the next epoch as the probability that Type Ia on x_i's literals in TM_j becomes Type Ib
        (forget) and that Type II on them is skipped (TMRegressor.set_cycle_p)."""
        for j, tm in enumerate(self.tms):
            p_bits = np.zeros(sum(len(self.cuts_[i]) for i in self.cols[j]), dtype=np.float32)
            for i, c in self.cols[j].items():
                p_bits[c] = P[i, j]
            tm.set_cycle_p(p_bits)


def cycle_edges(E):
    """Boolean mask of the edges i->j that lie on a cycle, i.e. that have a path back from j to i."""
    reach = E.astype(bool)
    for k in range(len(E)):
        reach = reach | (reach[:, [k]] & reach[[k], :])
    return E.astype(bool) & reach.T


def break_cycles(W, E):
    """Remove the weakest edge that lies on a cycle until no cycle is left."""
    E = E.copy()
    while (on_cycle := cycle_edges(E)).any():
        E[np.unravel_index(np.argmin(np.where(on_cycle, W, np.inf)), E.shape)] = 0
    return E
