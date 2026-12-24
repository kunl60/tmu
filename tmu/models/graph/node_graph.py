"""Graph learning with one regression Tsetlin Machine per node.

TMNodeGraph learns a directed graph over d continuous variables. Each variable x_j gets its own TMRegressor (TM_j)
that predicts x_j from the threshold bits of the other variables, and the edge i->j is how much TM_j needs x_i.

feedback="online" and "cycle" learn a penalty matrix P during training, on every training sample, with no
validation pass (TMRegressor drop_of_feature, cb_drop_update). For every node j, the gate
m_i = 1 - P[i, j] is the probability that TM_j keeps x_i, and P follows a stochastic gradient of
    J(m) = E[log MSE] + min_gain * sum_i m_i
over random keep masks drawn with those probabilities (CORELS lambda = min_gain): x_i keeps its gate only if it lowers
the log error by more than min_gain. Since the other variables are randomly dropped as well, all gates of TM_j move
together: of two variables that carry the same information one wins and the other is dropped, where testing one
variable at a time finds each of them unneeded. On each sample TM_j masks x_u with probability P[u, j], and for every
kept variable x_i its clauses use, g_i is the relative rise of the sample's squared error if
x_i's literals were left out too, with the clauses and weights as they are: the signed weights of the clauses that
only x_i's literals stop from firing. P[i, j] += gradient_lr / samples * (min_gain - g_i) at once, so x_i loses its
gate where its literals do not stop wrong votes. W[i, j] is the epoch's mean g_i, on the training data. Keep
bipolar=True (the default): with positive clauses only, leaving literals out can only raise the vote and every variable
looks needed. After every epoch, forget pressure is applied:
  "online"  the pressure is P
  "cycle"   the pressure is max(P, C): the cycle penalty C[i, j] builds up over the epochs on edges that lie on a cycle
            and are weaker than the way back from j to i, until they leave TM_j (see _update_cycle_penalty)
edges_ are the edges with an open gate (P < 0.5, and C < 0.5) that TM_j still uses (W > 0). graph_ is
edges_: no edge is deleted afterwards, so it may have cycles, with "cycle" only those its penalty has not removed. For a
DAG, use break_cycles(tm.strength_, tm.edges_).

feedback="shuffle" learns P on every training sample too, but measures g_i by shuffling x_i instead of leaving its
literals out (TMRegressor drop_measure="shuffle", cb_shuffle_update). On each sample a random group of variables is
shuffled first: each gets its value from a random training row. The share of variables in the group is drawn per sample
from [0, shuffle_q] and does not depend on P. Then, for every variable x_i outside the group that TM_j's clauses use, g_i
is the extra squared error when x_i is shuffled too, relative to the running error with nothing shuffled, and P moves by
the same step as above. P is learned and applied in the same way. Nothing makes the graph
acyclic: when TM_j needs x_i and TM_i needs x_j, both i->j and j->i are in it, and graph_ is edges_, with its cycles.

feedback="cycle_shuffle" is "shuffle" plus the cycle penalty of "cycle": g_i, and so P and W, come from shuffling, and
the pressure is max(P, C), with C built up from the shuffled W.

refine(), after training with any feedback, searches over variable orders with refitted TMs and makes graph_ a DAG.

The forget pressure works inside the clause feedback (ClauseBank.set_cycle_p): with probability P[i, j], Type Ia
does not reinforce x_i's literals in TM_j and Type II on them is skipped. Their state stays where it is, so they leave
only through Type Ib, when the clause does not fire: a small s (1.0) makes that fast. It needs the CPU clause bank.

strength picks how W measures the error rise, and with it what the
edge directions rest on:
  "ratio" (default) log error ratio, no units. W does not depend on the variances of the variables (the inputs are
          quantile bits), so rescaling or standardizing any variable leaves the graph the same. Directions come from
          the nonlinearity of the relations (additive noise models, as in CAM); for linear Gaussian data the two
          directions of an edge get about the same W and the direction is not identifiable.
  "raw"   absolute error rise in raw units of x_j. Directions rest on the equal noise variance assumption: every x_j
          has noise of the same variance, so do not standardize the data if the directions matter (Peters &
          Buehlmann 2014). It also finds directions in linear Gaussian data, where the variances differ.
For feedback="cycle" and "cycle_shuffle" the strength only picks the directions (the cycle penalty), and for "online" and "shuffle", which
pick no directions, it only sets the units of W (and what break_cycles removes, if you call it): P always learns
from the relative rise g_i, and min_gain stays a relative rise, so which edges have an open gate does not depend on the
units of the variables.

Predictions count empty clauses as firing, as they do during training, where the TM learns to use them as a bias
term; TMRegressor.predict leaves them out, which shifts every prediction.

    tm = TMNodeGraph(number_of_clauses=100, T=500, s=1.0, feedback="cycle")
    for epoch in range(20):
        tm.fit(X)                # X: (samples, variables), continuous
    tm.graph_                    # (variables, variables) 0/1, graph_[i, j] = 1 for the edge i->j
    X_hat = tm.predict(X_test)   # (samples, variables), each column predicted from the other variables
"""

import numpy as np

from tmu.models.regression.vanilla_regressor import TMRegressor

FEEDBACK = ("shuffle", "cycle", "online", "cycle_shuffle")  # all learn P during training
SHUFFLE_FEEDBACK = ("shuffle", "cycle_shuffle")  # measure g_i by shuffling x_i, the others leave its literals out
CYCLE_FEEDBACK = ("cycle", "cycle_shuffle")  # add the cycle penalty C to the forget pressure
STRENGTH = ("ratio", "raw")


class TMNodeGraph:
    def __init__(
            self,
            number_of_clauses,
            T,
            s,
            platform="CPU",
            weighted_clauses=True,
            max_included_literals=None,
            feedback="online",
            strength="ratio",
            min_gain=0.05,
            bins=10,
            validation_fraction=1 / 3,
            seed=None,
            gradient_lr=2.0,
            bipolar=True,
            cycle_lr=0.2,
            shuffle_q=0.5,
            warmup=10,
            **tm_kwargs
    ):
        """
        number_of_clauses, T, s, platform, weighted_clauses, max_included_literals: settings of every node's
            TMRegressor; other TMRegressor arguments can be passed as keywords (tm_kwargs).
        feedback: "shuffle", "cycle", "online" or "cycle_shuffle", see the module docstring.
        strength: "ratio" or "raw", how W measures the error rise, see the module docstring.
        min_gain: least relative error rise an edge must buy to be kept (CORELS lambda), for both strengths.
        bins: quantile bins per variable; each variable becomes bins - 1 threshold bits.
        validation_fraction: share of X held out for the validation error when fit gets no X_val.
        seed: TM_j gets seed + 1 + j, and the validation split uses seed; None for random.
        gradient_lr: the step on P per epoch, spread over its samples.
        bipolar: two clause polarities in every TM, half the clauses vote +, half - (TMRegressor bipolar).
        cycle_lr: for feedback="cycle" and "cycle_shuffle", the largest step on the cycle penalty C per epoch.
        shuffle_q: for feedback="shuffle" and "cycle_shuffle", the largest share of the other variables shuffled along
            with x_i, in [0, 1).
        warmup: the edges after this many epochs are candidates for refine, along with the final ones.
        """
        assert feedback in FEEDBACK, f"feedback must be one of {FEEDBACK}"
        assert strength in STRENGTH, f"strength must be one of {STRENGTH}"
        assert platform == "CPU" and weighted_clauses, 'the drop probabilities need platform="CPU" and weighted_clauses'
        self.number_of_clauses, self.T, self.s = number_of_clauses, T, s
        self.platform, self.weighted_clauses = platform, weighted_clauses
        self.max_included_literals = max_included_literals
        self.feedback, self.min_gain = feedback, min_gain
        self.strength = strength
        self.bins, self.validation_fraction, self.seed = bins, validation_fraction, seed
        self.gradient_lr, self.bipolar, self.cycle_lr = gradient_lr, bipolar, cycle_lr
        self.shuffle_q = shuffle_q
        self.warmup = warmup
        self.support_ = None  # the edges after warmup epochs: candidates for refine
        self.refined_ = None  # the DAG found by refine
        self.refine_scores_ = None  # the objective at the start of refine and after each accepted move
        self._rng = np.random.default_rng(seed)
        self.tm_kwargs = tm_kwargs
        self.P_ = None  # the learned penalties, P_[i, j] on x_i's literals in TM_j

        self.C_ = None  # feedback="cycle" and "cycle_shuffle": the cycle penalties, C_[i, j] on x_i's literals in TM_j

        self.tms = None  # TM_j, made on the first fit
        self.epoch = 0
        self._data = None  # ((X, X_val), inputs and targets of the last fit): repeated fits on the same X build them once
        self._gain = None  # the relative error rises, equal to _W for strength="ratio"
        self._W = self._errors = None  # from the last measure, None when training has changed the TMs since

    # ------------------------------------------------------------------ fit / predict

    def fit(self, X, X_val=None, epochs=1):
        """Train every node's TM for epochs epochs on X (samples, variables) and update the graph.

        The validation error is measured on X_val; without it, a fixed validation_fraction of X is held out (the same rows every call).
        Call it once per epoch, like the other TMs, or once with epochs > 1.
        """
        X_tr, Y_tr, X_va, Y_va = self._prepare(X, X_val)
        for _ in range(epochs):
            self.epoch += 1
            for j, tm in enumerate(self.tms):
                tm.drop_lr = self.gradient_lr
                tm.fit(X_tr[j], Y_tr[:, j])
            self._W = self._errors = self.refined_ = None
            self.P_ = self._online_P()
            if self.epoch == self.warmup:
                self.support_ = self.edges_
            self.apply_penalty(self.penalty())
        return self

    def predict(self, X):
        """Each variable predicted from the other variables: (samples, variables), raw units."""
        assert self.tms is not None, "call fit first"
        bits = self._encode(np.asarray(X, dtype=np.float64))
        return np.stack([self._predict_node(j, self._node_input(bits, j)) for j in range(self.d)], axis=1) + self.mean_

    @property
    def strength_(self):
        """W[i, j]: mean error rise of x_j over the last training epoch (see strength) when TM_j loses x_i. 0 for variables TM_j does not use."""
        self._measure()
        return self._W

    @property
    def validation_error_(self):
        """MSE of every node's prediction on the validation data of the last fit."""
        self._measure()
        return self._errors

    @property
    def edges_(self):
        """The edges with an open gate, P_ and C_ < 0.5, that TM_j still uses (W > 0)."""
        P = np.zeros((self.d, self.d)) if self.P_ is None else self.P_
        if self.C_ is not None:
            P = np.maximum(P, self.C_)
        return ((P < 0.5) & (self.strength_ > 0) & (self._gain > 0)).astype(int)

    @property
    def graph_(self):
        """The learned graph, graph_[i, j] = 1 for the edge i->j: edges_ itself, for every feedback. No edge is
        deleted to break cycles, so it may have some; break_cycles(strength_, edges_) gives a DAG. After refine() it is
        the DAG that refine found."""
        return self.edges_ if self.refined_ is None else self.refined_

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
        self.var = []  # var[j][i]: number of x_i among TM_j's variables (its entry in drop_p)
        for j in range(self.d):
            cols, pos = {}, 0
            for i in range(self.d):
                if i != j:
                    cols[i], pos = slice(pos, pos + len(self.cuts_[i])), pos + len(self.cuts_[i])
            self.cols.append(cols)
            self.var.append({i: k for k, i in enumerate(cols)})
        self.tms = []
        for j in range(self.d):
            drop_of_feature = np.concatenate([np.full(len(self.cuts_[i]), k) for i, k in self.var[j].items()])
            per_node = dict(drop_of_feature=drop_of_feature, drop_cost=self.min_gain,
                            drop_measure="shuffle" if self.feedback in SHUFFLE_FEEDBACK else "remove",
                            drop_shuffle_q=self.shuffle_q)
            self.tms.append(TMRegressor(self.number_of_clauses, self.T, self.s, platform=self.platform,
                                        weighted_clauses=self.weighted_clauses,
                                        max_included_literals=self.max_included_literals,
                                        seed=None if self.seed is None else self.seed + 1 + j,
                                        bipolar=self.bipolar, **per_node, **self.tm_kwargs))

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
        """TM_j's prediction (centred units) from clause outputs, as in training: weighted sum clipped to
        tm.vote_range() ([0, T], or [-T, T] with bipolar clauses)."""
        tm = self.tms[j]
        weights = tm.weight_bank.get_weights()
        votes = np.clip((clause_outputs @ weights).astype(np.int32), *tm.vote_range())
        return tm.decode_votes(votes)

    def _predict_node(self, j, X):
        return self._output(j, self.violations(j, X)[1] == 0)

    # ------------------------------------------------------------------ graph

    def _measure(self):
        """W and the validation errors of every node, unless the TMs have not changed since the last measure."""
        if self._W is not None:
            return
        assert self._data is not None, "call fit first"
        _, _, X_va, Y_va = self._data[1]
        W, R, errors = np.zeros((self.d, self.d)), np.zeros((self.d, self.d)), np.zeros(self.d)
        for j in range(self.d):
            errors[j] = np.mean((self._predict_node(j, X_va[j]) - Y_va[:, j]) ** 2)
            # the last epoch's mean error rises, on the training data
            gain, rise = self.tms[j].drop_gain_, self.tms[j].drop_rise_
            for i, k in self.var[j].items():
                R[i, j] = max(0.0, gain[k])
                W[i, j] = R[i, j] if self.strength == "ratio" else max(0.0, rise[k])
        self._W, self._gain, self._errors = W, R, errors

    # ------------------------------------------------------------------ forget pressure

    def _online_P(self):
        """P_[i, j] from TM_j's online drop probabilities."""
        P = np.zeros((self.d, self.d))
        for j, tm in enumerate(self.tms):
            for i, k in self.var[j].items():
                P[i, j] = tm.drop_p[k]
        return P

    def penalty(self):
        """The forget pressure for the next epoch: the learned P_, for feedback="cycle" and "cycle_shuffle" raised to
        the cycle penalty C_ where that is larger."""
        if self.feedback in CYCLE_FEEDBACK:
            self._update_cycle_penalty()
            return np.maximum(self.P_, self.C_)
        return self.P_

    def _update_cycle_penalty(self):
        """One step per epoch on the cycle penalty C_[i, j] of every edge i->j that lies on a cycle:
            C_ += cycle_lr * (back - W) / (back + W), clipped to [0, 1]
        W[i, j] is the edge's strength and back[i, j] the strength of the way back from j to i (way_back), over the
        edges that pay for themselves (relative rise >= min_gain) and have an open gate. An edge weaker than its way
        back gains penalty until it leaves TM_j, a stronger one loses it, so of a 2-cycle the stronger direction stays.
        The step depends only on the edge and its own way back, not on the other cycles of the graph, and C_ is kept
        across epochs: an edge needs several epochs of high pressure to leave the clauses.
        """
        if self.C_ is None:
            self.C_ = np.zeros((self.d, self.d))
        W = self.strength_
        back = way_back(np.where((self._gain >= self.min_gain) & (self.edges_ == 1), W, 0.0))
        on_cycle = (back > 0) & (W > 0)
        np.fill_diagonal(on_cycle, False)
        step = np.where(on_cycle, (back - W) / np.maximum(back + W, 1e-12), 0.0)
        self.C_ = np.clip(self.C_ + self.cycle_lr * step, 0.0, 1.0)

    # ------------------------------------------------------------------ search over orders

    def _fit_subset(self, j, parents, epochs, norm=None, gates=False):
        """A new TM for x_j from the given variables only. gates=True: the variables whose gate stays open.
        Otherwise the MSE on the validation data."""
        X_tr, Y_tr, X_va, Y_va = self._data[1]
        parents = sorted(parents)
        if not parents:
            return frozenset() if gates else float(np.mean((Y_va[:, j] - Y_tr[:, j].mean()) ** 2))
        cols = np.concatenate([np.arange(self.cols[j][i].start, self.cols[j][i].stop) for i in parents])
        var = np.concatenate([np.full(len(self.cuts_[i]), k) for k, i in enumerate(parents)])
        kwargs = dict(drop_of_feature=var, drop_cost=self.min_gain) if gates else {}
        tm = TMRegressor(self.number_of_clauses, self.T, self.s, platform=self.platform,
                         weighted_clauses=self.weighted_clauses, max_included_literals=self.max_included_literals,
                         seed=None if self.seed is None else self.seed + 1 + j, bipolar=self.bipolar,
                         **kwargs, **self.tm_kwargs)
        X, X_val = np.ascontiguousarray(X_tr[j][:, cols]), X_va[j][:, cols]
        if gates:
            tm.drop_lr, tm.drop_norm = self.gradient_lr, norm
        for _ in range(epochs):
            tm.fit(X, Y_tr[:, j])
            if gates:
                tm.set_cycle_p(tm.drop_p[var])
        if gates:
            return frozenset(i for k, i in enumerate(parents) if tm.drop_p[k] < 0.5 and tm.drop_gain_[k] > 0)
        included = tm.clause_bank.get_literals().astype(np.float32)
        pos, neg = np.hsplit(included, 2)
        fires = (pos.sum(axis=1) + X_val.astype(np.float32) @ (neg - pos).T) == 0
        votes = np.clip((fires @ tm.weight_bank.get_weights()).astype(np.int32), *tm.vote_range())
        return float(np.mean((tm.decode_votes(votes) - Y_va[:, j]) ** 2))

    def refine(self, epochs=20, max_moves=100):
        """Search over variable orders from the learned graph, for any feedback. The parents of x_j are chosen by the
        gates of a new TM among its candidates (linked to x_j in edges_ or support_) that come before it in the order;
        then another TM fitted on those parents gives its validation error. The objective, on the validation
        data, is min_gain * (number of edges) + sum_j log MSE_j for strength="ratio" (Gaussian noise, variances may
        differ), or + d * log(mean_j MSE_j) for strength="raw" (equal noise variances). A move puts one of two linked variables on the other side of the
        other; it is kept only if the objective falls. Ends in a local optimum, not always the best order.
        The validation data select the graph, so they are not a test set afterwards."""
        E = self.edges_
        S = E if self.support_ is None else E | self.support_
        S = (S | S.T).astype(bool)
        norm = float(np.mean(self.validation_error_)) if self.strength == "raw" else None
        chosen, error = {}, {}

        def evaluate(order):
            G, mse, before = np.zeros((self.d, self.d), dtype=int), np.zeros(self.d), set()
            for j in order:
                candidates = frozenset(i for i in before if S[i, j])
                if (j, candidates) not in chosen:
                    chosen[j, candidates] = self._fit_subset(j, candidates, epochs, norm, gates=True)
                parents = chosen[j, candidates]
                if (j, parents) not in error:
                    error[j, parents] = self._fit_subset(j, parents, epochs)
                G[list(parents), j] = 1
                mse[j] = error[j, parents]
                before.add(j)
            fit = self.d * np.log(mse.mean()) if self.strength == "raw" else np.log(mse).sum()
            return fit + self.min_gain * G.sum(), G

        order = topological_order(break_cycles(self.strength_, E))
        best, G = evaluate(order)
        self.refine_scores_ = [best]
        improved = True
        while improved and len(self.refine_scores_) <= max_moves:
            improved = False
            for a, b in np.argwhere(np.triu(S, 1)).tolist():
                if order.index(a) > order.index(b):
                    a, b = b, a
                for move, target in ((b, a), (a, b)):  # b to just before a, or a to just after b
                    new = [v for v in order if v != move]
                    new.insert(new.index(target) + (move == a), move)
                    value, G_new = evaluate(new)
                    if value < best - 1e-9:
                        order, best, G, improved = new, value, G_new, True
                        self.refine_scores_.append(best)
                        break
        self.refined_ = G
        return self

    def apply_penalty(self, P):
        """Use P[i, j] in the next epoch as the probability that Type Ia does not reinforce x_i's literals in TM_j
        (they stay as they are, Type Ib takes them out) and that Type II on them is skipped
        (TMRegressor.set_cycle_p)."""
        for j, tm in enumerate(self.tms):
            p_bits = np.zeros(sum(len(self.cuts_[i]) for i in self.cols[j]), dtype=np.float32)
            for i, c in self.cols[j].items():
                p_bits[c] = P[i, j]
            tm.set_cycle_p(p_bits)


def topological_order(E):
    """An order of the nodes of the DAG E with every parent before its children."""
    order, left = [], list(range(len(E)))
    while left:
        j = next(j for j in left if not E[left, j].any())
        order.append(j)
        left.remove(j)
    return order


def way_back(W):
    """back[i, j]: strength of the best path from j to i along the edges W > 0, 0 if there is none. A path is as strong
    as its weakest edge."""
    best = W.copy()  # best[i, j]: from i to j
    for k in range(len(W)):
        best = np.maximum(best, np.minimum(best[:, [k]], best[[k], :]))
    return best.T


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
