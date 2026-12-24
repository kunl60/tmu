# Copyright (c) 2023 Ole-Christoffer Granmo
from tmu.models.base import SingleClauseBankMixin, SingleWeightBankMixin, TMBaseModel
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from tmu.weight_bank import WeightBank
from tmu.tmulib import ffi, lib
import numpy as np
import logging

_LOGGER = logging.getLogger(__name__)


class TMRegressor(TMBaseModel, SingleClauseBankMixin, SingleWeightBankMixin):

    max_y: float
    min_y: float

    def __init__(
            self,
            number_of_clauses,
            T,
            s,
            platform='CPU',
            patch_dim=None,
            feature_negation=True,
            boost_true_positive_feedback=1,
            reuse_random_feedback=0,
            max_included_literals=None,
            number_of_state_bits_ta=8,
            weighted_clauses=False,
            clause_drop_p=0.0,
            literal_drop_p=0.0,
            seed=None,
            variable_of_feature=None,
            variable_states=1000,
            variable_dec_p=1.0,
            variable_inc_p=1.0,
            group_of_feature=None,
            group_penalty=0.0,
            bipolar=False,
            drop_of_feature=None,
            drop_lr=0.0,
            drop_cost=0.01,
            drop_measure="remove",
            drop_shuffle_q=0.5
    ):
        """variable_of_feature turns on variable feedback: one entry per input feature (bit) of X, giving the variable
        it encodes (for instance np.repeat(np.arange(n), bits_per_feature) after a thermometer binarizer).

        Each variable gets an automaton with states 1..2*variable_states, starting at the top. For every training
        sample, each variable's literals are masked out and the vote recomputed: if the error is no larger without them,
        the variable did not help on this sample and its automaton is decremented (with probability variable_dec_p);
        if it moves the vote away, the automaton is incremented (with probability variable_inc_p). While a variable's
        state is at most variable_states, it is off: Type Ia no longer reinforces its literals and Type II on
        them is skipped, so only Type Ib moves them, out of the clauses (set_cycle_p with p = 1). CPU only; it takes over set_cycle_p.

        group_of_feature turns on the group penalty (variable selection during training): one entry per input feature
        (bit) of X, giving the variable it encodes, as variable_of_feature. group_penalty is the penalty: a scalar for
        all variables, or one value per variable. When a clause gets Type Ia, a literal that would be reinforced but
        whose variable the clause does not use yet gets Type Ib instead with probability group_penalty, and Type II
        skips its include increment with that probability. Literals of a variable the clause already uses are not
        touched, so bringing a variable into a clause costs, using more of its literals is free, and a variable whose
        feedback does not beat the penalty leaves every clause. CPU only; it takes precedence over set_cycle_p.

        With weighted_clauses, the clause weights learn by the TM's own rule: integer weights, +1 / -1 on the firing
        clauses with probability (error / T)^2, never crossing 0.

        bipolar=True gives the clauses two polarities, as in the classifier: the first half of the clauses vote +, the
        second half -, stored as signed weights (+1 / -1 at the start, never crossing 0). The target is centred on the
        mean of Y and scaled into [-T, T], so a vote sum of 0 predicts the mean, and the vote is clipped to [-T, T].
        Feedback follows the sign of the error: when the vote is too low, positive clauses get Type I and negative
        clauses Type II, and every firing clause's weight is incremented (a negative weight moves towards -1); when it
        is too high, the other way round. A clause that starts firing when a literal is left out can then push the
        vote either way, where with positive clauses only it can only push it up.

        drop_of_feature turns on online drop probabilities: one entry per input feature (bit) of X, giving the variable
        it encodes (-1 for none). Each variable v has a drop probability drop_p[v], learned on every training sample
        while the TM trains: v is masked out of the measurement with probability drop_p[v], and for every variable that
        is kept and used by some clause, g_v is the relative rise of the sample's squared error if v's literals were
        left out too, with the clauses and weights as they are (cb_drop_update). Then
            drop_p[v] += drop_lr / samples * (drop_cost - g_v), clipped to [0, 1],
        so one epoch moves drop_p by about drop_lr times the epoch's mean of drop_cost - g_v: a stochastic gradient of
        E[log MSE] + drop_cost * (number of kept variables) over the random masks. drop_gain_ is the epoch's mean g_v
        per variable (0 if never tested). drop_p only watches: the clauses train as without it, unless it is handed to
        set_cycle_p as forget pressure (TMNodeGraph feedback="shuffle", "online" and "cycle" do that). drop_lr = 0
        measures drop_gain_ without moving drop_p. drop_measure="shuffle" tests v by giving it its value from a random training row instead
        of leaving its literals out, after shuffling a random group of the other variables (each with probability q,
        drawn per sample from [0, drop_shuffle_q]); the group does not depend on drop_p (cb_shuffle_update).
        Use "remove" with bipolar=True: with positive clauses only, leaving literals out can only raise the vote, and g_v is biased towards keeping every variable. CPU only, number_of_patches == 1.
        """
        self.drop_of_feature = None if drop_of_feature is None else np.asarray(drop_of_feature, dtype=np.int64)
        self.drop_lr, self.drop_cost = drop_lr, drop_cost
        assert drop_measure in ("remove", "shuffle"), 'drop_measure must be "remove" or "shuffle"'
        assert 0 <= drop_shuffle_q < 1, "drop_shuffle_q must be in [0, 1)"
        self.drop_measure, self.drop_shuffle_q = drop_measure, drop_shuffle_q
        self.drop_p = None
        self.drop_norm = None  # set by TMNodeGraph.refine: g_v is relative to this error (squared units of Y), not the running error
        self.bipolar = bipolar
        self.group_of_feature = None if group_of_feature is None else np.asarray(group_of_feature, dtype=np.int64)
        self.group_penalty = group_penalty
        self.variable_of_feature = None if variable_of_feature is None else np.asarray(variable_of_feature, dtype=np.int64)
        self.variable_states = variable_states
        self.variable_dec_p = variable_dec_p
        self.variable_inc_p = variable_inc_p
        self.variable_state = None
        super().__init__(
            number_of_clauses=number_of_clauses,
            T=T,
            s=s,
            platform=platform,
            patch_dim=patch_dim,
            feature_negation=feature_negation,
            boost_true_positive_feedback=boost_true_positive_feedback,
            reuse_random_feedback=reuse_random_feedback,
            max_included_literals=max_included_literals,
            number_of_state_bits_ta=number_of_state_bits_ta,
            weighted_clauses=weighted_clauses,
            clause_drop_p=clause_drop_p,
            literal_drop_p=literal_drop_p,
            seed=seed
        )
        SingleClauseBankMixin.__init__(self)
        SingleWeightBankMixin.__init__(self)

    def init_clause_bank(self, X: np.ndarray, Y: np.ndarray):
        clause_bank_type, clause_bank_args = self.build_clause_bank(X=X)
        self.clause_bank = clause_bank_type(**clause_bank_args)

        if self.max_included_literals is None:
            self.max_included_literals = self.clause_bank.number_of_literals

    def init_weight_bank(self, X: np.ndarray, Y: np.ndarray):
        weights = np.ones(self.number_of_clauses, dtype=np.int32)
        if self.bipolar:
            weights[self.number_of_clauses // 2:] = -1  # second half: negative polarity
            self.positive_clauses = (weights > 0).astype(np.uint32)
            self.negative_clauses = (weights < 0).astype(np.uint32)
        self.weight_bank = WeightBank(weights)

    def init_after(self, X: np.ndarray, Y: np.ndarray):
        self.max_y = np.max(Y)
        self.min_y = np.min(Y)
        if self.bipolar:  # centre on the mean, scale the farther end to T
            self.center_y = float(np.mean(Y))
            self.scale_y = float(max(self.max_y - self.center_y, self.center_y - self.min_y))
        else:
            self.center_y = float(self.min_y)
            self.scale_y = float(self.max_y - self.min_y)

    def vote_range(self):
        """The range the vote sum is clipped to: [-T, T] with bipolar clauses, else [0, T]."""
        return (-self.T if self.bipolar else 0), self.T

    def encode_y(self, Y):
        """Targets in votes: [0, T] from min_y to max_y, or with bipolar clauses [-T, T] with 0 at the mean."""
        if self.scale_y == 0:
            return np.zeros(np.shape(Y), dtype=np.int32)
        return ((np.asarray(Y) - self.center_y) / self.scale_y * self.T).astype(np.int32)

    def decode_votes(self, votes):
        """Vote sums back to the units of Y (the inverse of encode_y)."""
        return np.asarray(votes, dtype=np.float64) * self.scale_y / self.T + self.center_y

    def set_cycle_p(self, p_features):
        """Cycle pressure for structure learning, one probability per input feature (bit) of X, or None for off.

        With probability p_features[f], Type Ia feedback does not reinforce feature f's literals (f and its
        negation): their state stays, and only Type Ib takes them out. Type II on them is skipped. Needs a CPU clause bank, so call it after the first fit.
        """
        assert getattr(self, "clause_bank", None) is not None, "call set_cycle_p after the first fit"
        assert hasattr(self.clause_bank, "set_cycle_p"), "set_cycle_p is only implemented for the CPU clause bank"
        if p_features is None:
            self.clause_bank.set_cycle_p(None)
            return
        p = np.asarray(p_features, dtype=np.float32)
        self.clause_bank.set_cycle_p(np.concatenate([p, p]))  # literals: features, then their negations

    def _init_group_penalty(self):
        """Hands the variable of each literal (features, then their negations) and the penalty to the clause bank,
        once."""
        if self.clause_bank.group_masks is not None:
            return
        assert hasattr(self.clause_bank, "set_group_penalty"), "the group penalty is only implemented for the CPU clause bank"
        number_of_features = self.clause_bank.number_of_literals // 2
        assert self.group_of_feature.shape == (number_of_features,), \
            f"group_of_feature needs one entry per input feature ({number_of_features})"
        number_of_variables = int(self.group_of_feature.max()) + 1
        penalty = np.broadcast_to(np.asarray(self.group_penalty, dtype=np.float32), (number_of_variables,))
        self.clause_bank.set_group_penalty(np.concatenate([self.group_of_feature, self.group_of_feature]), penalty)

    def variable_usage(self, variable_of_feature):
        """Number of clauses that include at least one literal (the feature or its negation) of each variable."""
        variable_of_feature = np.asarray(variable_of_feature, dtype=np.int64)
        literals = self.clause_bank.get_literals()  # (clauses, literals): features, then their negations
        variable_of_literal = np.concatenate([variable_of_feature, variable_of_feature])[:literals.shape[1]]
        number_of_variables = int(variable_of_feature.max()) + 1
        uses = np.zeros((literals.shape[0], number_of_variables), dtype=bool)
        for v in range(number_of_variables):
            uses[:, v] = literals[:, variable_of_literal == v].any(axis=1)
        return uses.sum(axis=0)

    def _init_drop(self):
        """Builds, once, the variable of each literal (features, then their negations), drop_p at 0 and the gain
        accumulators."""
        if self.drop_p is not None:
            return
        assert hasattr(self.clause_bank, "set_cycle_p"), "drop probabilities are only implemented for the CPU clause bank"
        assert self.clause_bank.number_of_patches == 1, "drop probabilities need number_of_patches == 1"
        number_of_features = self.clause_bank.number_of_literals // 2
        assert self.drop_of_feature.shape == (number_of_features,), \
            f"drop_of_feature needs one entry per input feature ({number_of_features})"
        self.drop_variable_of_literal = np.ascontiguousarray(
            np.concatenate([self.drop_of_feature, self.drop_of_feature]), dtype=np.int32)
        number_of_variables = int(self.drop_of_feature.max()) + 1
        self.drop_p = np.zeros(number_of_variables, dtype=np.float64)
        self.drop_gain_sum = np.zeros(number_of_variables, dtype=np.float64)
        self.drop_gain_count = np.zeros(number_of_variables, dtype=np.float64)
        self.drop_rise_sum = np.zeros(number_of_variables, dtype=np.float64)
        self.drop_mse = None  # running squared error in votes, set at the first fit
        self._drop_base_sq_error = np.zeros(1, dtype=np.float64)

    @property
    def drop_gain_(self):
        """Per variable, the mean relative error rise g_v over the last fit's samples that tested v (0 if none)."""
        return np.where(self.drop_gain_count > 0, self.drop_gain_sum / np.maximum(self.drop_gain_count, 1), 0.0)

    @property
    def drop_rise_(self):
        """As drop_gain_, but the mean absolute rise of the squared error, in squared units of Y."""
        rise = np.where(self.drop_gain_count > 0, self.drop_rise_sum / np.maximum(self.drop_gain_count, 1), 0.0)
        return rise * (self.scale_y / self.T) ** 2

    def _drop_update(self, literal_active, clause_active, target, vote_min, vote_max, u, lr, e):
        """One sample of online drop probabilities, see drop_of_feature. u: this sample's uniform draws, one per
        variable; v is masked out when u[v] < drop_p[v]."""
        dropped = np.ascontiguousarray(u < self.drop_p, dtype=np.uint32)
        gain_before = self.drop_gain_sum.copy()
        norm = self.drop_mse if self.drop_norm is None else self.drop_norm * (self.T / max(self.scale_y, 1e-12)) ** 2
        lib.cb_drop_update(
            self.clause_bank.ptr_ta_state, self.number_of_clauses, self.clause_bank.number_of_literals,
            self.clause_bank.number_of_state_bits_ta, ffi.cast("unsigned int *", literal_active.ctypes.data),
            ffi.cast("unsigned int *", self.encoded_X_train[e, :].ctypes.data),
            ffi.cast("unsigned int *", clause_active.ctypes.data), self.weight_bank.cw_p,
            ffi.cast("int *", self.drop_variable_of_literal.ctypes.data), len(self.drop_p),
            ffi.cast("unsigned int *", dropped.ctypes.data), float(target), int(vote_min), int(vote_max),
            float(norm), float(lr), float(self.drop_cost), 1.0,
            ffi.cast("double *", self.drop_p.ctypes.data), ffi.cast("double *", self.drop_gain_sum.ctypes.data),
            ffi.cast("double *", self.drop_gain_count.ctypes.data),
            ffi.cast("double *", self._drop_base_sq_error.ctypes.data))
        # g_v is the error rise divided by norm: undo that for the absolute rise, in squared votes
        self.drop_rise_sum += (self.drop_gain_sum - gain_before) * norm
        alpha = 1.0 / self.encoded_X_train.shape[0]  # about one epoch of memory
        self.drop_mse = max((1 - alpha) * self.drop_mse + alpha * self._drop_base_sq_error[0], 1.0)

    def _shuffle_update(self, literal_active, clause_active, target, vote_min, vote_max, in_group, donor, lr, e):
        """As _drop_update, with drop_measure="shuffle". in_group: 0/1 per variable, the group shuffled on this
        sample; donor: the training row that each variable's shuffled value comes from."""
        X = self.encoded_X_train
        gain_before = self.drop_gain_sum.copy()
        norm = self.drop_mse if self.drop_norm is None else self.drop_norm * (self.T / max(self.scale_y, 1e-12)) ** 2
        lib.cb_shuffle_update(
            self.clause_bank.ptr_ta_state, self.number_of_clauses, self.clause_bank.number_of_literals,
            self.clause_bank.number_of_state_bits_ta, ffi.cast("unsigned int *", literal_active.ctypes.data),
            ffi.cast("unsigned int *", X.ctypes.data), X.shape[1], int(e),
            ffi.cast("unsigned int *", clause_active.ctypes.data), self.weight_bank.cw_p,
            ffi.cast("int *", self.drop_variable_of_literal.ctypes.data), len(self.drop_p),
            ffi.cast("unsigned int *", in_group.ctypes.data), ffi.cast("int *", donor.ctypes.data),
            float(target), int(vote_min), int(vote_max),
            float(norm), float(lr), float(self.drop_cost), 1.0,
            ffi.cast("double *", self.drop_p.ctypes.data), ffi.cast("double *", self.drop_gain_sum.ctypes.data),
            ffi.cast("double *", self.drop_gain_count.ctypes.data),
            ffi.cast("double *", self._drop_base_sq_error.ctypes.data))
        self.drop_rise_sum += (self.drop_gain_sum - gain_before) * norm
        alpha = 1.0 / X.shape[0]  # about one epoch of memory
        self.drop_mse = max((1 - alpha) * self.drop_mse + alpha * self._drop_base_sq_error[0], 1.0)

    def _init_variable_feedback(self):
        """Builds, once, a literal mask per variable and the automata, all starting at the top state."""
        if self.variable_state is not None:
            return
        assert hasattr(self.clause_bank, "set_cycle_p"), "variable feedback is only implemented for the CPU clause bank"
        number_of_features = self.clause_bank.number_of_literals // 2
        assert self.variable_of_feature.shape == (number_of_features,), \
            f"variable_of_feature needs one entry per input feature ({number_of_features})"

        self.number_of_variables = int(self.variable_of_feature.max()) + 1
        self.variable_masks = np.zeros((self.number_of_variables, self.clause_bank.number_of_ta_chunks), dtype=np.uint32)
        for f, v in enumerate(self.variable_of_feature):
            for k in (f, f + number_of_features):  # the feature, and its negation
                self.variable_masks[v, k // 32] |= np.uint32(1 << (k % 32))

        self.variable_state = np.full(self.number_of_variables, 2 * self.variable_states, dtype=np.int64)
        self.variable_off = np.zeros(self.number_of_variables, dtype=bool)
        self.set_cycle_p(None)

    def _variable_feedback(self, literal_active, clause_active, loss, target, e):
        """Masks out each variable in turn, compares the error, and moves its automaton: down when the variable
        does not help (error no larger without it), up when it does. Then switches the no reinforcement / no Type II
        gate of the variables whose automaton crossed the middle."""
        weights = clause_active * self.weight_bank.get_weights()
        for v in range(self.number_of_variables):
            masked = literal_active & ~self.variable_masks[v]
            outputs = self.clause_bank.calculate_clause_outputs_update(masked, self.encoded_X_train, e)
            pred_v = int(np.clip(int(np.dot(weights, outputs)), *self.vote_range()))
            loss_v = abs(pred_v - int(target))

            if loss_v <= loss and self.rng.rand() < self.variable_dec_p:
                self.variable_state[v] = max(self.variable_state[v] - 1, 1)  # v does not help on this sample
            elif loss_v > loss and self.rng.rand() < self.variable_inc_p:
                self.variable_state[v] = min(self.variable_state[v] + 1, 2 * self.variable_states)

        off = self.variable_state <= self.variable_states
        if not np.array_equal(off, self.variable_off):
            self.variable_off = off
            self.set_cycle_p(off[self.variable_of_feature].astype(np.float32))

    def fit(self, X, Y, shuffle=True, *args, **kwargs):
        self.init(X, Y)

        if not np.array_equal(self.X_train, X):
            self.encoded_X_train = self.clause_bank.prepare_X(X)
            self.X_train = X.copy()

        encoded_Y = np.ascontiguousarray(self.encode_y(Y), dtype=np.int32)
        vote_min, vote_max = self.vote_range()

        # Drops clauses randomly based on clause drop probability
        clause_active = (self.rng.rand(self.number_of_clauses) >= self.clause_drop_p).astype(np.int32)

        # Literals are dropped based on literal drop probability
        literal_active = np.zeros(self.clause_bank.number_of_ta_chunks, dtype=np.uint32)
        literal_active_integer = self.rng.rand(self.clause_bank.number_of_literals) >= self.literal_drop_p
        for k in range(self.clause_bank.number_of_literals):
            if literal_active_integer[k] == 1:
                ta_chunk = k // 32
                chunk_pos = k % 32
                literal_active[ta_chunk] |= (1 << chunk_pos)

        if not self.feature_negation:
            for k in range(self.clause_bank.number_of_literals // 2, self.clause_bank.number_of_literals):
                ta_chunk = k // 32
                chunk_pos = k % 32
                literal_active[ta_chunk] &= (~(1 << chunk_pos))

        literal_active = literal_active.astype(np.uint32)

        if self.variable_of_feature is not None:
            self._init_variable_feedback()

        if self.group_of_feature is not None:
            self._init_group_penalty()

        if self.drop_of_feature is not None:
            self._init_drop()
            self.drop_gain_sum[:] = 0.0
            self.drop_gain_count[:] = 0.0
            self.drop_rise_sum[:] = 0.0
            if self.drop_mse is None:  # start from the error of predicting the mean
                self.drop_mse = max(float(np.var(encoded_Y)), 1.0)
            shape = (X.shape[0], len(self.drop_p))
            drop_u = self.rng.rand(*shape)
            if self.drop_measure == "shuffle":
                assert self.encoded_X_train.flags.c_contiguous and self.encoded_X_train.dtype == np.uint32
                group_q = self.rng.rand(X.shape[0], 1) * self.drop_shuffle_q  # one group size per sample
                drop_group = np.ascontiguousarray(drop_u < group_q, dtype=np.uint32)
                drop_donor = np.ascontiguousarray(self.rng.randint(0, X.shape[0], shape), dtype=np.int32)
            drop_step = self.drop_lr / X.shape[0]

        shuffled_index = np.arange(X.shape[0])
        if shuffle:
            self.rng.shuffle(shuffled_index)

        for e in shuffled_index:
            clause_outputs = self.clause_bank.calculate_clause_outputs_update(literal_active, self.encoded_X_train, e)

            pred_y = np.dot(clause_active * self.weight_bank.get_weights(), clause_outputs).astype(np.int32)
            pred_y = np.clip(pred_y, vote_min, vote_max)
            prediction_error = pred_y - encoded_Y[e]

            if self.drop_of_feature is not None and self.drop_measure == "shuffle":
                self._shuffle_update(literal_active, clause_active, encoded_Y[e], vote_min, vote_max, drop_group[e],
                                     drop_donor[e], drop_step, e)
            elif self.drop_of_feature is not None:
                self._drop_update(literal_active, clause_active, encoded_Y[e], vote_min, vote_max, drop_u[e],
                                  drop_step, e)

            if self.variable_of_feature is not None:
                clause_outputs = clause_outputs.copy()  # the clause bank reuses its output buffer for the masked votes
                self._variable_feedback(literal_active, clause_active, abs(int(prediction_error)), encoded_Y[e], e)

            update_p = min((1.0 * prediction_error / self.T) ** 2, 1.0)  # bipolar errors can reach 2T

            if self.bipolar:
                self._bipolar_feedback(pred_y < encoded_Y[e], pred_y > encoded_Y[e], update_p, clause_outputs,
                                       clause_active, literal_active, e)
            elif pred_y < encoded_Y[e]:
                self.clause_bank.type_i_feedback(
                    update_p=update_p,
                    clause_active=clause_active,
                    literal_active=literal_active,
                    encoded_X=self.encoded_X_train,
                    e=e
                )
                if self.weighted_clauses:
                    self.weight_bank.increment(
                        clause_outputs,
                        update_p,
                        clause_active,
                        False
                    )
            elif pred_y > encoded_Y[e]:
                self.clause_bank.type_ii_feedback(
                    update_p,
                    clause_active,
                    literal_active,
                    self.encoded_X_train,
                    e)

                if self.weighted_clauses:
                    self.weight_bank.decrement(
                        clause_outputs,
                        update_p,
                        clause_active,
                        False
                    )
        return

    def _bipolar_feedback(self, too_low, too_high, update_p, clause_outputs, clause_active, literal_active, e):
        """One sample's feedback with two clause polarities: the clauses that vote the way the vote has to move get
        Type I, the others Type II, and the firing clauses' signed weights move that way (never crossing 0)."""
        if not (too_low or too_high):
            return
        up = self.positive_clauses if too_low else self.negative_clauses  # these should fire more
        down = self.negative_clauses if too_low else self.positive_clauses  # these should fire less
        # clause outputs first: Type I / II write the clause bank, and the weights must move on this sample's outputs
        if self.weighted_clauses:
            if too_low:
                self.weight_bank.increment(clause_outputs, update_p, clause_active, False)
            else:
                self.weight_bank.decrement(clause_outputs, update_p, clause_active, False)
        self.clause_bank.type_i_feedback(update_p, np.ascontiguousarray(clause_active * up, dtype=np.uint32),
                                         literal_active, self.encoded_X_train, e)
        self.clause_bank.type_ii_feedback(update_p, np.ascontiguousarray(clause_active * down, dtype=np.uint32),
                                          literal_active, self.encoded_X_train, e)

    def predict(self, X, **kwargs):
        if not np.array_equal(self.X_test, X):
            self.encoded_X_test = self.clause_bank.prepare_X(X)
            self.X_test = X.copy()

        Y = np.ascontiguousarray(np.zeros(X.shape[0]))
        for e in range(X.shape[0]):
            clause_outputs = self.clause_bank.calculate_clause_outputs_predict(self.encoded_X_test, e)
            pred_y = np.dot(self.weight_bank.get_weights(), clause_outputs).astype(np.int32)
            Y[e] = self.decode_votes(pred_y)
        return Y
