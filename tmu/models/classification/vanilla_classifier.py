# Copyright (c) 2023 Ole-Christoffer Granmo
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
import typing

from tmu.models.base import MultiClauseBankMixin, MultiWeightBankMixin, TMBaseModel
from tmu.util.encoded_data_cache import DataEncoderCache
from tmu.util.statistics import MetricRecorder
from tmu.weight_bank import WeightBank
import numpy as np
import logging

_LOGGER = logging.getLogger(__name__)


class TMClassifier(TMBaseModel, MultiClauseBankMixin, MultiWeightBankMixin):
    def __init__(
            self,
            number_of_clauses: int,
            T: int,
            s: float,
            confidence_driven_updating: bool = False,
            type_i_ii_ratio: float = 1.0,
            type_i_feedback: bool = True,
            type_ii_feedback: bool = True,
            type_iii_feedback: bool = False,
            d: float = 200.0,
            platform: str = 'CPU',
            patch_dim=None,
            feature_negation=True,
            boost_true_positive_feedback=1,
            reuse_random_feedback=0,
            max_included_literals=None,
            number_of_state_bits_ta=8,
            number_of_state_bits_ind=8,
            weighted_clauses=False,
            clause_drop_p=0.0,
            literal_drop_p=0.0,
            batch_size=100,
            incremental=True,
            type_ia_ii_feedback_ratio=0,
            absorbing=-1,
            absorbing_include=None,
            absorbing_exclude=None,
            literal_sampling=1.0,
            feedback_rate_excluded_literals=1,
            literal_insertion_state=-1,
            seed=None,
            use_minimal_feedback=False,
            use_subsumption=False,
            subsumption_theta=20,
            subsumption_eps0=0.01,
            subsumption_beta=0.2,
            subsumption_stop_ratio=None,
            subsumption_stop_patience=2
    ):
        super().__init__(
            number_of_clauses,
            T,
            s,
            confidence_driven_updating=confidence_driven_updating,
            type_i_ii_ratio=type_i_ii_ratio,
            type_i_feedback=type_i_feedback,
            type_ii_feedback=type_ii_feedback,
            type_iii_feedback=type_iii_feedback,
            d=d,
            platform=platform,
            patch_dim=patch_dim,
            feature_negation=feature_negation,
            boost_true_positive_feedback=boost_true_positive_feedback,
            reuse_random_feedback=reuse_random_feedback,
            max_included_literals=max_included_literals,
            number_of_state_bits_ta=number_of_state_bits_ta,
            number_of_state_bits_ind=number_of_state_bits_ind,
            weighted_clauses=weighted_clauses,
            clause_drop_p=clause_drop_p,
            literal_drop_p=literal_drop_p,
            batch_size=batch_size,
            incremental=incremental,
            type_ia_ii_feedback_ratio=type_ia_ii_feedback_ratio,
            absorbing=absorbing,
            absorbing_include=absorbing_include,
            absorbing_exclude=absorbing_exclude,
            literal_sampling=literal_sampling,
            feedback_rate_excluded_literals=feedback_rate_excluded_literals,
            literal_insertion_state=literal_insertion_state,
            seed=seed
        )
        MultiClauseBankMixin.__init__(self, seed=seed)
        MultiWeightBankMixin.__init__(self, seed=seed)
        self.use_minimal_feedback = use_minimal_feedback

        # XCS-style action-set subsumption (see mechanism_subsumption).
        self.use_subsumption = use_subsumption
        self.subsumption_theta = subsumption_theta  # experience must exceed this
        self.subsumption_eps0 = subsumption_eps0    # error must be below this
        self.subsumption_beta = subsumption_beta    # learning rate of the error estimate
        # Auto-stop: once clauses eaten per epoch fall below stop_ratio * (peak eaten per epoch)
        # for stop_patience consecutive epochs, subsumption is switched off for good.
        # None disables auto-stop. Eaten clauses stay dead; survivors keep training normally.
        self.subsumption_stop_ratio = subsumption_stop_ratio
        self.subsumption_stop_patience = subsumption_stop_patience
        self.subsumption_running = use_subsumption
        self.sub_eaten_last_epoch = 0
        self._sub_peak_eaten = 0
        self._sub_slow_epochs = 0

        # These data structures cache the encoded data for the training and test sets. It also makes a fast-check if
        # training data has changed, and only re-encodes if it has.
        self.test_encoder_cache = DataEncoderCache(seed=self.seed)
        self.train_encoder_cache = DataEncoderCache(seed=self.seed)

        self.metrics = MetricRecorder()

    def init_clause_bank(self, X: np.ndarray, Y: np.ndarray):
        clause_bank_type, clause_bank_args = self.build_clause_bank(X=X)
        self.clause_banks.set_clause_init(clause_bank_type, clause_bank_args)
        self.clause_banks.populate(list(range(self.number_of_classes)))

    def init_weight_bank(self, X: np.ndarray, Y: np.ndarray):
        self.weight_banks.set_clause_init(
            WeightBank,
            dict(
                weights=np.concatenate((
                    np.ones(self.number_of_clauses // 2, dtype=np.int32),
                    -1 * np.ones(self.number_of_clauses // 2, dtype=np.int32)
                ))
            )
        )
        self.weight_banks.populate(list(range(self.number_of_classes)))

    def init_after(self, X: np.ndarray, Y: np.ndarray):
        self.positive_clauses = np.concatenate((np.ones(self.number_of_clauses // 2, dtype=np.int32),
                                                np.zeros(self.number_of_clauses // 2, dtype=np.int32)))

        self.negative_clauses = np.concatenate((np.zeros(self.number_of_clauses // 2, dtype=np.int32),
                                                np.ones(self.number_of_clauses // 2, dtype=np.int32)))

        if self.use_subsumption:
            assert self.platform == "CPU", "use_subsumption is only implemented for platform='CPU'"
            n_cls, n_cl = self.number_of_classes, self.number_of_clauses
            cb = self.clause_banks[0]
            # Scorecard per (class, clause).
            self.sub_exp = np.zeros((n_cls, n_cl), dtype=np.int64)      # experience: times fired
            self.sub_err = np.zeros((n_cls, n_cl), dtype=np.float64)    # error: moving avg of "fired wrongly"
            self.sub_alive = np.ones((n_cls, n_cl), dtype=np.int32)     # 0 = subsumed (dead forever)
            self.sub_prev_incl = np.zeros((n_cls, n_cl, cb.number_of_ta_chunks), dtype=np.uint32)
            self.sub_eaten_count = 0
            # Mask out padding bits of the last TA chunk.
            rem = cb.number_of_literals % 32
            self.sub_filter = np.full(cb.number_of_ta_chunks, 0xFFFFFFFF, dtype=np.uint32)
            if rem != 0:
                self.sub_filter[-1] = np.uint32((1 << rem) - 1)

    def init_num_classes(self, X: np.ndarray, Y: np.ndarray):
        return int(np.max(Y) + 1)

    def mechanism_feedback(
            self,
            is_target: bool,
            target: int,
            clause_outputs: np.ndarray,
            update_p: float,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train: np.ndarray,
            sample_idx: int,
    ):
        clause_a = self.positive_clauses if is_target else self.negative_clauses
        clause_b = self.negative_clauses if is_target else self.positive_clauses

        if self.use_subsumption and self.subsumption_running:
            # Runs before any feedback, so eaten clauses get no feedback / weight update.
            self.mechanism_subsumption(
                target=target,
                clause_outputs=clause_outputs,
                correct_side=clause_a,
                clause_active=clause_active
            )

        if self.weighted_clauses:
            if is_target:

                self.weight_banks[target].increment(
                    clause_output=clause_outputs,
                    update_p=update_p,
                    clause_active=clause_active[target],
                    positive_weights=False
                )
            else:
                self.weight_banks[target].decrement(
                    clause_output=clause_outputs,
                    update_p=update_p,
                    clause_active=clause_active[target],
                    negative_weights=False
                )

        if self.type_i_feedback:
            feedback_fn = (
                self.clause_banks[target].type_i_feedback_minimal
                if self.use_minimal_feedback
                else self.clause_banks[target].type_i_feedback
            )
            feedback_fn(
                update_p=update_p * self.type_i_p,
                clause_active=clause_active[target] * clause_a,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx
            )

        if self.type_ii_feedback:
            self.clause_banks[target].type_ii_feedback(
                update_p=update_p * self.type_ii_p,
                clause_active=clause_active[target] * clause_b,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx
            )

        if self.type_iii_feedback:
            self.clause_banks[target].type_iii_feedback(
                update_p=update_p,
                clause_active=clause_active[target] * clause_a,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx,
                target=1
            )

            self.clause_banks[target].type_iii_feedback(
                update_p=update_p,
                clause_active=clause_active[target] * clause_b,
                literal_active=literal_active,
                encoded_X=encoded_X_train,
                e=sample_idx,
                target=0
            )

    def _sub_include_masks(self, target: int, clause_idx: np.ndarray = None) -> np.ndarray:
        """Include bitmask per clause, shape (clauses, ta_chunks). The include bit is the TA's top state bit.
        With clause_idx, only those clauses are read (rows in the same order as clause_idx)."""
        cb = self.clause_banks[target]
        bank = cb.clause_bank.reshape(self.number_of_clauses, cb.number_of_ta_chunks, cb.number_of_state_bits_ta)
        if clause_idx is None:
            return bank[:, :, -1] & self.sub_filter
        return bank[clause_idx, :, -1] & self.sub_filter

    def mechanism_subsumption(
            self,
            target: int,
            clause_outputs: np.ndarray,
            correct_side: np.ndarray,
            clause_active: np.ndarray
    ):
        """XCS-style action-set subsumption for one class on one sample.

        1. Reset scorecards of fired clauses whose literals changed (they are a new rule now).
        2. Update experience / error of every alive clause that fired.
        3. Among the correctly firing clauses (action set), pick ONE approved leader
           (exp > theta, error < eps0, fewest literals, ties random).
        4. Leader eats every clause in the action set that contains all its literals:
           weight moves to the leader, eaten clause is switched off forever.

        Literal counts and containment are computed only for the action set, and only
        once some clause in it is approved.
        """
        exp = self.sub_exp[target]
        err = self.sub_err[target]
        alive = self.sub_alive[target]
        beta = self.subsumption_beta

        # 2a. Which clauses fired (no masks needed for this)
        fired = (clause_outputs > 0) & (clause_active[target] > 0) & (alive > 0)
        if not fired.any():
            return
        fired_idx = np.flatnonzero(fired)

        # 1. Reset on literal change, checked only for fired clauses: exp/err are only
        #    read or updated for fired clauses, so a clause that changed while silent
        #    is caught the next time it fires, before its scorecard is used.
        incl_f = self._sub_include_masks(target, fired_idx)  # (n_fired, ta_chunks)
        prev = self.sub_prev_incl[target]
        changed_pos = np.flatnonzero(np.any(incl_f != prev[fired_idx], axis=1))
        if changed_pos.size:
            changed = fired_idx[changed_pos]
            exp[changed] = 0
            err[changed] = 0.0
            prev[changed] = incl_f[changed_pos]

        # 2b. Scorecard update for clauses that fired
        outcome = np.where(correct_side > 0, 0.0, 1.0)  # 0 = right, 1 = wrong
        exp[fired] += 1
        e = exp[fired]
        rate = np.where(e < 1.0 / beta, 1.0 / e, beta)  # exact average early, moving average after
        err[fired] += rate * (outcome[fired] - err[fired])

        # 3. Pick one leader among correctly firing, approved clauses.
        #    Positions below (a, gi, ...) index into action_idx, not into all clauses.
        action_pos = np.flatnonzero(correct_side[fired_idx] > 0)  # positions within fired_idx
        action_idx = fired_idx[action_pos]
        exp_ok = (exp[action_idx] > self.subsumption_theta) & (err[action_idx] < self.subsumption_eps0)
        if not exp_ok.any():
            return  # early exit: no approved clause, nothing else to compute
        incl_a = incl_f[action_pos]  # masks for action set only (reuses the read from step 1)
        n_lits = np.bitwise_count(incl_a).sum(axis=1)
        candidates = np.flatnonzero(exp_ok & (n_lits > 0))
        if candidates.size == 0:
            return
        fewest = n_lits[candidates].min()
        leaders = candidates[n_lits[candidates] == fewest]
        gi = leaders[self.rng.randint(len(leaders))]
        g = action_idx[gi]

        # 4. Leader eats action-set clauses that contain all of its literals: (incl[g] & ~incl[b]) == 0
        contains_g = ~np.any(incl_a[gi] & ~incl_a, axis=1)
        contains_g[gi] = False
        eaten = action_idx[contains_g]
        if eaten.size == 0:
            return

        weights = self.weight_banks[target].get_weights()  # modified in place (shared with C)
        weights[g] += weights[eaten].sum()
        weights[eaten] = 0
        alive[eaten] = 0
        clause_active[target][eaten] = 0
        self.sub_eaten_count += int(eaten.size)

    def stop_subsumption(self):
        """Switch subsumption off for good. Already eaten clauses stay off."""
        self.subsumption_running = False

    def _update_subsumption_stop(self, eaten_this_epoch: int):
        self.sub_eaten_last_epoch = eaten_this_epoch
        self._sub_peak_eaten = max(self._sub_peak_eaten, eaten_this_epoch)
        if self.subsumption_stop_ratio is None or self._sub_peak_eaten == 0:
            return
        if eaten_this_epoch < self.subsumption_stop_ratio * self._sub_peak_eaten:
            self._sub_slow_epochs += 1
        else:
            self._sub_slow_epochs = 0
        if self._sub_slow_epochs >= self.subsumption_stop_patience:
            self.stop_subsumption()

    def number_of_active_clauses(self) -> int:
        """Clauses not removed by subsumption, over all classes."""
        if not self.use_subsumption or not self.initialized:
            return self.number_of_classes * self.number_of_clauses if self.initialized else 0
        return int(self.sub_alive.sum())

    def mechanism_clause_sum(
            self,
            target: int,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train: np.ndarray,
            sample_idx: int
    ) -> typing.Tuple[int, np.ndarray]:

        clause_outputs: np.ndarray = self.clause_banks[target].calculate_clause_outputs_update(
            literal_active=literal_active,
            encoded_X=encoded_X_train,
            e=sample_idx
        )

        class_sum: np.ndarray = np.dot(
            clause_active[target] * self.weight_banks[target].get_weights(),
            clause_outputs
        ).astype(np.int32)

        class_sum: int = np.clip(class_sum, -self.T, self.T).item()

        return class_sum, clause_outputs

    def mechanism_compute_update_probabilities(
            self,
            is_target: bool,
            class_sum: int
    ) -> float:
        # Confidence-driven updating method
        if self.confidence_driven_updating:
            return (self.T - abs(class_sum)) / self.T

        # Compute based on whether the class is the target or not
        if is_target:
            return (self.T - class_sum) / (2 * self.T)
        return (self.T + class_sum) / (2 * self.T)

    def mechanism_literal_active(self) -> np.ndarray:
        # Literals are dropped based on literal drop probability
        literal_active = np.zeros(self.clause_banks[0].number_of_ta_chunks, dtype=np.uint32)
        literal_active_integer = self.rng.rand(self.clause_banks[0].number_of_literals) >= self.literal_drop_p

        for k in range(self.clause_banks[0].number_of_literals):
            if literal_active_integer[k] == 1:
                ta_chunk = k // 32
                chunk_pos = k % 32
                literal_active[ta_chunk] |= (1 << chunk_pos)

        if not self.feature_negation:
            for k in range(self.clause_banks[0].number_of_literals // 2, self.clause_banks[0].number_of_literals):
                ta_chunk = k // 32
                chunk_pos = k % 32
                literal_active[ta_chunk] &= (~(1 << chunk_pos))
        literal_active = literal_active.astype(np.uint32)

        return literal_active

    def mechanism_clause_active(self) -> np.ndarray:
        # Drops clauses randomly based on clause drop probability
        return (self.rng.rand(len(self.weight_banks), self.number_of_clauses) >= self.clause_drop_p).astype(np.int32)

    def _fit_sample_target(
            self,
            class_sum: int,
            clause_outputs: np.ndarray,
            is_target_class: bool,
            class_value: int,
            sample_idx: int,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train: np.ndarray
    ) -> float:
        """
        Handle operations for a given class type (target or not target).

        :param is_target_class: Boolean indicating if the class is a target.
        :param class_value: Value of the class.
        :param sample_idx: Index of the current sample.
        :param clause_active: Clause active status.
        :param literal_active: Literal active status.
        :param encoded_X_train: Encoded training data.
        :return: Computed update probability for the class.
        """


        update_p: float = self.mechanism_compute_update_probabilities(
            is_target=is_target_class,
            class_sum=class_sum
        )


        self.mechanism_feedback(
            is_target=is_target_class,
            target=class_value,
            clause_outputs=clause_outputs,
            update_p=update_p,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train,
            sample_idx=sample_idx
        )

        return update_p

    def _fit_sample(
            self,
            target: int,
            not_target: int | None,
            sample_idx: int,
            clause_active: np.ndarray,
            literal_active: np.ndarray,
            encoded_X_train
    ) -> dict:

        class_sum, clause_outputs = self.mechanism_clause_sum(
            target=target,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train,
            sample_idx=sample_idx
        )

        update_p_target: float = self._fit_sample_target(
            class_sum=class_sum,
            clause_outputs=clause_outputs,
            is_target_class=True,
            class_value=target,
            sample_idx=sample_idx,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train
        )

        # for incremental, and when we only have 1 sample, there is no other targets
        if not_target is None:
            return dict(
                update_p_target=update_p_target,
                update_p_not_target=None
            )

        class_sum_not, clause_outputs_not = self.mechanism_clause_sum(
            target=not_target,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train,
            sample_idx=sample_idx
        )

        update_p_not_target: float = self._fit_sample_target(
            class_sum=class_sum_not,
            clause_outputs=clause_outputs_not,
            is_target_class=False,
            class_value=not_target,
            sample_idx=sample_idx,
            clause_active=clause_active,
            literal_active=literal_active,
            encoded_X_train=encoded_X_train
        )

        return dict(
            update_p_not_target=update_p_not_target,
            update_p_target=update_p_target
        )

    def fit(
            self,
            X: np.ndarray[np.uint32],
            Y: np.ndarray[np.uint32],
            shuffle: bool = True,
            metrics: typing.Optional[list] = None,
            *args,
            **kwargs
    ):
        metrics = metrics or []
        assert X.shape[0] == len(Y), "X and Y must have the same number of samples"
        assert len(X.shape) >= 2, "X must be a 2D array"
        assert len(Y.shape) == 1, "Y must be a 1D array"
        assert X.dtype == np.uint32, "X must be of type uint32"
        assert Y.dtype == np.uint32, "Y must be of type uint32"

        self.init(X, Y)
        self.metrics.clear()

        encoded_X_train: np.ndarray = self.train_encoder_cache.get_encoded_data(
            data=X,
            encoder_func=lambda x: self.clause_banks[0].prepare_X(x)
        )


        clause_active: np.ndarray = self.mechanism_clause_active()
        if self.use_subsumption:
            clause_active *= self.sub_alive  # subsumed clauses stay off across epochs
        literal_active: np.ndarray = self.mechanism_literal_active()

        sample_indices: np.ndarray = np.arange(X.shape[0])
        if shuffle:
            self.rng.shuffle(sample_indices)

        sub_running_at_start = self.use_subsumption and self.subsumption_running
        eaten_at_start = self.sub_eaten_count if self.use_subsumption else 0

        for sample_idx in sample_indices:
            target: int = Y[sample_idx]
            not_target: int | None = self.weight_banks.sample(exclude=[target])

            history: dict = self._fit_sample(
                target=target,
                not_target=not_target,
                sample_idx=sample_idx,
                clause_active=clause_active,
                literal_active=literal_active,
                encoded_X_train=encoded_X_train
            )

            if "update_p" in metrics:
                self.metrics.add_scalar(group="update_p", key=target, value=history["update_p_target"])
                self.metrics.add_scalar(group="update_p", key=target, value=history["update_p_not_target"])

        if sub_running_at_start:
            self._update_subsumption_stop(self.sub_eaten_count - eaten_at_start)

        return self.metrics.export(
            mean=True,
            std=True
        )

    def predict(
            self,
            X: np.ndarray,
            clip_class_sum: bool = False,
            return_class_sums: bool = False,
            **kwargs
    ):

        encoded_X_test = self.test_encoder_cache.get_encoded_data(
            data=X,
            encoder_func=lambda x: self.clause_banks[0].prepare_X(x)
        )

        class_sums = np.array([
            self.predict_compute_class_sums(
                encoded_X_test=encoded_X_test,
                ith_sample=i,
                clip_class_sum=clip_class_sum
            ) for i in range(X.shape[0])
        ])

        max_classes = np.argmax(class_sums, axis=1)

        if return_class_sums:
            return max_classes, class_sums
        else:
            return max_classes

    def predict_compute_class_sums(
            self,
            encoded_X_test: np.array,
            ith_sample: int,
            clip_class_sum: bool
    ) -> typing.List[int]:
        """The following function evaluates the resulting class sum votes.

        Args:
            ith_sample (int): The index of the sample
            clip_class_sum (bool): Wether to clip class sums

        Returns:
            list[int]: list of all class sums
        """
        class_sums = []
        for ith_class in self.weight_banks.classes():

            class_sum = np.dot(
                self.weight_banks[ith_class].get_weights(),
                self.clause_banks[ith_class].calculate_clause_outputs_predict(encoded_X_test, ith_sample)
            ).astype(np.int32)

            if clip_class_sum:
                class_sum = np.clip(class_sum, -self.T, self.T)
            class_sums.append(class_sum)
        return class_sums

    def transform(self, X):
        encoded_X = self.clause_banks[0].prepare_X(X)
        transformed_X = np.empty((X.shape[0], len(self.weight_banks), self.number_of_clauses), dtype=np.uint32)
        for e in range(X.shape[0]):
            for i in self.weight_banks.classes():
                transformed_X[e, i, :] = self.clause_banks[i].calculate_clause_outputs_predict(encoded_X, e)
        return transformed_X.reshape((X.shape[0], len(self.weight_banks) * self.number_of_clauses))

    def transform_patchwise(self, X):
        encoded_X = self.clause_banks[0].prepare_X(X)

        transformed_X = np.empty(
            (X.shape[0], len(self.weight_banks), self.number_of_clauses * self.clause_banks[0].number_of_patches),
            dtype=np.uint32)
        for e in range(X.shape[0]):
            for i in self.weight_banks.classes():
                transformed_X[e, i, :] = self.clause_banks[i].calculate_clause_outputs_patchwise(encoded_X, e)
        return transformed_X.reshape(
            (X.shape[0], len(self.weight_banks) * self.number_of_clauses, self.clause_banks[0].number_of_patches))

    def literal_clause_frequency(self):
        clause_active = np.ones(self.number_of_clauses, dtype=np.uint32)
        literal_frequency = np.zeros(self.clause_banks[0].number_of_literals, dtype=np.uint32)
        for i in self.weight_banks.classes():
            literal_frequency += self.clause_banks[i].calculate_literal_clause_frequency(clause_active)
        return literal_frequency

    def literal_importance(self, the_class, negated_features=False, negative_polarity=False):
        literal_frequency = np.zeros(self.clause_banks[0].number_of_literals, dtype=np.uint32)
        if negated_features:
            if negative_polarity:
                literal_frequency[self.clause_banks[the_class].number_of_literals // 2:] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.negative_clauses)[self.clause_banks[the_class].number_of_literals // 2:]
            else:
                literal_frequency[self.clause_banks[the_class].number_of_literals // 2:] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.positive_clauses)[self.clause_banks[the_class].number_of_literals // 2:]
        else:
            if negative_polarity:
                literal_frequency[:self.clause_banks[the_class].number_of_literals // 2] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.negative_clauses)[:self.clause_banks[the_class].number_of_literals // 2]
            else:
                literal_frequency[:self.clause_banks[the_class].number_of_literals // 2] += self.clause_banks[
                                                                                                the_class].calculate_literal_clause_frequency(
                    self.positive_clauses)[:self.clause_banks[the_class].number_of_literals // 2]

        return literal_frequency

    def clause_precision(self, the_class, polarity, X, Y):
        clause_outputs = self.transform(X).reshape(
            X.shape[0],
            len(self.weight_banks),
            2,
            self.number_of_clauses // 2
        )[:, the_class, polarity, :]

        if polarity == 0:
            true_positive_clause_outputs = clause_outputs[Y == the_class].sum(axis=0)
            false_positive_clause_outputs = clause_outputs[Y != the_class].sum(axis=0)
        else:
            true_positive_clause_outputs = clause_outputs[Y != the_class].sum(axis=0)
            false_positive_clause_outputs = clause_outputs[Y == the_class].sum(axis=0)
        return np.where(
            true_positive_clause_outputs + false_positive_clause_outputs == 0,
            0,
            true_positive_clause_outputs / (true_positive_clause_outputs + false_positive_clause_outputs)
        )

    def clause_recall(self, the_class, polarity, X, Y):
        clause_outputs = self.transform(X).reshape(
            X.shape[0],
            len(self.weight_banks),
            2,
            self.number_of_clauses // 2
        )[:, the_class, polarity, :]

        if polarity == 0:
            return clause_outputs[Y == the_class].sum(axis=0) / Y[Y == the_class].shape[0]
        else:
            return clause_outputs[Y != the_class].sum(axis=0) / Y[Y != the_class].shape[0]

    def get_weight(self, the_class, polarity, clause):
        polarized_clause = self._get_polarized_clause_index(clause, polarity)
        return self.weight_banks[the_class].get_weights()[polarized_clause]

    def set_weight(self, the_class, polarity, clause, weight):
        polarized_clause = self._get_polarized_clause_index(clause, polarity)
        self.weight_banks[the_class].get_weights()[polarized_clause] = weight

    def get_ta_action(self, clause, ta, the_class=0, polarity=0):
        return self.clause_banks[the_class].get_ta_action(
            self._get_polarized_clause_index(clause, polarity), ta)

    def get_ta_state(self, clause, ta, the_class=0, polarity=0):
        return self.clause_banks[the_class].get_ta_state(
            self._get_polarized_clause_index(clause, polarity), ta)

    def set_ta_state(self, clause, ta, state, the_class=0, polarity=0):
        self.clause_banks[the_class].set_ta_state(
            self._get_polarized_clause_index(clause, polarity), ta, state)

    def number_of_include_actions(self, the_class, clause):
        return self.clause_banks[the_class].number_of_include_actions(clause)

    def number_of_exclude_actions(self, the_class, clause):
        return self.clause_banks[the_class].number_of_exclude_actions(clause)

    def number_of_unallocated_literals(self, the_class, clause):
        return self.clause_banks[the_class].number_of_unallocated_literals(clause)

    def _get_polarized_clause_index(self, clause, polarity):
        return clause if polarity == 0 else self.number_of_clauses // 2 + clause

    def number_of_absorbed_include_actions(self, the_class, clause):
        return self.clause_banks[the_class].number_of_absorbed_include_actions(clause)

    def save_clauses_txt(self, file_path: str = "clauses.txt"):
        with open(file_path, "w") as f:
            for class_idx in range(self.number_of_classes):
                clause_literals = self.clause_banks[class_idx].get_literals()
                for clause_idx, clause in enumerate(clause_literals):
                    included = [i for i, val in enumerate(clause) if val == 1]
                    f.write(f"Class {class_idx} - Clause {clause_idx}: {included}\n")

    def __getstate__(self):
        state = self.__dict__.copy()
        # Ensure all clause banks are synchronized before pickling
        if hasattr(self, 'clause_banks'):
            for bank in self.clause_banks:
                if hasattr(bank, 'device') and bank.device is not None:
                    bank.device.synchronize_clause_bank()
        return state
