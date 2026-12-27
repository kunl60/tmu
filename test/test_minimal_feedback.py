import itertools
import unittest

import numpy as np

from tmu.models.classification.vanilla_classifier import TMClassifier

N_CLAUSES, N_FEATURES, STATE_BITS = 12, 20, 8  # 40 literals: two chunks, the last one partly used
INCLUDE = 1 << (STATE_BITS - 1)


def make_bank(rng, lengths):
    """A bank with s=1 (deterministic updates), and one sample on which most clauses fire."""
    X = rng.integers(0, 2, size=(1, N_FEATURES)).astype(np.uint32)
    bank = _bank_from_model(X, int(rng.integers(1, 2 ** 31)))
    x = np.concatenate([X[0], 1 - X[0]])
    true_literals, false_literals = np.flatnonzero(x), np.flatnonzero(1 - x)
    states = rng.integers(1, INCLUDE - 1, size=(N_CLAUSES, 2 * N_FEATURES))
    for j, length in enumerate(lengths):
        # Draw from few literals so that clauses overlap, contain each other, or are disjoint
        included = rng.choice(true_literals[:8], size=length, replace=False)
        states[j, included] = INCLUDE + rng.integers(1, 50, size=length)
    states[-1, false_literals[0]] = INCLUDE + 5  # does not fire
    set_states(bank, states)
    return bank, bank.prepare_X(X), x, states


def _bank_from_model(X, seed):
    model = TMClassifier(number_of_clauses=N_CLAUSES, T=10, s=1.0, seed=seed)
    model.init(np.repeat(X, 2, axis=0), np.array([0, 1], dtype=np.uint32))
    return model.clause_banks[0]


def set_states(bank, states):
    raw = np.zeros((N_CLAUSES, bank.number_of_ta_chunks, STATE_BITS), dtype=np.uint32)
    for (j, k), state in np.ndenumerate(states):
        for b in range(STATE_BITS):
            raw[j, k // 32, b] |= np.uint32(((int(state) >> b) & 1) << (k % 32))
    bank.clause_bank[:] = raw.reshape(-1)


def get_states(bank):
    raw = bank.clause_bank.reshape(N_CLAUSES, bank.number_of_ta_chunks, STATE_BITS)
    return np.array([[sum(((int(raw[j, k // 32, b]) >> (k % 32)) & 1) << b for b in range(STATE_BITS))
                      for k in range(2 * N_FEATURES)] for j in range(N_CLAUSES)])


def run(bank, encoded, **options):
    bank.type_i_feedback_minimal(
        update_p=1.0, clause_active=np.ones(N_CLAUSES, dtype=np.int32),
        literal_active=np.full(bank.number_of_ta_chunks, 0xFFFFFFFF, dtype=np.uint32),
        encoded_X=encoded, e=0, **options)
    return get_states(bank)


def possible_references(L, fires, reference):
    firing = [L[j] for j in np.flatnonzero(fires)]
    lengths = sorted({len(c) for c in firing if c})  # empty clauses never form the reference
    if not lengths:
        return [set()]
    if reference == "random_length_union":
        return [set().union(*(c for c in firing if len(c) == n)) for n in lengths]
    shortest = [c for c in firing if len(c) == lengths[0]]
    return [set().union(*shortest)] if reference == "shortest_union" else shortest


def expected(states, x, R, condition, excess_only):
    """Plain Python version of the rule, for s=1."""
    out = states.copy()
    for j in range(len(states)):
        L = set(np.flatnonzero(states[j] >= INCLUDE))
        fires = all(x[k] for k in L)
        O, E = L & R, L - R
        erase = bool(R) and bool(E) and {"overlap": bool(O), "excess": True, "superset": R <= L}[condition]
        if fires and not erase:
            out[j] += np.where(x == 1, 1, -1)
        elif fires and excess_only:
            out[j, list(E)] -= 1
        else:
            out[j] -= 1
    return np.clip(out, 0, 2 ** STATE_BITS - 1)


class MinimalFeedbackTests(unittest.TestCase):

    def test_rule_matches_reference_implementation(self):
        rng = np.random.default_rng(0)
        seen = set()
        for reference, condition, excess_only in itertools.product(
                ["shortest_union", "shortest_single", "random_length_union"],
                ["overlap", "excess", "superset"], [False, True]):
            for trial in range(30):
                lengths = rng.integers(0 if trial % 10 == 0 else 1, 6, size=N_CLAUSES)
                bank, encoded, x, states = make_bank(rng, lengths)
                L = [set(np.flatnonzero(s >= INCLUDE)) for s in states]
                fires = [all(x[k] for k in c) for c in L]
                candidates = [expected(states, x, R, condition, excess_only)
                              for R in possible_references(L, fires, reference)]
                actual = run(bank, encoded, reference=reference, condition=condition, excess_only=excess_only)
                self.assertTrue(any(np.array_equal(actual, c) for c in candidates),
                                (reference, condition, excess_only, trial))
                if trial == 1:
                    seen.add(actual.tobytes())
        self.assertGreater(len(seen), 1)

    def test_empty_clause_does_not_switch_the_rule_off(self):
        rng = np.random.default_rng(6)
        for reference in ("shortest_union", "shortest_single"):
            bank, encoded, x, states = make_bank(rng, [0, 2] + [5] * (N_CLAUSES - 2))
            L = [set(np.flatnonzero(s >= INCLUDE)) for s in states]
            actual = run(bank, encoded, reference=reference, condition="excess")
            np.testing.assert_array_equal(actual, expected(states, x, L[1], "excess", False))
            self.assertGreater(sum(self.erased(states, actual, x)), 0)
            # Only empty clauses fire: no reference, plain Type I
            bank, encoded, x, states = make_bank(rng, [0] * N_CLAUSES)
            actual = run(bank, encoded, reference=reference)
            np.testing.assert_array_equal(actual, expected(states, x, set(), "overlap", False))

    def erased(self, before, after, x):
        """Firing, non-empty clauses whose true included literals went down."""
        result = []
        for j in range(N_CLAUSES):
            L = np.flatnonzero(before[j] >= INCLUDE)
            if len(L) and all(x[L]):
                result.append(after[j, L[0]] < before[j, L[0]])
        return result

    def test_shuffle_keeps_the_number_of_erased_clauses(self):
        rng = np.random.default_rng(1)
        moved = 0
        for _ in range(50):
            bank, encoded, x, states = make_bank(rng, rng.integers(1, 6, size=N_CLAUSES))
            rule = self.erased(states, run(bank, encoded, reference="shortest_union"), x)
            set_states(bank, states)
            shuffled = self.erased(states, run(bank, encoded, reference="shortest_union", shuffle=True), x)
            self.assertEqual(sum(rule), sum(shuffled))
            moved += rule != shuffled
        self.assertGreater(moved, 0)

    def test_no_reference_erases_at_the_given_rate(self):
        rng = np.random.default_rng(2)
        flags = []
        for _ in range(300):
            bank, encoded, x, states = make_bank(rng, rng.integers(1, 6, size=N_CLAUSES))
            flags += self.erased(states, run(bank, encoded, reference="none", random_erase_p=0.3), x)
        self.assertAlmostEqual(np.mean(flags), 0.3, delta=0.04)

    def test_no_reference_without_erasing_is_plain_type_i(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            bank, encoded, x, states = make_bank(rng, rng.integers(0, 6, size=N_CLAUSES))
            minimal = run(bank, encoded, reference="none")
            set_states(bank, states)
            bank.type_i_feedback(
                update_p=1.0, clause_active=np.ones(N_CLAUSES, dtype=np.int32),
                literal_active=np.full(bank.number_of_ta_chunks, 0xFFFFFFFF, dtype=np.uint32),
                encoded_X=encoded, e=0)
            np.testing.assert_array_equal(minimal, get_states(bank))

    def test_erase_rate_and_validation(self):
        X = np.random.default_rng(4).integers(0, 2, size=(300, N_FEATURES)).astype(np.uint32)
        Y = (X[:, 0] ^ X[:, 1]).astype(np.uint32)
        args = dict(number_of_clauses=20, T=20, s=3.0, weighted_clauses=True, seed=5, use_minimal_feedback=True)
        model = TMClassifier(minimal_reference="shortest_union", **args)
        model.fit(X, Y)
        self.assertTrue(0.0 < model.minimal_erase_rate() < 1.0)
        for bad in (dict(minimal_reference="x"), dict(minimal_condition="x"), dict(minimal_random_erase_p=0.5),
                    dict(minimal_reference="none", minimal_excess_only=True),
                    dict(minimal_shuffle=True, minimal_excess_only=True)):
            with self.assertRaises(ValueError):
                TMClassifier(**args, **bad)


if __name__ == "__main__":
    unittest.main()
