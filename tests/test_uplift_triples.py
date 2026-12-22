import unittest

from retail_causal_ml_lab.causal import TLearner
from retail_causal_ml_lab.data import PanelConfig, generate_panel, split_rows
from retail_causal_ml_lab.uplift_triples import (UpliftTriple,
                                                 evaluate_triples,
                                                 make_triples, oracle_check)


def fixture():
    rows = generate_panel(PanelConfig(n_stores=30, n_weeks=26))
    train, _calib, test = split_rows(rows)
    return train, test


class MakeTriplesTests(unittest.TestCase):
    def test_triples_respect_min_gap_and_direction(self):
        _train, test = fixture()
        triples = make_triples(test, min_gap=250.0, max_triples=200)
        self.assertTrue(triples)
        for triple in triples:
            self.assertGreaterEqual(triple.true_gap, 250.0)
            self.assertGreater(test[triple.higher].tau_true,
                               test[triple.lower].tau_true)

    def test_triples_deterministic(self):
        _train, test = fixture()
        self.assertEqual(make_triples(test, max_triples=100),
                         make_triples(test, max_triples=100))

    def test_triple_validation(self):
        with self.assertRaises(ValueError):
            UpliftTriple(1, 1, 100.0)
        with self.assertRaises(ValueError):
            UpliftTriple(1, 2, 0.0)


class EvaluateTriplesTests(unittest.TestCase):
    def test_oracle_truth_one_reversed_zero(self):
        _train, test = fixture()
        triples = make_triples(test, max_triples=200)
        report = oracle_check(test, triples)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["truth_accuracy"], 1.0)
        self.assertEqual(report["reversed_accuracy"], 0.0)

    def test_constant_predictor_is_all_ties(self):
        _train, test = fixture()
        triples = make_triples(test, max_triples=100)
        report = evaluate_triples(test, [0.0] * len(test), triples)
        self.assertEqual(report["triple_accuracy"], 0.5)
        self.assertEqual(report["ties"], len(triples))

    def test_tlearner_beats_chance_with_slices(self):
        train, test = fixture()
        triples = make_triples(test, min_gap=250.0, max_triples=500)
        learner = TLearner(n_estimators=40).fit(train)
        report = evaluate_triples(test, learner.predict_tau(test), triples)
        self.assertGreater(report["triple_accuracy"], 0.65)
        self.assertGreater(report["gap_weighted_accuracy"],
                           report["triple_accuracy"])
        self.assertIn("value>premium", report["segment_slices"])
        self.assertGreater(
            report["segment_slices"]["value>premium"]["accuracy"], 0.8)
        self.assertIn("SYNTHETIC", report["label"])

    def test_misaligned_tau_rejected(self):
        _train, test = fixture()
        with self.assertRaises(ValueError):
            evaluate_triples(test, [0.0], make_triples(test, max_triples=5))


if __name__ == "__main__":
    unittest.main()
