import unittest

import numpy as np

from mobility_risk.objects import Instance
from scripts.evaluate_nyu import compare_decision, match_chairs


class NYUEvaluationTests(unittest.TestCase):
    def test_duplicate_predictions_cannot_match_the_same_reference(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[1:4, 1:4] = True
        other = np.roll(mask, 4, axis=1)
        predictions = [Instance(mask, "chair", 0.8), Instance(mask, "chair", 0.7)]
        matches = match_chairs({1: mask, 2: other}, predictions)
        self.assertEqual(set(matches), {1})
        self.assertEqual(matches[1][1], 1.0)

    def test_missing_reference_and_inconclusive_prediction_are_counted_separately(self):
        self.assertEqual(compare_decision(None, "possivel_obstaculo", True), "referencia_indeterminada")
        self.assertEqual(compare_decision(True, "inconclusivo", False), "inconclusivo_com_alvo")
        self.assertEqual(compare_decision(False, "inconclusivo", False), "inconclusivo_sem_alvo")
        self.assertEqual(compare_decision(True, "sem_indicio_pela_regra", False), "falso_negativo")
