import unittest

from VUE_TR import qa_eval
from VUE_TR_V2 import qa_eval as qa_eval_v2


class TemporalMetricsTest(unittest.TestCase):
    def test_overlapping_predictions_count_shared_time_once(self):
        for evaluator in (qa_eval, qa_eval_v2):
            with self.subTest(evaluator=evaluator.__name__):
                rows = [{"gt": [[0, 10]], "answer": [[0, 7], [3, 9]]}]
                precision, recall = evaluator.compute_precision_recall(rows, avg=False)
                self.assertAlmostEqual(precision[0], 1.0)
                self.assertAlmostEqual(recall[0], 0.9)

    def test_out_of_order_and_duplicate_spans(self):
        for evaluator in (qa_eval, qa_eval_v2):
            with self.subTest(evaluator=evaluator.__name__):
                rows = [{"gt": [[8, 10], [0, 4]], "answer": [[3, 9], [0, 3], [0, 3]]}]
                precision, recall = evaluator.compute_precision_recall(rows, avg=False)
                self.assertAlmostEqual(precision[0], 5 / 9)
                self.assertAlmostEqual(recall[0], 5 / 6)
