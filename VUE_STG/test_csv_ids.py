import tempfile
import unittest
from pathlib import Path

from evaluate import SpatioTemporalEvaluator


class CsvIdTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.box_header = "query_id,time_ms,x0,y0,x1,y1\n"

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def evaluate(self, videos, queries, gt, pred):
        evaluator = SpatioTemporalEvaluator()
        evaluator.load_video_info(self.write("videos.csv", "video_id,video_duration\n" + videos))
        evaluator.load_query_info(self.write("queries.csv", "query_id,video_id\n" + queries))
        evaluator.load_gt_tubes(self.write("gt.csv", self.box_header + gt))
        return evaluator.evaluate_pred_file(
            self.write("pred.csv", self.box_header + pred), grouped=False
        ).set_index("query_id")

    def test_keep_distinct_ids_with_leading_zeros(self):
        boxes = "01,0,0,0,1,1\n1,1000,0,0,1,1\n"
        scores = self.evaluate("09,10\n9,20\n", "01,09\n1,9\n", boxes, boxes)
        self.assertEqual(scores["video_length"].to_dict(), {"01": 10, "1": 20})
        self.assertEqual(scores["gt_length"].tolist(), [1, 1])

    def test_numeric_only_prediction_subset_matches_mixed_query_ids(self):
        first = "123,0,0,0,1,1\n"
        scores = self.evaluate("v,10\n", "123,v\nx,v\n", first + "x,0,0,0,1,1\n", first)
        self.assertEqual(scores.loc["123", "t_IoU"], 1.0)
        self.assertEqual(scores.loc["x", "t_IoU"], 0.0)
