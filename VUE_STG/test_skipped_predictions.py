import tempfile
import unittest
from pathlib import Path

import pandas as pd

from evaluate import SpatioTemporalEvaluator, summarize_and_save_eval_simple


class SkippedPredictionsTest(unittest.TestCase):
    def test_no_matching_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            boxes = root / "boxes.csv"
            header = "query_id,time_ms,x0,y0,x1,y1\n"
            boxes.write_text(header + "q,0,0,0,1,1\n", encoding="utf-8")
            evaluator = SpatioTemporalEvaluator()
            evaluator.query_info_dict = {"q": {"video_id": "v"}}
            evaluator.video_info_dict = {"v": {"video_duration": 10}}
            evaluator.load_gt_tubes(str(boxes))
            matched = evaluator.evaluate_pred_file(str(boxes))

            for rows in ("", "other,0,0,0,1,1\n"):
                boxes.write_text(header + rows, encoding="utf-8")
                with self.subTest(rows=rows):
                    skipped = evaluator.evaluate_pred_file(str(boxes), ignore_missing_pred=True)
                    self.assertTrue(skipped.empty)
                    self.assertEqual(list(skipped.columns), list(matched.columns))
                    path = summarize_and_save_eval_simple(skipped, str(root))
                    summary = pd.read_csv(path)
                    self.assertTrue(summary["t_IoU"].isna().all())

                    counted = evaluator.evaluate_pred_file(str(boxes))
                    self.assertEqual(list(counted["t_IoU"]), [0.0])
