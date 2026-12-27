import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "VUE_STG"), *sys.path]):
    from evaluate import SpatioTemporalEvaluator
    from tube import Tube


class TubeDurationTest(unittest.TestCase):
    def test_group_by_occupied_seconds_independent_of_sampling_step(self):
        for step_ms, count, seconds, label in (
            (500, 4, 2, "<3s"),
            (250, 12, 3, "3-10s"),
            (1000, 4, 4, "3-10s"),
            (2000, 5, 10, "10-60s"),
        ):
            with self.subTest(step_ms=step_ms):
                evaluator = SpatioTemporalEvaluator(step_ms=step_ms)
                tube = Tube(step_ms)
                for i in range(count):
                    tube.add_bbox(i * step_ms, (0, 0, 0.5, 0.5))
                # A second box in one slice does not extend the duration.
                tube.add_bbox(0, (0.5, 0.5, 1, 1))
                row = evaluator._evaluate_single("a", tube, tube, video_length=20)
                self.assertEqual(row["gt_length"], seconds)
                grouped = evaluator.add_groups(pd.DataFrame([row]))
                self.assertEqual(grouped.loc[0, "gt_length_group"], label)
