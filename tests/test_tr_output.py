import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from VUE_TR import qa_eval
from VUE_TR_V2 import qa_eval as qa_eval_v2


class EvaluationOutputTest(unittest.TestCase):
    def test_first_plot_creates_nested_output(self):
        for evaluator in (qa_eval, qa_eval_v2):
            with self.subTest(evaluator=evaluator.__name__), TemporaryDirectory() as tmp:
                output = Path(tmp) / "run" / "reports"
                with patch.object(evaluator.plt, "savefig") as save:
                    evaluator.draw_plot({"model": np.zeros(101)}, "short", "IoU", output)
                path = Path(save.call_args.args[0])
                self.assertEqual(path.parent, output / "duration_category")
                self.assertTrue(path.parent.is_dir())

    def test_attribute_table_uses_output_directory_and_keeps_precision(self):
        for evaluator, expected in ((qa_eval, "12.5%"), (qa_eval_v2, "12.50%")):
            with self.subTest(evaluator=evaluator.__name__), TemporaryDirectory() as tmp:
                values = {"model": [0.125]}
                evaluator.print_attribute_result(values, values, values, ["overall"], tmp)
                with (Path(tmp) / "results_table.csv").open(newline="") as csv_file:
                    rows = list(csv.reader(csv_file))
                self.assertEqual(rows[1], ["overall", "model", expected, expected, expected])
