"""Exercise both plotting paths with enough models to exhaust the palette."""
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np

from VUE_TR import qa_eval as v1
from VUE_TR_V2 import qa_eval as v2


class PlotColorsTest(unittest.TestCase):
    def test_model_colors_match_across_plots(self):
        for module in (v1, v2):
            for size in (19, 32):
                with self.subTest(module=module.__name__, size=size):
                    rates = {f"model-{i}": np.linspace(1, 0, 101) for i in range(size)}
                    scores = {key: np.array([30, 40, 50]) for key in reversed(rates)}
                    plots = []

                    def capture(*args, **kwargs):
                        plots.append([line.get_color() for line in module.plt.gca().lines])

                    with patch.object(module.plt, "savefig", side_effect=capture):
                        module.draw_plot(rates, "overall", "Recall", ".")
                        module.radar_plot(["A", "B", "C"], rates, scores, "Recall", ".")
                    self.assertEqual(plots[0][18], "indigo")
                    self.assertEqual(plots[-1], plots[0][::-1])
                    self.assertEqual(len(plots[-1]), size)
