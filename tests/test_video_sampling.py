import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class VideoSamplingTests(unittest.TestCase):
    def test_frame_indices_for_both_loaders(self):
        for filename in ("Vidi1.5_9B/vidi/dataset/vid_utils.py", "Vidi_7B/model/vid_utils.py"):
            path = Path(__file__).resolve().parents[1] / filename
            load = runpy.run_path(str(path))["load_video"]
            with patch.dict(load.__globals__, VideoReader=lambda *args, **kwargs: Reader()):
                for fps, interval, expected in [
                    (10, None, list(range(8))),
                    (2, None, [0, 2, 4, 6]),
                    (1, (0.25, 0.35), [1]),
                    (1, (1.95, 2), [7]),
                    (2, (0, 2), [0, 2, 4, 7]),
                ]:
                    with self.subTest(loader=filename, fps=fps, interval=interval):
                        frames = load("sample.mp4", fps=fps, time_range=interval)
                        self.assertEqual([im.getpixel((0, 0))[0] for im in frames], expected)
                for fps, interval in [(0, None), (float("nan"), None), (1, (1, 1)),
                                      (1, (3, 4)), (1, (0, float("nan")))]:
                    with self.subTest(loader=filename, fps=fps, interval=interval):
                        with self.assertRaises(ValueError):
                            load("sample.mp4", fps=fps, time_range=interval)


class Reader:
    def __len__(self):
        return 8

    def get_avg_fps(self):
        return 4.0

    def get_batch(self, indices):
        self.frames = np.asarray(indices, dtype=np.uint8)
        return self

    def asnumpy(self):
        return np.broadcast_to(self.frames[:, None, None, None], (len(self.frames), 1, 1, 3))
