import runpy
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np


@unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
class AudioTimeRangeTest(unittest.TestCase):
    def test_millisecond_offsets_and_short_intervals(self):
        samples = np.arange(16000, dtype=np.int16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            with wave.open(str(path), "wb") as file:
                file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                file.writeframes(samples.astype("<i2").tobytes())

            for filename in ("Vidi1.5_9B/vidi/dataset/vid_utils.py", "Vidi_7B/model/vid_utils.py"):
                load = runpy.run_path(str(Path(__file__).resolve().parents[1] / filename))["load_audio"]
                for start, end in [(123, 127), (235, 337), (0, 250)]:
                    with self.subTest(loader=filename, start=start, end=end):
                        actual = load(str(path), time_range=(start / 1000, end / 1000))
                        expected = samples[start * 16:end * 16].astype(np.float32) / 32768
                        np.testing.assert_array_equal(actual, expected)
