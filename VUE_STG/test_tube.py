import unittest
from io import StringIO

from tube import Tube


class TubeCSVTest(unittest.TestCase):
    def test_interleaved_queries_keep_box_order(self):
        csv = StringIO(
            "query_id,time_ms,extra,x1,y1,x0,y0\n"
            "b,490,1,0.6,0.8,0.1,0.2\n"
            "a,0,2,1.1,0.9,0.5,0.4\n"
            "b,510,3,0.4,0.3,0.7,0.9\n"
            "c,500,4,0.5,0.4,,0.3\n"
            "b,1010,5,1,1,0,0\n"
        )
        tubes = Tube.load_tubes_from_csv(csv, step_ms=500)

        self.assertEqual(list(tubes), ["b", "a"])
        self.assertEqual(
            tubes["b"].slices,
            {
                500: [(0.1, 0.2, 0.6, 0.8), (0.4, 0.3, 0.7, 0.9)],
                1000: [(0.0, 0.0, 1.0, 1.0)],
            },
        )
        self.assertEqual(tubes["a"].slices, {0: [(0.5, 0.4, 1.0, 0.9)]})

    def test_header_only(self):
        csv = StringIO("query_id,time_ms,x0,y0,x1,y1\n")
        self.assertEqual(Tube.load_tubes_from_csv(csv, step_ms=1000), {})
