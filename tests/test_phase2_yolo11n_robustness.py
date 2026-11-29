import unittest

import numpy as np

from phase2_rapid_geometry import comparison_rows
from phase2_yolo11n_robustness import check_rows, upright_rows


class YoloRobustnessIntegrationTests(unittest.TestCase):
    def test_native_yolo_geometry_and_archive_identity(self):
        roi = np.ones((16, 16), dtype=np.uint8)
        roi[:, :5] = 0
        boxes = np.array([[0, 0, 4, 4], [5, 4, 15, 14], [0, 0, 2, 2]], dtype=float)
        scores = np.array([.9, .8, .0005])
        rows = list(comparison_rows(upright_rows((boxes, scores), sample_id=1,
                                                 width=16, height=16, roi=roi)))
        self.assertEqual([r["bbox"] for r in rows], [[0, 0, 4, 4], [5, 4, 10, 10]])
        self.assertEqual([r["exclusion"] for r in rows], ["outside_roi", None])
        check_rows(rows, rows)
        with self.assertRaisesRegex(ValueError, "Identity disagreement"):
            check_rows(rows, [dict(rows[0], rank=2), rows[1]])
        with self.assertRaisesRegex(ValueError, "Invalid native"):
            list(upright_rows((boxes + 100, scores), sample_id=1, width=16, height=16, roi=roi))
