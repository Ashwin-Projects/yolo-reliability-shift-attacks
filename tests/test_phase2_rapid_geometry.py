import math
import unittest

import numpy as np
import cv2
import torch

from phase2_feasibility import evaluate, _ious
from phase2_rapid_geometry import scoring_predictions, comparison_rows


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.roi = np.ones((20, 24), dtype=np.uint8)

    def convert(self, rows):
        return scoring_predictions(rows, sample_id=1, width=24, height=20, roi=self.roi)

    def one(self, box):
        return self.convert(torch.tensor([[*box, 0.5]], dtype=torch.float64))[0]

    def test_angles_and_enclosures(self):
        expected = {
            0: [[6, 8], [14, 8], [14, 12], [6, 12]],
            90: [[12, 6], [12, 14], [8, 14], [8, 6]],
            180: [[14, 12], [6, 12], [6, 8], [14, 8]],
            -37.5: [[5.609063781, 10.848339035], [11.955890503, 5.978247603],
                    [14.390936219, 9.151660965], [8.044109497, 14.021752397]],
            37.5: [[8.044109497, 5.978247603], [14.390936219, 10.848339035],
                   [11.955890503, 14.021752397], [5.609063781, 9.151660965]],
        }
        for angle, corners in expected.items():
            with self.subTest(angle=angle):
                record = self.one([10, 10, 8, 4, angle])
                # Reference oblique vertices are rounded to nine decimal places.
                np.testing.assert_allclose(record["corners"], corners, atol=1e-9, rtol=0)
                left, top = np.min(corners, axis=0)
                right, bottom = np.max(corners, axis=0)
                np.testing.assert_allclose(record["bbox"], [left, top, right-left, bottom-top],
                                           atol=2e-9, rtol=0)

    def test_four_image_edges(self):
        for center, box in [((1, 10), [0, 8, 5, 4]), ((23, 10), [19, 8, 5, 4]),
                            ((12, 1), [8, 0, 8, 3]), ((12, 19), [8, 17, 8, 3])]:
            with self.subTest(center=center):
                self.assertEqual(self.one([*center, 8, 4, 0])["bbox"], box)

    def test_independent_opencv_vertices_and_common_iou(self):
        target = np.array([[5, 5], [14, 5], [14, 14], [5, 14]], np.float32)
        for degrees in (0, 45, 90, -28, 123):
            record = self.one([6, 7, 11, 4, degrees])
            vertices = cv2.boxPoints(((6, 7), (11, 4), degrees))
            np.testing.assert_allclose(record["corners"], np.roll(vertices, -1, axis=0), atol=2e-6)
            left, top = np.maximum(vertices.min(axis=0), [0, 0])
            right, bottom = np.minimum(vertices.max(axis=0), [24, 20])
            rect = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32)
            intersection, _ = cv2.intersectConvexConvex(rect, target)
            reference = intersection / (cv2.contourArea(rect) + cv2.contourArea(target) - intersection)
            self.assertAlmostEqual(_ious(record["bbox"], [[5, 5, 9, 9]])[0], reference, places=6)

    def test_cap_before_roi_and_zero_area(self):
        outside = self.one([-10, 8, 2, 4, 20])
        inside = self.one([10, 8, 2, 4, 20])
        rows = list(comparison_rows([outside, dict(inside, roi_valid=False)] + [inside]*299))
        self.assertEqual([r["exclusion"] for r in (rows[0], rows[1], rows[299], rows[300])],
                         ["outside_image", "outside_roi", None, "over_cap"])

    def test_enclose_then_clip(self):
        side = math.sqrt(8)
        record = self.one([-1, 5, side, side, 45])
        # Diamond vertices (-1,3), (1,5), (-1,7), (-3,5). The x=0
        # intersections are (0,4) and (0,6), so polygon-first gives [0,4,1,2].
        np.testing.assert_allclose(record["bbox"], [0, 3, 1, 4], atol=1e-14, rtol=0)
        self.assertFalse(np.allclose(record["bbox"], [0, 4, 1, 2]))
        self.assertTrue(record["roi_valid"])  # clipped midpoint inside, native center outside

    def test_roi_uses_one_pixel_at_clipped_midpoint(self):
        self.roi[:] = 0
        self.roi[8:12, 10:14] = 7
        cases = [
            ((12, 10, 2, 2), True), ((4, 4, 2, 2), False),  # entirely in/out
            ((9, 10, 2, 2), False),  # touches left boundary from outside
            ((10, 10, 4, 2), True), ((9.99, 10, 4, 2), False),  # crosses left
            ((12, 10, 20, 16), True),  # most of the area outside
            ((13.99, 10, 2, 2), True), ((14, 10, 2, 2), False),
            ((12, 7.99, 2, 2), False), ((12, 8, 2, 2), True),
        ]
        for box, expected in cases:
            with self.subTest(box=box):
                self.assertEqual(self.one([*box, 0])["roi_valid"], expected)

    def test_order_scores_native_rows_and_scorer(self):
        self.roi[:, :3] = 0
        rows = torch.tensor([[10, 10, 4, 2, -37.5, 0.001], [10, 10, 4, 2, 90, 0.25],
                             [1, 1, 1, 1, 0, 0.9]], dtype=torch.float64)
        original = rows.clone()
        records = self.convert(rows)
        self.assertEqual([r["rotated_bbox"] + [r["score"]] for r in records], rows.tolist())
        self.assertTrue(torch.equal(rows, original))
        gt = dict(bbox=[9, 8, 2, 4], radius=0.1)
        valid = [r for r in records if r["roi_valid"]]
        self.assertEqual(len(valid), 2)
        overall, _ = evaluate([dict(sample_id=1, gts=[gt])], valid, 0.5)
        self.assertEqual((overall["n_tp"], overall["n_fp"], overall["n_fp_ap"]), (1, 0, 1))

    def test_empty_and_invalid(self):
        self.assertEqual(self.convert(torch.empty(0, 6)), [])
        for row in [[0, 0, 0, 5, 0, 1], [0, 0, 3, -1, 0, 1], [0, 1, 1, 1, math.nan, 1],
                    [0, math.inf, 1, 2, 0, 1], [0, 0, 1, 2, 0, 1.1]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.convert(torch.tensor([row], dtype=torch.float64))
        with self.assertRaises(ValueError):
            self.convert(torch.empty(0, 5))
        self.roi = self.roi.T
        with self.assertRaises(ValueError):
            self.convert(torch.empty(0, 6))
