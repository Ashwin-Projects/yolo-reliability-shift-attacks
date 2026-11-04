"""Synthetic checks for the descriptive circle-radius normalisation (phase2_circle.py)."""
import math
import unittest

import cv2
import numpy as np

import phase2_circle as pc


def disk(h, w, cx, cy, r):
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (cx, cy), r, 1, -1)
    return m


class TestFitCircle(unittest.TestCase):
    def test_full_disk(self):
        c = pc.fit_circle(disk(720, 960, 470, 365, 330))
        self.assertEqual(c["method"], "robust_fit")
        self.assertAlmostEqual(c["cx"], 470, delta=1.5)
        self.assertAlmostEqual(c["cy"], 365, delta=1.5)
        self.assertAlmostEqual(c["r"], 330, delta=1.5)

    def test_disk_cropped_top_and_bottom(self):
        # radius larger than half the height: only the left/right arcs are visible
        c = pc.fit_circle(disk(1080, 1920, 960, 540, 700))
        self.assertEqual(c["method"], "robust_fit")
        self.assertAlmostEqual(c["r"], 700, delta=2)
        self.assertAlmostEqual(c["cy"], 540, delta=2)

    def test_overlay_bar_is_trimmed(self):
        m = disk(720, 960, 480, 360, 300)
        m[600:640, 100:860] = 1  # text bar crossing the rim
        c = pc.fit_circle(m)
        self.assertEqual(c["method"], "robust_fit")
        self.assertAlmostEqual(c["r"], 300, delta=2)
        self.assertLess(c["inlier_frac"], 1.0)

    def test_no_rim_visible(self):
        c = pc.fit_circle(np.ones((100, 100), np.uint8))
        self.assertEqual(c["method"], "none")
        self.assertTrue(math.isnan(c["r"]))

    def test_circle_radius(self):
        circle = dict(cx=100.0, cy=50.0, r=40.0)
        self.assertAlmostEqual(pc.circle_radius(100, 50, circle), 0.0)
        self.assertAlmostEqual(pc.circle_radius(124, 82, circle), 1.0)  # 3-4-5 triangle, distance 40


if __name__ == "__main__":
    unittest.main()
