import csv
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from phase2_rapid import RapidAdapter


ROOT = Path(__file__).resolve().parents[1]


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.adapter = RapidAdapter.__new__(RapidAdapter)
        self.adapter.detector = Mock()
        self.image = np.zeros((3, 7, 3), np.uint8)

    def test_empty(self):
        self.adapter.detector.detect_one.return_value = torch.empty(0, 6)
        self.assertEqual(self.adapter.predict(self.image).shape, (0, 6))

    def test_invalid_outputs(self):
        for value in (None, torch.empty(0), torch.zeros(1, 5), torch.zeros(1, 6, dtype=torch.int32)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.adapter.detector.detect_one.return_value = value
                self.adapter.predict(self.image)
        for index, value in [(0, float("inf")), (4, float("nan")), (2, 0), (3, -2),
                             (5, -0.1), (5, 0.0009), (5, 1.01)]:
            row = torch.ones(1, 6)
            row[0, index] = value
            self.adapter.detector.detect_one.return_value = row
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                self.adapter.predict(self.image)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        location = os.environ.get("RAPID_SOURCE_DIR")
        if not location:
            raise unittest.SkipTest("Set RAPID_SOURCE_DIR to run official checkpoint integration")
        cls.source = Path(location)
        cls.adapter = RapidAdapter(cls.source, os.environ.get("RAPID_CHECKPOINT"))

    def test_checkpoint_and_bundled_image(self):
        model = self.adapter.detector.model
        self.assertFalse(model.training)
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        image = cv2.imread(str(self.source / "images/exhibition.jpg"))
        rows = self.adapter.predict(image)
        self.assertEqual(rows.shape[1], 6)
        self.assertTrue(torch.isfinite(rows).all())
        self.assertTrue((rows[:, 2:4] > 0).all())
        self.assertTrue(((rows[:, 5] >= 0.001) & (rows[:, 5] <= 1)).all())
        self.assertTrue((rows[:, 5] < 0.25).any())
        print(f"Bundled image: {len(rows)} detections")

    def test_checkpoint_mismatch(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            RapidAdapter(self.source, Path(__file__))

    def test_original_coordinates_color_angle_and_floor(self):
        # Width 512 scales by two. Height 200 becomes 400 with 312 px top padding.
        image = np.full((200, 512, 3), (10, 20, 30), np.uint8)
        def forward(tensor):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(tensor.shape, (1, 3, 1024, 1024))
            torch.testing.assert_close(tensor[0, :, 312, 0], torch.tensor([30, 20, 10]) / 255)
            self.assertEqual(torch.count_nonzero(tensor[:, :, :312]), 0)
            return torch.tensor([[[200, 412, 40, 60, -37.5, 0.001],
                                  [400, 512, 20, 30, 45, 0.0009]]])
        with patch.object(self.adapter.detector.model, "forward", forward):
            rows = self.adapter.predict(image)
        torch.testing.assert_close(rows, torch.tensor([[100, 50, 20, 30, -37.5, 0.001]]))

    @unittest.skipUnless(os.environ.get("RAPID_TEST_ONE_FRAME") == "1",
                         "Explicit opt-in to one frozen WEPDTOF frame")
    def test_first_frozen_frame(self):
        with (ROOT / "results/phase2/selected_frames.csv").open(newline="") as stream:
            frames = list(csv.DictReader(stream))
        self.assertEqual(len(frames), 200)
        frame = frames[0]
        data = ROOT / "data/WEPDTOF"
        path = data / frame["file_name"]
        annotation = data / "annotations" / (frame["clip"] + ".json")
        if not path.exists() or not annotation.exists():
            self.skipTest("Frozen image or clip annotation is unavailable")
        images = json.loads(annotation.read_bytes())["images"]
        self.assertTrue(any(im["id"] == frame["image_id"] and im["file_name"] == path.name
                            for im in images))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), frame["image_sha256"])
        image = cv2.imread(str(path))
        self.assertEqual(image.shape[:2], (int(frame["height"]), int(frame["width"])))
        rows = self.adapter.predict(image)
        print(f'Frozen sample {frame["sample_id"]} ({frame["image_id"]}): {len(rows)} detections')
