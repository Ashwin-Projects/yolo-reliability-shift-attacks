from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from phase2_rapid_robustness import CONDITIONS, Run, pixel_digest
from phase2_rapid_robustness_analysis import (
    FrameInputs, analyze, check_identity, frozen_plan, write_analysis,
)
from phase2_rapid_run import load_frames
from phase2_rapid_robustness import digest


class FrozenIntegrationTests(unittest.TestCase):
    def test_manifest_only_run_plans(self):
        manifest = load_frames()
        with patch("phase2_rapid_robustness_analysis.load_frames", return_value=manifest):
            for stage, count, conditions in (
                    ("readiness", 1, ("identity",)),
                    ("pilot", 16, tuple(CONDITIONS)),
                    ("full", 200, tuple(CONDITIONS))):
                config, frames = frozen_plan(stage, stage)
                self.assertEqual(frames, manifest[:count])
                self.assertEqual(config.conditions, conditions)
                self.assertEqual(config.seed, 2026)
        self.assertEqual(manifest[0]["image_id"], "call_center_000017")

    def test_verified_inputs_identity_and_analysis(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.arange(48 * 48 * 3, dtype=np.uint8).reshape(48, 48, 3)
            roi = np.full(image.shape[:2], 255, dtype=np.uint8)
            roi[40:, :] = 0

            def save(name, content):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(content)
                return digest(content)

            hashes, frames = {}, []
            for i, clip in enumerate(("a", "b"), 1):
                name = f"{clip}.png"
                image_hash = save(name, cv2.imencode(".png", image)[1].tobytes())
                roi_path, annotation = f"ROI_maps/{clip}.png", f"annotations/{clip}.json"
                hashes[roi_path] = save(roi_path, cv2.imencode(".png", roi)[1].tobytes())
                hashes[annotation] = save(annotation, b"{}")
                frames.append(dict(sample_id=i, image_id=f"fixture-{clip}", clip=clip, scene="scene",
                                   file_name=name, image_sha256=image_hash, width=48, height=48,
                                   gts=[dict(bbox=[20, 20, 8, 8], rotated_bbox=[24, 24, 8, 8, 0],
                                             radius=0)]))
            circles = {"a": dict(cx=24., cy=24., r=24.)}
            inputs = FrameInputs(frames, hashes, root)
            specs = tuple(inputs.specs())
            self.assertEqual(specs[0].image_digest, pixel_digest(image))
            with patch("phase2_rapid_robustness_analysis.load_frames",
                       return_value=[dict(frames[0], image_id="call_center_000017")]):
                config, _ = frozen_plan("pilot", "fixture")
            config = replace(config, conditions=("identity", "noise-8"))
            provenance = inputs.provenance(circles)
            run = Run(root, config, specs, provenance=provenance)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                analyze(run, frames, circles)

            def mock_detector(pixels):
                rows = [[24, 42, 3, 3, 11., .9]]
                if np.array_equal(pixels, image):
                    rows.append([24, 24, 8, 8, -12., .8])
                return torch.tensor(rows)

            self.assertEqual(run.execute(inputs.load, mock_detector)["completed"], 4)
            self.assertEqual(Run(root, config, specs, provenance=provenance).execute(
                inputs.load, mock_detector)["resumed"], 4)
            records = run.scoring_records()
            native = records[0]["models"]["identity"]
            check_identity(native[::-1], native)
            with self.assertRaisesRegex(ValueError, "native predictions"):
                check_identity([dict(native[0], rotated_bbox=[24, 42, 3, 3, 12]), native[1]], native)
            self.assertEqual(native[0]["exclusion"], "outside_roi")
            self.assertEqual(native[1]["rotated_bbox"][4], -12.)
            result = write_analysis(run, frames, circles)
            overall = [r for r in result["comparisons"] if r["group"] == "overall" and r["iou"] == .3]
            by_metric = {r["metric"]: r for r in overall}
            recall = by_metric["recall"]
            self.assertEqual((recall["delta_pp"], recall["relative_pct"]), (-100., -100.))
            self.assertEqual(recall["ci_pp"], dict(low=-100., high=-100., finite=1000))
            self.assertIsNone(by_metric["precision"]["delta_pp"])
            self.assertEqual(by_metric["AP30"]["delta_pp"], -100.)
            radial = [r for r in result["metrics"] if r["group"] == "circle_radius"]
            self.assertTrue(radial and all(r["frames"] == 1 for r in radial))
            self.assertTrue(any(r["n_gt"] == 0 and r["recall"] is None for r in radial))
            self.assertEqual(write_analysis(run, frames, circles), result)
            for name in ("statistics.json", "comparisons.csv", "recall.svg"):
                self.assertGreater(run._path("analysis_v1", name).stat().st_size, 0)
            with self.assertRaisesRegex(ValueError, "Scoring metadata differs"):
                analyze(run, frames[::-1], circles)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                Run(root, config, specs, provenance=inputs.provenance({}))
            (root / "ROI_maps/a.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                inputs.load(specs[0])
