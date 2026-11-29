from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from phase2_rapid_aggregate import bootstrap_weights, interval, pooled, prepare
from phase2_rapid_robustness import (
    CONDITIONS, ExperimentConfig, FrameSpec, Run, pixel_digest, transform,
)


class SyntheticRunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name)
        self.image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        self.roi = np.full((32, 32), 255, dtype=np.uint8)
        self.frame = FrameSpec(1, "fixture-1", pixel_digest(self.image), pixel_digest(self.roi))
        self.config = ExperimentConfig("test", "fixture", "mock", ("identity", "noise-8"))

    def load(self, frame):
        return self.image, self.roi

    def run_for(self, config=None, frames=None):
        return Run(self.workspace, config or self.config, frames or (self.frame,))

    @staticmethod
    def hit(image):
        return torch.tensor([[12, 12, 4, 4, 0, .8]])

    def test_config_and_manifest_validation(self):
        for changes in (dict(run_id="../full_v1"), dict(seed=True), dict(conditions=("noise-8",)),
                        dict(conditions=("identity", "identity")),
                        dict(conditions=("identity", "unknown"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)
        with self.assertRaises(ValueError):
            self.run_for(frames=(self.frame, self.frame))

    def test_transform_contract_and_seeding(self):
        original = self.image.copy()
        for name in CONDITIONS:
            with self.subTest(condition=name):
                first = transform(self.image, name, "fixture-1", 2026)
                second = transform(self.image, name, "fixture-1", 2026)
                np.testing.assert_array_equal(first, second)
                self.assertEqual(first.shape, self.image.shape)
                self.assertEqual(first.dtype, np.uint8)
                self.assertFalse(np.shares_memory(first, self.image))
        np.testing.assert_array_equal(self.image, original)
        np.testing.assert_array_equal(transform(self.image, "identity", "fixture-1", 2026), original)
        self.assertFalse(np.array_equal(transform(self.image, "noise-8", "fixture-1", 2026),
                                        transform(self.image, "noise-8", "fixture-2", 2026)))
        with self.assertRaises(ValueError):
            transform(self.image.astype(float), "identity", "fixture-1", 2026)

    def test_interruption_and_resume(self):
        run = self.run_for()

        def interrupt(image):
            if np.array_equal(image, self.image):
                return self.hit(image)
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            run.execute(self.load, interrupt)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            run.scoring_records()
        path = run._path("frames", "identity", "1.json")
        before = path.read_bytes()
        record = json.loads(before)["record"]
        self.assertEqual(record["image_digest"], self.frame.image_digest)
        self.assertEqual(record["rows"][0]["bbox"], [10, 10, 4, 4])
        self.assertGreaterEqual(record["elapsed_seconds"], 0)
        self.assertEqual(self.run_for().execute(self.load, self.hit),
                         dict(completed=1, resumed=1, failed=0))
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.run_for(replace(self.config, seed=7))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.run_for(frames=(replace(self.frame, frame_id="changed"),))
        path.write_bytes(before.replace(b'"complete"', b'"damaged"'))
        with self.assertRaisesRegex(ValueError, "Invalid completed result"):
            self.run_for().execute(self.load, self.hit)

    def test_validation_failure_log_and_retry(self):
        run = self.run_for()
        self.assertEqual(run.execute(lambda frame: (self.image ^ 1, self.roi), self.hit)["failed"], 2)
        self.assertEqual(run.execute(self.load, lambda image: torch.zeros(1, 6))["failed"], 2)
        logs = [json.loads(p.read_bytes()) for p in run._path("failures").glob("*/*.json")]
        self.assertCountEqual([r["stage"] for r in logs], ["input", "input", "scoring", "scoring"])
        self.assertTrue(all(r["error_type"] == "ValueError" and r["elapsed_seconds"] >= 0 for r in logs))
        self.assertEqual(run.execute(self.load, self.hit)["completed"], 2)
        self.assertEqual(len(list(run._path("failures").glob("*/*.json"))), 4)

    def test_frozen_scoring_and_paired_resampling(self):
        second = replace(self.frame, sample_id=2, frame_id="fixture-2")
        run = self.run_for(frames=(self.frame, second))
        self.assertEqual(run.execute(self.load, lambda image: self.hit(image)
                                     if np.array_equal(image, self.image)
                                     else torch.empty(0, 6))["completed"], 4)
        frames = [dict(sample_id=i, clip=clip, gts=[dict(bbox=[10, 10, 4, 4], radius=.3)])
                  for i, clip in ((1, "a"), (2, "b"))]
        records = run.scoring_records()
        arrays = []
        for key in self.config.conditions:
            blocks = prepare(frames, records, {}, .3, key)
            events = [(e["score"], e["tp"], clip)
                      for clip, (rows, _, _, _) in enumerate(blocks) for e in rows]
            arrays.append(tuple(np.array([r[i] for r in events], dtype=d)
                                for i, d in enumerate((float, bool, int))))
        clean, modified = arrays
        deltas = [pooled(modified, [1, 1], w)["recall"] - pooled(clean, [1, 1], w)["recall"]
                  for w in bootstrap_weights(2)]
        self.assertEqual(interval(deltas), dict(low=-1., high=-1., finite=1000))
        self.assertEqual(pooled(clean, [1, 1], [1, 1])["ap"], 1)
        self.assertEqual(pooled(modified, [1, 1], [1, 1])["ap"], 0)

    def test_protected_output_namespace(self):
        protected = self.workspace / "results/phase2_rapid/full_v1"
        protected.mkdir(parents=True)
        sentinel = protected / "metrics.json"
        sentinel.write_bytes(b"baseline")
        with self.assertRaisesRegex(ValueError, "protected baseline"):
            Run(protected, self.config, (self.frame,))
        run = self.run_for()
        run.execute(self.load, self.hit)
        self.assertEqual(list(protected.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b"baseline")


if __name__ == "__main__":
    unittest.main()
