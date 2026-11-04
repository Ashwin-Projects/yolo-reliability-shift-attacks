"""Hand-checked geometry, sampling and scoring cases; no dataset/model needed."""
import importlib.util
import math
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

if importlib.util.find_spec("phase2_feasibility"):
    import phase2_feasibility as p
else:
    p = None


class TestStageExists(unittest.TestCase):
    def test_stage_module_exists(self):
        self.assertIsNotNone(p, "Phase 2 evaluation module has not been implemented")


@unittest.skipIf(p is None, "Stage not implemented yet")
class TestDataset(unittest.TestCase):
    def test_loader_applies_roi_and_preserves_rotated_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ['annotations', 'ROI_maps', 'frames/a']:
                (root / d).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / 'frames/a/a_000001.jpg'), np.zeros((20, 20, 3), np.uint8))
            mask = np.zeros((20, 20), np.uint8)
            mask[:, 10:] = 255
            cv2.imwrite(str(root / 'ROI_maps/a.png'), mask)
            data = dict(images=[dict(id='a_000001', file_name='a_000001.jpg', width=20, height=20)],
                        annotations=[dict(image_id='a_000001', category_id=1, iscrowd=0, bbox=b)
                                     for b in [[15, 10, 4, 8, 0], [3, 10, 4, 8, 0]]],
                        categories=[dict(id=1, name='person')])
            (root / 'annotations/a.json').write_text(json.dumps(data))
            frames, inputs = p.load_dataset(root)
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0]['n_ignored_roi_gt'], 1)
            self.assertEqual(frames[0]['gts'][0]['rotated_bbox'], [15, 10, 4, 8, 0])
            self.assertEqual(frames[0]['gts'][0]['bbox'], [13, 6, 4, 8])
            self.assertEqual(len(inputs['input_hashes']), 2)
            (root / 'ROI_maps/a.png').unlink()
            with self.assertRaises(FileNotFoundError):
                p.load_dataset(root)


@unittest.skipIf(p is None, "Stage not implemented yet")
class TestGeometry(unittest.TestCase):
    def test_predictor_cutoff_preserves_exact_float32_ap_threshold(self):
        # Ultralytics compares float32 scores with a strict > cutoff.
        cutoff = np.float32(p.prediction_settings()['conf'])
        self.assertGreater(np.float32(.001), cutoff)
        row, _ = p.evaluate([frame([([0, 0, 10, 10], .1)])],
                            [det([0, 0, 10, 10], float(cutoff))], .5)
        self.assertEqual(row['n_tp_ap'], 0)

    def test_rotated_box_encloses_the_four_corners(self):
        np.testing.assert_allclose(p.rotated_to_aabb([50, 50, 10, 30, 90], 100, 100), [35, 45, 30, 10])
        extent = 20 * math.sqrt(2)
        np.testing.assert_allclose(p.rotated_to_aabb([50, 50, 10, 30, 45], 100, 100),
                                   [50 - extent / 2, 50 - extent / 2, extent, extent])

    def test_enclosing_box_clips_to_image(self):
        np.testing.assert_allclose(p.rotated_to_aabb([1, 1, 10, 20, 0], 100, 100), [0, 0, 6, 11])

    def test_radius_uses_half_diagonal(self):
        self.assertEqual(p.normalized_radius(50, 50, 100, 100), 0)
        self.assertAlmostEqual(p.normalized_radius(0, 0, 100, 100), 1)
        self.assertEqual([p.radial_bin(r) for r in [0, .3299, .33, .6599, .66, 1]], [0, 0, 1, 1, 2, 2])
        with self.assertRaises(ValueError):
            p.radial_bin(1.01)

    def test_roi_ignores_outside_centers(self):
        mask = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        self.assertTrue(p.in_roi(mask, 1.5, .5))
        self.assertFalse(p.in_roi(mask, .5, .5))
        self.assertFalse(p.in_roi(mask, -1, 0))
        self.assertFalse(p.in_roi(mask, 2, 0))


@unittest.skipIf(p is None, "Stage not implemented yet")
class TestSampling(unittest.TestCase):
    def test_scene_and_temporal_balance_and_reproducibility(self):
        frames = [dict(scene=s, clip=s, frame_index=i) for s in ['a', 'b'] for i in range(100)]
        selected = p.sample_frames(frames, n=8, seed=0)
        self.assertEqual(selected, p.sample_frames(frames[::-1], n=8, seed=0))
        self.assertEqual(len({(x['clip'], x['frame_index']) for x in selected}), 8)
        self.assertEqual(len({x['sample_id'] for x in selected}), 8)
        for scene in ['a', 'b']:
            picked = sorted(x['frame_index'] for x in selected if x['scene'] == scene)
            self.assertEqual(len(picked), 4)
            self.assertEqual([i // 25 for i in picked], [0, 1, 2, 3])
        self.assertEqual([x['scene'] for x in selected[:2]], ['a', 'b'])

    def test_scene_quota_splits_between_its_clips(self):
        frames = [dict(scene=s, clip=c, frame_index=i)
                  for s, c in [('a', 'a1'), ('a', 'a2'), ('b', 'b1')] for i in range(100)]
        chosen = p.sample_frames(frames, n=12, seed=0)
        self.assertEqual([sum(x['clip'] == c for x in chosen) for c in ['a1', 'a2', 'b1']], [3, 3, 6])

    def test_insufficient_data_and_invalid_sample_size_abort(self):
        for n in [0, -1, 2]:
            with self.assertRaises(ValueError):
                p.sample_frames([dict(scene='a', clip='a', frame_index=1)], n=n, seed=0)


def frame(gts):
    return dict(sample_id=1, gts=[dict(bbox=b, radius=r) for b, r in gts])


def det(box, score=.9, radius=.1):
    return dict(sample_id=1, bbox=box, score=score, radius=radius)


@unittest.skipIf(p is None, "Stage not implemented yet")
class TestScoring(unittest.TestCase):
    def test_duplicates_are_false_positives(self):
        overall, bins = p.evaluate([frame([([0, 0, 10, 10], .1)])],
                                   [det([0, 0, 10, 10]), det([0, 0, 10, 10], .8)], .5)
        self.assertEqual((overall['n_tp'], overall['n_fp'], overall['recall'], overall['precision']), (1, 1, 1, .5))
        self.assertEqual(overall['ap'], 1)

    def test_iou_and_confidence_cutoffs_are_inclusive(self):
        frames = [frame([([0, 0, 10, 10], .1)])]
        preds = [det([0, 0, 3, 10], .25)]
        self.assertEqual(p.evaluate(frames, preds, .3)[0]['n_tp'], 1)
        self.assertEqual(p.evaluate(frames, preds, .5)[0]['n_tp'], 0)

    def test_low_confidence_tp_counts_for_ap_only(self):
        row, _ = p.evaluate([frame([([0, 0, 10, 10], .1)])], [det([0, 0, 10, 10], .001)], .5)
        self.assertEqual((row['ap'], row['recall'], row['n_tp']), (1, 0, 0))
        self.assertTrue(math.isnan(row['precision']))

    def test_global_match_does_not_penalize_radial_bin_crossing(self):
        overall, bins = p.evaluate([frame([([0, 0, 10, 10], .329)])],
                                   [det([0, 0, 10, 10], radius=.331)], .5)
        self.assertEqual((overall['n_tp'], bins[0]['n_tp'], bins[1]['n_fp']), (1, 1, 0))
        self.assertEqual(bins[0]['ap'], 1)
        for key in ['n_gt', 'n_tp', 'n_fp']:
            self.assertEqual(sum(b[key] for b in bins), overall[key])

    def test_101_point_ap_and_score_order(self):
        frames = [frame([([0, 0, 10, 10], .1), ([20, 20, 10, 10], .8)])]
        row, _ = p.evaluate(frames, [det([0, 0, 10, 10])], .5)
        self.assertAlmostEqual(row['ap'], 51 / 101)
        row, _ = p.evaluate([frame([([0, 0, 10, 10], .1)])],
                            [det([50, 50, 10, 10], .99), det([0, 0, 10, 10], .9)], .5)
        self.assertEqual(row['ap'], .5)

    def test_empty_frames_keep_false_positives(self):
        row, _ = p.evaluate([frame([])], [det([0, 0, 10, 10])], .5)
        self.assertEqual((row['n_gt'], row['n_fp'], row['precision']), (0, 1, 0))
        self.assertTrue(math.isnan(row['recall']))
        self.assertTrue(math.isnan(row['ap']))
        row, _ = p.evaluate([frame([([0, 0, 10, 10], .1)])], [], .5)
        self.assertEqual((row['recall'], row['ap']), (0, 0))

    def test_decision_uses_either_size_at_iou_point_three_only(self):
        self.assertTrue(p.usable([dict(imgsz=640, iou_threshold=.3, recall=.5)]))
        self.assertFalse(p.usable([dict(imgsz=1024, iou_threshold=.5, recall=.9)]))
        self.assertFalse(p.usable([dict(imgsz=640, iou_threshold=.3, recall=.49999)]))
        self.assertTrue(p.usable([dict(imgsz=640, iou_threshold=.3, recall=.1),
                                  dict(imgsz=1024, iou_threshold=.3, recall=.6)]))


if __name__ == '__main__':
    unittest.main()
