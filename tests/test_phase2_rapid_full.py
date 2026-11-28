import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import phase2_rapid_run as run
import phase2_rapid_aggregate as agg
from phase2_feasibility import _summarize


def frame(i, clip, x=0):
    return dict(sample_id=i, image_id=str(i), clip=clip, scene="s", file_name=str(i),
                image_sha256=str(i), gts=[dict(bbox=[x,0,2,2], rotated_bbox=[x+1,1,2,2,0],radius=.1)])


def detection(f, hit):
    x = f["gts"][0]["bbox"][0] if hit else 50
    return dict(sample_id=f["sample_id"], score=.7, bbox=[x,0,2,2], radius=.1, exclusion=None)


class RunnerTests(unittest.TestCase):
    def test_frozen_protocol_digest(self):
        self.assertTrue(run.frozen_bytes(run.BASE / "docs/rapid_protocol_v1.1.md", run.PROTOCOL))

    def test_three_frozen_inputs_refused_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root/"docs"
            docs.mkdir()
            (docs/"rapid_protocol_v1.1.md").write_bytes(b"wrong")
            with patch.object(run,"BASE",root), self.assertRaisesRegex(ValueError,"Hash mismatch"):
                run.load_frames()
            (root/"selected_frames.csv").write_bytes(b"wrong")
            with patch.object(run,"SAVED",root), self.assertRaisesRegex(ValueError,"selected_frames"):
                run.load_frames()
            (root/"weights").mkdir()
            (root/"weights"/run.CHECKPOINT).write_bytes(b"wrong")
            with patch.object(run,"RapidAdapter") as model, self.assertRaisesRegex(ValueError,"Checkpoint"):
                run.Comparison(root)
            model.assert_not_called()

    def test_failure_retry_and_immutable_resume(self):
        frames = [frame(i,"a") for i in (1,2,3)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            calls = []
            def predict(f, log):
                calls.append(f["sample_id"])
                log["stage"] = "geometry"
                if calls == [1,2]:
                    raise ValueError("invalid rectangle")
                return {model:[] for model in run.MODELS}
            self.assertEqual(run.process(frames,out,predict),1)
            fail, = (out/"failures").glob("*.json")
            failure = json.loads(fail.read_bytes())
            self.assertEqual((failure["sample_id"],failure["stage"],failure["error_type"],failure["message"]),
                             (2,"geometry","ValueError","invalid rectangle"))
            first = run.frame_path(out,frames[0])
            before = first.read_bytes()
            self.assertEqual(run.process(frames,out,predict),0)
            self.assertEqual(calls,[1,2,3,2])
            self.assertEqual(first.read_bytes(),before)
            first.write_bytes(before.replace(b'"complete"',b'"broken"'))
            damaged = first.read_bytes()
            self.assertEqual(run.process(frames,out,predict),1)
            self.assertEqual(first.read_bytes(),damaged)
            self.assertEqual(calls,[1,2,3,2])


class AggregateTests(unittest.TestCase):
    def test_known_clip_bootstrap_and_radial_membership(self):
        # Two perfect frames share clip A. Clip B contributes one miss and one FP.
        frames = [frame(1,"a"),frame(2,"a",20),frame(3,"b")]
        records = [dict(models={m:[detection(f, f["clip"]=="a" and m=="rapid")] for m in run.MODELS})
                   for f in frames]
        metrics, comparison, coverage = agg.aggregate(frames,records,{"a":dict(cx=1,cy=1,r=10)})
        def row(group,key,model="rapid"):
            return next(r for r in metrics if (r["group"],r["key"],r["model"],r["iou"]) ==
                        (group,key,model,.3))
        pooled = row("overall","all")
        self.assertEqual((pooled["n_gt"],pooled["recall"],pooled["precision"]),(3,2/3,2/3))
        self.assertAlmostEqual(pooled["ap"],67/101)
        for metric in agg.METRICS:
            self.assertEqual(pooled["ci"][metric],dict(low=0.,high=1.,finite=1000))
        self.assertEqual(row("scene","s"),dict(pooled,group="scene",key="s"))
        for key in ("a","b"):
            r = row("clip",key)
            for metric in agg.METRICS:
                self.assertEqual(r["ci"][metric],dict(low=r[metric],high=r[metric],finite=1000))
        outer = row("circle_radius",agg.BIN_NAMES[2])
        self.assertEqual((outer["frames"],outer["n_gt"],outer["recall"]),(2,1,1))
        middle = row("circle_radius",agg.BIN_NAMES[1])
        self.assertEqual(middle["ci"]["ap"],dict(low=None,high=None,finite=0))
        self.assertEqual(coverage[0],dict(model="rapid",frames=2,gt_beyond_circle=1,predictions_025_beyond_circle=1))
        self.assertEqual(agg.decision(metrics),"ACCEPT")
        self.assertEqual(agg.decision([dict(pooled,n_tp=1)]),"REJECT")
        self.assertEqual(agg.decision([dict(pooled,n_tp=1,n_gt=2)]),"ACCEPT")
        for r in comparison:
            if r["group"]=="overall" and r["metric"]=="recall":
                self.assertEqual(r["delta"],2/3)
                self.assertEqual(r["delta_ci"],dict(low=0.,high=1.,finite=1000))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            agg.write_summary(out,metrics,comparison,coverage)
            self.assertEqual(json.loads((out/"aggregate/metrics.json").read_bytes()),metrics)
            self.assertIn("ACCEPT",(out/"aggregate/summary.md").read_text())
            with self.assertRaises(FileExistsError):
                agg.write_summary(out,metrics,comparison,coverage)

    def test_weighted_bootstrap_matches_literal_expansion(self):
        scores = np.array([.9,.8,.8,.5,.25,.001])
        hits = np.array([False,True,False,False,True,True])
        clips = np.array([1,0,1,0,1,2])
        gt = np.array([2,3,1])
        draws = agg.bootstrap_weights(3)
        self.assertEqual(draws,agg.bootstrap_weights(3))
        self.assertEqual(len(draws),1000)
        self.assertTrue(all(sum(w)==3 for w in draws))
        for w in set(draws):
            expanded = [dict(score=s,tp=bool(t)) for s,t,c in zip(scores,hits,clips) for _ in range(w[c])]
            expected = _summarize(expanded,int(gt@w))
            actual = agg.pooled((scores,hits,clips),gt,w)
            for name in agg.METRICS:
                if np.isfinite(expected[name]):
                    self.assertAlmostEqual(actual[name],expected[name])
                else:
                    self.assertIsNone(actual[name])
