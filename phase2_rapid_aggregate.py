"""Aggregate complete frame records under the frozen clip-bootstrap protocol."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from phase2_circle import circle_radius
from phase2_feasibility import BIN_NAMES, match_detections
from phase2_rapid_run import (CIRCLES, MODELS, SAVED, VERSION, checked, frame_path,
                              frozen_bytes, load_frames, read_complete)


DRAWS = 1000
SEED = 2026
THRESHOLDS = (.3, .5)
METRICS = ("recall", "precision", "ap")


def bootstrap_weights(n):
    rng = np.random.Generator(np.random.PCG64(SEED))
    return [tuple(np.bincount(draw, minlength=n).tolist())
            for draw in rng.integers(n, size=(DRAWS,n))]


def interval(samples):
    finite = [v for v in samples if v is not None]
    bounds = np.percentile(finite, [2.5,97.5]).tolist() if finite else [None,None]
    return dict(low=bounds[0], high=bounds[1], finite=len(finite))


def pooled(events, gt, weights):
    """Score pre-ranked detections with integer clip multiplicities."""
    n_gt = int(np.dot(gt, weights))
    score, tp, clip = events
    weight = np.asarray(weights)[clip]
    keep = weight > 0
    w = weight[keep]
    positives = w * tp[keep]
    high = score[keep] >= .25
    n_tp = int(positives[high].sum())
    n_pred = int(w[high].sum())
    ap = None
    if n_gt:
        ap = 0.
        if len(w):
            cum_tp = np.cumsum(positives)
            precision = cum_tp / np.cumsum(w)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            # Repeated TPs have increasing precision; each block's last
            # precision dominates earlier copies. FPs cannot increase precision.
            indices = np.searchsorted(cum_tp/n_gt, np.arange(101)/100)
            ap = float(np.append(envelope, 0.)[indices].mean())
    return dict(n_gt=n_gt, n_tp=n_tp, n_fp=n_pred-n_tp, recall=n_tp/n_gt if n_gt else None,
                precision=n_tp/n_pred if n_pred else None, ap=ap)


def prepare(frames, records, circles, threshold, model):
    blocks = []
    for frame, record in zip(frames, records, strict=True):
        rows = [d for d in record["models"][model] if d["exclusion"] is None]
        gts = frame["gts"]
        circle = circles.get(frame["clip"])
        gt_over = pred_over = 0
        if circle:
            projected = []
            for g in gts:
                r = circle_radius(*g["rotated_bbox"][:2], circle)
                gt_over += r > 1
                projected.append(dict(g, radius=min(r,1)))
            gts = projected
            projected = []
            for d in rows:
                x,y,w,h = d["bbox"]
                r = circle_radius(x+w/2, y+h/2, circle)
                pred_over += r > 1 and d["score"] >= .25
                projected.append(dict(d, radius=min(r,1)))
            rows = projected
        events, gt_bins = match_detections([dict(frame,gts=gts)], rows, threshold)
        blocks.append((events, gt_bins, gt_over, pred_over))
    return blocks


def aggregate(frames, records, circles):
    return aggregate_paired(
        frames, records, circles, MODELS, "rapid",
        (("yolo1024", "primary"), ("yolo640", "secondary")),
    )


def aggregate_paired(frames, records, circles, models, reference, comparators):
    """Use the same clip draws, ground truth and matching for all supplied series."""
    groups = defaultdict(list)
    for i, f in enumerate(frames):
        groups["overall","all"].append(i)
        groups["scene",f["scene"]].append(i)
        groups["clip",f["clip"]].append(i)
        if f["clip"] in circles:
            for name in BIN_NAMES:
                groups["circle_radius",name].append(i)
    metrics, comparisons, coverage = [], [], []
    for threshold in THRESHOLDS:
        matches = {model: prepare(frames, records, circles, threshold, model) for model in models}
        for model, blocks in matches.items():
            if threshold == .3:
                coverage.append(dict(model=model, frames=sum(f["clip"] in circles for f in frames),
                                     gt_beyond_circle=sum(b[2] for b in blocks),
                                     predictions_025_beyond_circle=sum(b[3] for b in blocks)))
        for (group,key), indices in groups.items():
            clips = sorted({frames[i]["clip"] for i in indices})
            lookup = {name:j for j,name in enumerate(clips)}
            draws = bootstrap_weights(len(clips))
            radial = BIN_NAMES.index(key) if group == "circle_radius" else None
            statistics = {}
            for model in models:
                gt = np.zeros(len(clips), dtype=np.int64)
                entries = []
                for i in indices:
                    events, bins, _, _ = matches[model][i]
                    c = lookup[frames[i]["clip"]]
                    gt[c] += sum(bins) if radial is None else bins[radial]
                    entries.extend((e["score"], e["tp"], c) for e in events
                                   if radial is None or e["bin"] == radial)
                entries.sort(key=lambda e: -e[0])
                arrays = tuple(np.array([r[j] for r in entries], dtype=dtype)
                               for j,dtype in enumerate((float,bool,int)))
                point = pooled(arrays, gt, [1]*len(clips))
                cache = {w: pooled(arrays, gt, w) for w in set(draws)}
                samples = [cache[w] for w in draws]
                statistics[model] = point, samples
                metrics.append(dict(group=group, key=key, frames=len(indices), clips=len(clips),
                                    model=model, iou=threshold, ap_name=f"AP{round(threshold*100)}",
                                    **point, ci={m: interval(s[m] for s in samples) for m in METRICS}))
            for model, role in comparators:
                rp, rs = statistics[reference]
                yp, ys = statistics[model]
                for metric in METRICS:
                    def difference(a,b):
                        return None if a[metric] is None or b[metric] is None else a[metric]-b[metric]
                    comparisons.append(dict(group=group,key=key,iou=threshold,baseline=model,role=role,
                                            metric=metric if metric!="ap" else f"AP{round(threshold*100)}",
                                            rapid=rp[metric], yolo=yp[metric], delta=difference(rp,yp),
                                            delta_ci=interval(difference(a,b) for a,b in zip(rs,ys))))
    return metrics, comparisons, coverage


def decision(metrics):
    row = next(r for r in metrics if r["group"] == "overall" and r["model"] == "rapid" and r["iou"] == .3)
    checked(row["n_gt"] > 0, "No eligible ground truth")
    return "ACCEPT" if 2*row["n_tp"] >= row["n_gt"] else "REJECT"


def write_summary(out, metrics, comparisons, coverage):
    verdict = decision(metrics)
    header = ["# RAPiD comparison", "", f"**Decision: {verdict}**", "",
              "Pooled estimates with 95% clip-bootstrap intervals. NA indicates an undefined value.",
              "", "| Group | Key | Frames | Model | IoU | Recall | Precision | AP |",
              "|---|---|---:|---|---:|---|---|---|"]
    def fmt(v):
        return "NA" if v is None else f"{v:.4f}"
    for r in metrics:
        values = [f"{fmt(r[m])} [{fmt(r['ci'][m]['low'])}, {fmt(r['ci'][m]['high'])}]" for m in METRICS]
        header.append(f"| {r['group']} | {r['key']} | {r['frames']} | {r['model']} | {r['iou']} | "
                      + " | ".join(values) + " |")
    header.extend(["", "## Overall paired differences", "",
                   "| Comparator | Role | IoU | Metric | RAPiD minus YOLO [95% CI] |","|---|---|---:|---|---|"])
    for r in comparisons:
        if r["group"] == "overall":
            ci = r["delta_ci"]
            header.append(f"| {r['baseline']} | {r['role']} | {r['iou']} | {r['metric']} | "
                          + f"{fmt(r['delta'])} [{fmt(ci['low'])}, {fmt(ci['high'])}] |")
    target = out / "aggregate"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)/"aggregate"
        stage.mkdir()
        for name, obj in (("metrics",metrics), ("comparisons",comparisons), ("circle_coverage",coverage),
                          ("decision",dict(version=VERSION, decision=verdict, seed=SEED, resamples=DRAWS))):
            (stage/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False), encoding="utf8")
        (stage/"summary.md").write_text("\n".join(header)+"\n", encoding="utf8")
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    frames = load_frames()
    records = [read_complete(frame_path(out,f),f) for f in frames]
    source = frozen_bytes(SAVED/"circle_by_clip.csv", CIRCLES, True)
    circles = {r["clip"]: {k:float(r[k]) for k in ("cx","cy","r")}
               for r in csv.DictReader(source.decode().splitlines()) if r["method"] != "none"}
    checked(sum(f["clip"] in circles for f in frames) == 172, "Circle coverage mismatch")
    write_summary(out, *aggregate(frames, records, circles))


if __name__ == "__main__":
    main()
