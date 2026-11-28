"""Exercise comparison outputs on manifest row one only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from phase2_circle import circle_radius
from phase2_feasibility import BIN_NAMES, evaluate, in_roi, sha256
from phase2_rapid import RapidAdapter
from phase2_rapid_geometry import comparison_rows, scoring_predictions


BASE = Path(__file__).resolve().parent
SAVED = BASE / "results/phase2"
DATA = BASE / "data/WEPDTOF"
MANIFEST = "7d7b991b4947b3c6217643036a7c3d35acb538efbc3cb20dcbc6013aeada5359"
GT = "5cedf1b110cab3cf411969bab07892e57692dce9fcbf9a5f78619e13fcc7c867"


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def score(frame, rows, circle):
    eligible = [d for d in rows if d["exclusion"] is None]
    circle_gt = []
    for gt in frame["gts"]:
        radius = circle_radius(*gt["rotated_bbox"][:2], circle)
        circle_gt.append(dict(gt, radius=min(radius, 1), beyond_circle=radius > 1))
    circle_rows = []
    for d in eligible:
        x, y, w, h = d["bbox"]
        radius = circle_radius(x + w/2, y + h/2, circle)
        circle_rows.append(dict(d, radius=min(radius, 1), beyond_circle=radius > 1))
    tables = []
    for threshold in (.3, .5):
        overall, _ = evaluate([frame], eligible, threshold)
        _, bins = evaluate([dict(frame, gts=circle_gt)], circle_rows, threshold)
        for group, key, values in [
            ("overall", "all", overall), ("scene", frame["scene"], overall),
            ("clip", frame["clip"], overall),
            *(("circle_radius", name, value) for name, value in zip(BIN_NAMES, bins)),
        ]:
            tables.append(dict(group=group, key=key, iou=threshold,
                               **{k: v if math.isfinite(v) else None for k, v in values.items()}))
    return tables, dict(gt_beyond_circle=sum(g["beyond_circle"] for g in circle_gt),
                        predictions_025_beyond_circle=sum(d["beyond_circle"] and d["score"] >= .25
                                                          for d in circle_rows))


def overlay(path, image, frame, predictions):
    colors = [(40, 225, 70), (220, 40, 220), (0, 185, 255)]
    groups = [frame["gts"]] + [[r for r in predictions[name]
                                if r["exclusion"] is None and r["score"] >= .25]
                               for name in ("rapid", "yolo1024")]
    canvas = image.copy()
    for rows, color in zip(groups, colors):
        for row in rows:
            x, y, w, h = row["bbox"]
            cv2.rectangle(canvas, (round(x), round(y)), (round(x+w), round(y+h)), color, 2)
    strip = np.full((52, canvas.shape[1], 3), 30, np.uint8)
    for i, label in enumerate(("GT", "RAPiD", "YOLO11n 1024")):
        cv2.putText(strip, label, (20+i*190, 35), cv2.FONT_HERSHEY_SIMPLEX, .85, colors[i], 2)
    cv2.putText(strip, "WEPDTOF | " + frame["image_id"], (650,35),
                cv2.FONT_HERSHEY_SIMPLEX, .85, (255,255,255), 2)
    checked(cv2.imwrite(str(path), np.vstack([strip, canvas])), "Overlay write failed")


def run(source, out):
    out.mkdir(parents=True, exist_ok=False)
    log = dict(sample_id=1, status="started", requested_frames=1)
    failures = []
    start = time.perf_counter()
    try:
        log["stage"] = "inputs"
        manifest = (SAVED / "selected_frames.csv").read_bytes().replace(b"\r\n", b"\n")
        checked(hashlib.sha256(manifest).hexdigest() == MANIFEST, "Manifest hash mismatch")
        first = next(csv.DictReader(manifest.decode().splitlines()))
        log.update(image_id=first["image_id"], file_name=first["file_name"], clip=first["clip"])
        checked(sha256(SAVED / "ground_truth.json") == GT, "GT snapshot mismatch")
        frame = json.loads((SAVED / "ground_truth.json").read_bytes())[0]
        checked(all(str(frame[k]) == value for k, value in first.items()), "GT identity mismatch")
        path = DATA / first["file_name"]
        checked(sha256(path) == first["image_sha256"], "Frame hash mismatch")
        image = cv2.imread(str(path))
        h, w = frame["height"], frame["width"]
        checked(image is not None and image.shape[:2] == (h,w), "Frame dimensions mismatch")
        roi_path = "ROI_maps/" + first["clip"] + ".png"
        roi = cv2.imread(str(DATA / roi_path), cv2.IMREAD_GRAYSCALE)
        checked(roi is not None and roi.shape == (h,w), "ROI dimensions mismatch")
        models = {}
        for size in (1024, 640):
            cache = json.loads((SAVED / f"predictions_{size}.json").read_bytes())
            meta = cache["meta"]
            checked(meta["sample_sha256"] == GT and meta["settings"]["imgsz"] == size,
                    "YOLO cache mismatch")
            for name in (roi_path, "annotations/" + first["clip"] + ".json"):
                checked(sha256(DATA / name) == meta["input_hashes"][name], "Input mismatch: " + name)
            dets = [d for d in cache["detections"] if d["sample_id"] == frame["sample_id"]]
            for d in dets:
                x, y, bw, bh = d["bbox"]
                checked(in_roi(roi, x+bw/2, y+bh/2) == d["roi_valid"], "YOLO ROI mismatch")
            models[f"yolo{size}"] = list(comparison_rows(dets))
        log["stage"] = "rapid_inference"
        native = RapidAdapter(source).predict(image)
        log["stage"] = "geometry"
        models["rapid"] = list(comparison_rows(scoring_predictions(
            native, sample_id=frame["sample_id"], width=w, height=h, roi=roi)))
        log["stage"] = "outputs"
        with (SAVED / "circle_by_clip.csv").open(newline="") as stream:
            circle_row = next(r for r in csv.DictReader(stream) if r["clip"] == frame["clip"])
        circle = {k: float(circle_row[k]) for k in ("cx", "cy", "r")}
        metrics = {}
        log.update(models={}, eligible_gt=len(frame["gts"]), ignored_roi_gt=frame["n_ignored_roi_gt"])
        for name, rows in models.items():
            metrics[name], distances = score(frame, rows, circle)
            reasons = [d["exclusion"] for d in rows]
            log["models"][name] = dict(returned=len(rows), reached_cap=len(rows)>=300,
                                       eligible=reasons.count(None), **distances,
                                       excluded={r: reasons.count(r) for r in set(reasons) if r})
        write_json(out / "predictions.json", models)
        write_json(out / "readiness_metrics.json", metrics)
        overlay(out / "overlay.jpg", image, frame, models)
        saved = json.loads((out / "predictions.json").read_bytes())
        checked(saved == models, "Prediction readback mismatch")
        raw_order = sorted(saved["rapid"], key=lambda r: r["detection_index"])
        checked([r["rotated_bbox"] + [r["score"]] for r in raw_order] == native.tolist(),
                "Raw rows failed round trip")
        checked(json.loads((out / "readiness_metrics.json").read_bytes()) == metrics,
                "Metric readback mismatch")
        rendered = cv2.imread(str(out / "overlay.jpg"))
        checked(rendered is not None and rendered.shape[:2] == (h+52,w), "Overlay readback failed")
        log.update(status="complete", stage="complete")
    except Exception as exc:
        log["status"] = "failed"
        failures.append(dict(log, error_type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        log["elapsed_seconds"] = time.perf_counter() - start
        write_json(out / "failed_frames.json", failures)
        write_json(out / "frame_log.json", [log])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
