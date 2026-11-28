"""Run the frozen CPU comparison and publish each completed frame independently."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import cv2

from phase2_feasibility import in_roi, sha256
from phase2_rapid import CHECKPOINT, CHECKPOINT_SHA256, RapidAdapter
from phase2_rapid_geometry import comparison_rows, scoring_predictions
from phase2_rapid_readiness import BASE, DATA, GT, MANIFEST, SAVED, checked


PROTOCOL = "753054bbcea6e38926d152a2340866cab989905e425b4288967e25ce616815ff"
CACHES = {1024: "f1d9cd6e8057ea8dd5d80e2386dad8f66982f2b5a369f0ce8d02766e50512ffe",
         640: "9ab4040f90ecbba9bb68718673758dd4c69ef743338dc17949bcdbd79513e8cc"}
CIRCLES = "065dc5f70bb6e46742f999812f31b2b47c6a0db6783bb9a9e0e65c37c965e182"
MODELS = ("rapid", "yolo1024", "yolo640")
VERSION = {"schema": 1, "protocol": PROTOCOL, "manifest": MANIFEST, "checkpoint": CHECKPOINT_SHA256}


def frozen_bytes(path, expected, normalize=False):
    data = path.read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    checked(hashlib.sha256(data).hexdigest() == expected, f"Hash mismatch: {path}")
    return data


def load_frames():
    frozen_bytes(BASE / "docs/rapid_protocol_v1.1.md", PROTOCOL)
    checked((BASE / "docs/rapid_protocol_v1.1.sha256").read_text().split()[0] == PROTOCOL,
            "Protocol digest record mismatch")
    manifest = frozen_bytes(SAVED / "selected_frames.csv", MANIFEST, True)
    rows = list(csv.DictReader(manifest.decode().splitlines()))
    frames = json.loads(frozen_bytes(SAVED / "ground_truth.json", GT))
    checked(len(frames) == len(rows) == 200, "Manifest length mismatch")
    for i, (row, frame) in enumerate(zip(rows, frames), 1):
        checked(frame["sample_id"] == i and all(str(frame[k]) == v for k,v in row.items()),
                f"Manifest identity mismatch at row {i}")
    return frames


def identity(frame):
    return {k: frame[k] for k in ("sample_id", "image_id", "image_sha256", "file_name", "clip", "scene")}


def publish(path, data):
    """Publish a flushed, complete file atomically. A concurrent writer cannot replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def frame_path(out, frame):
    return out / "frames" / f"{frame['sample_id']:03d}.json"


def read_complete(path, frame):
    packet = json.loads(path.read_bytes())
    record = packet["record"]
    checked(hashlib.sha256(encode(record)).hexdigest() == packet["sha256"], f"Damaged output: {path}")
    checked(record["version"] == VERSION and record["frame"] == identity(frame)
            and record["log"]["status"] == "complete" and set(record["models"]) == set(MODELS),
            f"Incompatible completed frame: {path}")
    return record


class Comparison:
    def __init__(self, source):
        checkpoint = source / "weights" / CHECKPOINT
        checked(sha256(checkpoint) == CHECKPOINT_SHA256, "Checkpoint hash mismatch")
        self.caches = {}
        self.inputs = {}
        for size, digest in CACHES.items():
            cache = json.loads(frozen_bytes(SAVED / f"predictions_{size}.json", digest, True))
            meta = cache["meta"]
            checked(meta["sample_sha256"] == GT and meta["settings"]["imgsz"] == size
                    and meta["settings"]["max_det"] == 300, "YOLO cache provenance mismatch")
            self.inputs[size] = meta["input_hashes"]
            by_frame = defaultdict(list)
            for row in cache["detections"]:
                by_frame[row["sample_id"]].append(row)
            self.caches[size] = by_frame
        self.adapter = RapidAdapter(source, checkpoint)

    def __call__(self, frame, log):
        log["stage"] = "inputs"
        path = DATA / frame["file_name"]
        checked(sha256(path) == frame["image_sha256"], "Frame hash mismatch")
        clip = frame["clip"]
        roi_path = f"ROI_maps/{clip}.png"
        for name in (roi_path, f"annotations/{clip}.json"):
            digest = sha256(DATA / name)
            checked(all(h[name] == digest for h in self.inputs.values()), "Hash mismatch: " + name)
        image = cv2.imread(str(path))
        roi = cv2.imread(str(DATA / roi_path), cv2.IMREAD_GRAYSCALE)
        h, w = frame["height"], frame["width"]
        checked(image is not None and image.shape[:2] == (h,w)
                and roi is not None and roi.shape == (h,w), "Frame/ROI dimensions mismatch")
        log["stage"] = "baseline_reuse"
        models = {}
        for size, cache in self.caches.items():
            native = cache[frame["sample_id"]]
            rows = list(comparison_rows(native))
            checked(len(rows) <= 300 and all(row["exclusion"] != "over_cap" for row in rows),
                    "Baseline exceeds frozen cap")
            for row in rows:
                original = native[row["detection_index"]]
                x,y,bw,bh = row["bbox"]
                checked(all(row[k] == v for k,v in original.items()) and
                        in_roi(roi, x+bw/2, y+bh/2) == row["roi_valid"], "Baseline row mismatch")
            models[f"yolo{size}"] = rows
        log["baseline_cache_identity_under_cap_verified"] = True
        log["stage"] = "rapid_inference"
        native = self.adapter.predict(image)
        log["stage"] = "geometry"
        models["rapid"] = list(comparison_rows(scoring_predictions(
            native, sample_id=frame["sample_id"], width=w, height=h, roi=roi)))
        log["counts"] = {name: dict(returned=len(rows), reached_cap=len(rows)>=300,
                                    exclusions=dict(Counter(r["exclusion"] for r in rows if r["exclusion"])))
                         for name, rows in models.items()}
        return models


def process(frames, out, predict):
    elapsed = processed = failures = 0
    for index, frame in enumerate(frames, 1):
        path = frame_path(out, frame)
        log = dict(identity(frame), stage="resume", status="started")
        start = time.monotonic()
        status = "skipped"
        try:
            if path.exists():
                read_complete(path, frame)
            else:
                models = predict(frame, log)
                checked(set(models) == set(MODELS), "Missing model output")
                log.update(stage="complete", status="complete", elapsed_seconds=time.monotonic()-start)
                record = dict(version=VERSION, frame=identity(frame), models=models, log=log)
                packet = dict(record=record, sha256=hashlib.sha256(encode(record)).hexdigest())
                try:
                    publish(path, encode(packet))
                except FileExistsError:
                    read_complete(path, frame)
                status = "complete"
                elapsed += time.monotonic()-start
                processed += 1
        except Exception as exc:
            failures += 1
            status = "failed"
            log.update(status=status, error_type=type(exc).__name__, message=str(exc))
            publish(out / "failures" / f"{frame['sample_id']:03d}-{uuid4().hex}.json", encode(log))
        remaining = len(frames)-index
        eta = f"{elapsed/processed*remaining:.0f}s" if processed else "pending"
        print(f"{index}/{len(frames)} {frame['image_id']} {status} ETA {eta}", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames = load_frames()
    comparison = Comparison(args.source)
    if process(frames, args.output, comparison):
        raise SystemExit("Incomplete run. See per-attempt failures.")


if __name__ == "__main__":
    main()
