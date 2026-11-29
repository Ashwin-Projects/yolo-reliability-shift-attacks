"""Authorized offline YOLO11n readiness, pilot and full evaluation."""

import argparse
from collections import defaultdict
import ctypes
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

import cv2
import numpy as np
import torch

import config
from phase2_feasibility import in_roi, normalized_radius, prediction_settings, sha256
from phase2_rapid_geometry import comparison_rows
from phase2_rapid_robustness import CONDITIONS, ExperimentConfig, Run, digest, pixel_digest
from phase2_rapid_robustness_analysis import FrameInputs, frozen_spatial_inputs, write_analysis
from phase2_rapid_run import BASE, CACHES, DATA, GT, MANIFEST, SAVED, encode, frozen_bytes, load_frames, publish


PROTOCOL = "yolo11n-v1"
WEIGHTS = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
SETTINGS = {**prediction_settings(), "imgsz": 1024}


def upright_rows(detections, *, sample_id, width, height, roi):
    """Use the archived YOLO xyxy-to-xywh arithmetic and midpoint ROI rule."""
    coords, scores = detections
    if (not isinstance(coords, np.ndarray) or not isinstance(scores, np.ndarray)
            or coords.ndim != 2 or coords.shape[1] != 4 or scores.shape != (len(coords),)
            or len(coords) > SETTINGS["max_det"] or not np.isfinite(coords).all()
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or np.any(coords[:, 2:] < coords[:, :2]) or np.any(coords < 0)
            or np.any(coords[:, [0, 2]] > width) or np.any(coords[:, [1, 3]] > height)):
        raise ValueError("Invalid native upright YOLO predictions")
    for (x1, y1, x2, y2), score in zip(coords.tolist(), scores.tolist(), strict=True):
        if score >= .001:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            yield dict(sample_id=sample_id, bbox=[x1, y1, x2 - x1, y2 - y1], score=score,
                       radius=normalized_radius(cx, cy, width, height), roi_valid=in_roi(roi, cx, cy))


def check_rows(actual, expected):
    """Compare shared scorer rows including native detector order and rank."""
    flags = ("sample_id", "detection_index", "rank", "roi_valid", "exclusion")
    if len(actual) != len(expected):
        raise ValueError(f"Identity count disagrees: {len(actual)} != {len(expected)}")
    for a, b in zip(actual, expected, strict=True):
        if (any(a[k] != b[k] for k in flags)
                or not np.allclose(a["bbox"], b["bbox"], atol=.001, rtol=0)
                or not math.isclose(a["score"], b["score"], abs_tol=1e-6, rel_tol=0)):
            raise ValueError(f"Identity disagreement at sample {a['sample_id']} rank {a['rank']}")


def peak_working_set():
    """Process-lifetime peak working set in bytes on the research Windows host."""
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                    ("peak", ctypes.c_size_t), ("working", ctypes.c_size_t),
                    ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                    ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t),
                    ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]

    if os.name != "nt":
        import resource
        import sys
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = ctypes.c_void_p
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if not query(current(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return counters.peak


def open_run(stage):
    frames = load_frames()
    if frames[0]["image_id"] != "call_center_000017":
        raise ValueError("Unexpected readiness frame")
    cache = json.loads(frozen_bytes(SAVED / "predictions_1024.json", CACHES[1024], True))
    meta = cache["meta"]
    if (meta["sample_sha256"] != GT or meta["settings"] != SETTINGS
            or meta["weights_sha256"] != WEIGHTS or meta["cpu_threads"] != 8
            or any(importlib.metadata.version(k) != v for k, v in meta["packages"].items())
            or sha256(config.WEIGHTS_DIR / config.MODEL_WEIGHTS) != WEIGHTS):
        raise ValueError("Archived YOLO configuration, package or checkpoint mismatch")
    hashes, circles = frozen_spatial_inputs()
    readiness = stage == "readiness"
    frames = frames[:{"readiness": 1, "pilot": 16, "repeat": 16, "full": 200}[stage]]
    inputs = FrameInputs(frames, hashes)
    provenance = inputs.provenance(circles)
    revision = (["git", "log", "-1", "--format=%H", "--", Path(__file__).name]
                if stage == "full" else ["git", "rev-parse", "HEAD"])
    provenance.update(checkpoint_sha256=WEIGHTS, source_commit=None, repository_revision=subprocess.check_output(
        revision, cwd=BASE, text=True).strip(),
        protocol_sha256=digest((BASE / "docs/YOLO11N_ROBUSTNESS_PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")),
        entry_point_sha256=sha256(__file__), settings=SETTINGS, packages=meta["packages"],
        cpu_threads=8, clean_cache_sha256=CACHES[1024])
    selected = ExperimentConfig(stage, f"wepdtof-{MANIFEST[:16]}", f"yolo11n-{WEIGHTS[:16]}",
                                ("identity",) if readiness else tuple(CONDITIONS), protocol=PROTOCOL)
    run = Run(BASE, selected, inputs.specs(), provenance=provenance)
    cached = defaultdict(list)
    for row in cache["detections"]:
        cached[row["sample_id"]].append(row)
    reference = [list(comparison_rows(cached[f["sample_id"]])) for f in frames]
    return run, inputs, frames, circles, reference


def verify_pilot_evidence(workspace):
    """Check accepted pilot manifests without reopening them with the new runner."""
    base = workspace / "results/phase2_yolo11n/robustness_v1"
    expected = {
        "readiness": ("30661c62b81d2ec85b886fe11b606bd0a98b14f45eefc05f9e215e05a8051326", 1),
        "pilot": ("57d977c845b3bedf48b27722c2d025f8cef938efd9814c3ebffe7cb2ab526390", 176),
        "repeat": ("8b0e34a859f3b2b4f73c270d6ed424f578b13b702e36075a1a02511f1e114403", 176),
    }
    for name, (identity, count) in expected.items():
        out = base / f"run-{name}"
        evidence = json.loads((out / "validation.json").read_bytes())
        if (sha256(out / "manifest.json") != identity or evidence["run_digest"] != identity
                or not evidence["passed"] or evidence["pairs"] != count
                or evidence["failures"] or evidence["resumed"] != count
                or (name == "repeat" and not evidence["independent_repeat_verified"])):
            raise ValueError(f"Accepted {name} evidence does not match")


def verify_identity(run, reference):
    for frame, expected in zip(run.frames, reference, strict=True):
        record = run._read(frame, "identity")
        if (record is None or record["image_digest"] != frame.image_digest
                or not math.isfinite(record["elapsed_seconds"]) or record["elapsed_seconds"] < 0):
            raise ValueError(f"Invalid identity record for {frame.frame_id}")
        check_rows(record["rows"], expected)


def offline_model():
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics.utils import ONLINE
    import infer

    if ONLINE:
        raise RuntimeError("Ultralytics offline mode is required")
    torch.set_num_threads(8)
    infer.set_seed(0)
    model = infer.load_model().to("cpu")
    model.model.float()

    def predict(image):
        result = model.predict(image, verbose=False, **SETTINGS)[0]
        return result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()

    return predict


def unexpected_call(*args):
    raise AssertionError("A complete run must not decode or infer during resume")


def execute(stage, *, analysis_only=False):
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    wall, cpu = started_wall, started_cpu
    if stage == "full":
        verify_pilot_evidence(BASE)
    elif stage != "readiness":
        ready, _, _, _, reference = open_run("readiness")
        evidence = json.loads(ready._path("validation.json").read_bytes())
        if not evidence["passed"] or evidence["run_digest"] != ready.run_digest:
            raise ValueError("Readiness has not passed for this configuration")
        verify_identity(ready, reference)
    run, inputs, frames, circles, reference = open_run(stage)
    if stage == "readiness":
        frame = frames[0]
        image, roi = inputs.load(run.frames[0])
        if not (np.array_equal(image, cv2.imread(str(DATA / frame["file_name"])))
                and np.array_equal(roi, cv2.imread(str(DATA / "ROI_maps" / f"{frame['clip']}.png"),
                                                    cv2.IMREAD_GRAYSCALE))):
            raise ValueError("Buffered and archived file decoders differ")
    pairs = [(f, c) for f in run.frames for c in run.config.conditions]
    missing = any(run._read(f, c) is None for f, c in pairs)
    if analysis_only and (missing or not run._path("validation.json").is_file()):
        raise ValueError("Analysis-only mode requires an already validated full run")
    predict = offline_model() if missing else unexpected_call
    setup_wall, setup_cpu = time.perf_counter() - wall, time.process_time() - cpu
    wall, cpu = time.perf_counter(), time.process_time()
    def progress(counts):
        done = counts["completed"] + counts["resumed"] + counts["failed"]
        if done and done % 110 == 0:
            print(f"{stage}: {done}/{len(pairs)} pairs accounted for", flush=True)

    try:
        counts = run.execute(inputs.load, predict, score=upright_rows,
                             progress=progress if stage == "full" and missing else None)
    finally:
        if stage == "full" and missing:
            publish(run._path("attempts", f"{uuid4().hex}.json"), encode(dict(
                processing_wall=time.perf_counter() - wall, processing_cpu=time.process_time() - cpu,
                setup_wall=setup_wall, setup_cpu=setup_cpu, peak_working_set_bytes=peak_working_set())))
    process_wall, process_cpu = time.perf_counter() - wall, time.process_time() - cpu
    print(f"{stage}: {counts}", flush=True)
    failures = list(run._path("failures").glob("*/*.json"))
    if failures or counts["completed"] + counts["resumed"] != len(pairs):
        raise ValueError("Incomplete run or recorded failures")
    verify_identity(run, reference)
    paths = [run._path("frames", c, f"{f.sample_id}.json") for f, c in pairs]
    actual_paths = set(run._path("frames").glob("*/*.json"))
    if actual_paths != set(paths):
        raise ValueError("Unexpected completed packet set")
    hashes = [sha256(p) for p in paths]
    resumed = run.execute(unexpected_call, unexpected_call)
    if resumed != dict(completed=0, resumed=len(pairs), failed=0) or hashes != [sha256(p) for p in paths]:
        raise ValueError("Completed packet changed on resume")
    wall, cpu = time.perf_counter(), time.process_time()
    if stage != "readiness":
        analysis = write_analysis(run, frames, circles, reference_rows=reference)
        if stage == "repeat":
            first, _, _, _, _ = open_run("pilot")
            for f, c in pairs:
                a, b = run._read(f, c), first._read(f, c)
                if a["image_digest"] != b["image_digest"]:
                    raise ValueError("Repeat transformed-pixel hash differs")
                check_rows(a["rows"], b["rows"])
            previous = json.loads(first._path("analysis_v1", "statistics.json").read_bytes())
            if any(analysis[k] != previous[k] for k in ("metrics", "comparisons", "circle_coverage")):
                raise ValueError("Repeat metrics differ")
            for name in ("comparisons.csv", "recall.svg"):
                if sha256(run._path("analysis_v1", name)) != sha256(first._path("analysis_v1", name)):
                    raise ValueError(f"Repeat export differs: {name}")
    energy = dict(setup_wall=setup_wall, setup_cpu=setup_cpu, processing_wall=process_wall,
                  processing_cpu=process_cpu, analysis_wall=time.perf_counter() - wall,
                  analysis_cpu=time.process_time() - cpu, peak_working_set_bytes=peak_working_set())
    per_condition_bytes = {c: sum(run._path("frames", c, f"{f.sample_id}.json").stat().st_size
                                 for f in run.frames) for c in run.config.conditions}
    evidence = dict(passed=True, run_digest=run.run_digest, pairs=len(pairs), failures=len(failures),
                    resumed=resumed["resumed"], independent_repeat_verified=stage == "repeat",
                    packet_bytes_by_condition=per_condition_bytes, resources=energy)
    if stage == "full":
        evidence.update(expected_pairs=len(pairs), skipped_pairs=0, invocation_counts=counts,
                        total_wall=time.perf_counter() - started_wall,
                        total_cpu=time.process_time() - started_cpu,
                        inference_attempts=[
                            json.loads(p.read_bytes()) for p in sorted(run._path("attempts").glob("*.json"))
                        ])
    path = run._path("validation.json")
    if not path.exists():
        publish(path, encode(evidence))
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("readiness", "pilot", "repeat", "full"))
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    if args.analysis_only and args.stage != "full":
        parser.error("--analysis-only requires full")
    execute(args.stage, analysis_only=args.analysis_only)
