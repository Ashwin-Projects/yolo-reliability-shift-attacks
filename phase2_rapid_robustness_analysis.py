"""Bind robustness runs to frozen inputs and summarize complete paired results."""

import csv
from io import BytesIO, StringIO
import json
import math
from pathlib import Path

import cv2
import numpy as np

from phase2_rapid import CHECKPOINT_SHA256, SOURCE_COMMIT
from phase2_rapid_aggregate import aggregate_paired
from phase2_rapid_robustness import CONDITIONS, ExperimentConfig, FrameSpec, digest, pixel_digest
from phase2_rapid_run import CACHES, CIRCLES, DATA, GT, MANIFEST, SAVED, encode, frozen_bytes, load_frames, publish


READINESS_FRAME = "call_center_000017"


def frozen_plan(stage, run_id):
    """Return verified manifest metadata and config. This never loads a detector."""
    frames = load_frames()
    if frames[0]["image_id"] != READINESS_FRAME:
        raise ValueError("Unexpected first frozen frame")
    counts = {"readiness": 1, "pilot": 16, "full": 200}
    if stage not in counts:
        raise ValueError("Unknown frozen experiment stage")
    config = ExperimentConfig(
        run_id, f"wepdtof-{MANIFEST[:16]}", f"rapid-{CHECKPOINT_SHA256[:16]}",
        ("identity",) if stage == "readiness" else tuple(CONDITIONS),
    )
    return config, frames[:counts[stage]]


def frozen_spatial_inputs():
    """Read pinned ROI/annotation digests and circle geometry from frozen metadata."""
    hashes = []
    for size, expected in CACHES.items():
        meta = json.loads(frozen_bytes(SAVED / f"predictions_{size}.json", expected, True))["meta"]
        if meta["sample_sha256"] != GT:
            raise ValueError("Unexpected frozen cache ground truth")
        hashes.append(meta["input_hashes"])
    if any(h != hashes[0] for h in hashes):
        raise ValueError("Frozen caches disagree on source hashes")
    raw = frozen_bytes(SAVED / "circle_by_clip.csv", CIRCLES, True)
    circles = {r["clip"]: {k: float(r[k]) for k in ("cx", "cy", "r")}
               for r in csv.DictReader(raw.decode().splitlines()) if r["method"] != "none"}
    if sum(f["clip"] in circles for f in load_frames()) != 172:
        raise ValueError("Frozen radial coverage mismatch")
    return hashes[0], circles


class FrameInputs:
    """Decode only verified bytes and bind runner frame identities to frozen rows."""

    def __init__(self, frames, hashes, root=DATA):
        self.root = Path(root).resolve(strict=True)
        self.frames = tuple(frames)
        self.by_id = {f["sample_id"]: f for f in self.frames}
        self.hashes = hashes

    def _bytes(self, name, expected):
        path = (self.root / name).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError("Source path escapes the dataset root")
        return frozen_bytes(path, expected)

    def _decode(self, frame):
        clip = frame["clip"]
        roi_name = f"ROI_maps/{clip}.png"
        annotation = f"annotations/{clip}.json"
        self._bytes(annotation, self.hashes[annotation])
        raw_image = self._bytes(frame["file_name"], frame["image_sha256"])
        raw_roi = self._bytes(roi_name, self.hashes[roi_name])
        image = cv2.imdecode(np.frombuffer(raw_image, np.uint8), cv2.IMREAD_COLOR)
        roi = cv2.imdecode(np.frombuffer(raw_roi, np.uint8), cv2.IMREAD_GRAYSCALE)
        shape = (frame["height"], frame["width"])
        if (image is None or image.shape != (*shape, 3) or image.dtype != np.uint8
                or roi is None or roi.shape != shape or roi.dtype != np.uint8):
            raise ValueError("Incorrect frozen image or ROI format")
        return image, roi

    def specs(self):
        for frame in self.frames:
            image, roi = self._decode(frame)
            yield FrameSpec(frame["sample_id"], frame["image_id"], pixel_digest(image), pixel_digest(roi))

    def load(self, spec):
        frame = self.by_id[spec.sample_id]
        if frame["image_id"] != spec.frame_id:
            raise ValueError("Incorrect frozen frame identity")
        return self._decode(frame)

    def provenance(self, circles):
        return dict(checkpoint_sha256=CHECKPOINT_SHA256, source_commit=SOURCE_COMMIT,
                    manifest_sha256=MANIFEST, gt_sha256=GT, circles_sha256=CIRCLES,
                    scoring_inputs_sha256=scoring_identity(self.frames, circles))


def scoring_identity(frames, circles):
    return digest(encode(dict(frames=frames, circles=circles)))


def check_identity(record_rows, clean_rows, *, atol=1e-6):
    """Compare retained native predictions in detector order and shared scoring flags."""
    ordered = lambda rows: sorted(rows, key=lambda row: row["detection_index"])
    if len(record_rows) != len(clean_rows):
        raise ValueError("Identity prediction count differs")
    for actual, expected in zip(ordered(record_rows), ordered(clean_rows), strict=True):
        a = [*actual["rotated_bbox"], actual["score"]]
        b = [*expected["rotated_bbox"], expected["score"]]
        if (any(actual[k] != expected[k] for k in ("detection_index", "rank", "exclusion"))
                or not all(math.isclose(x, y, rel_tol=0, abs_tol=atol) for x, y in zip(a, b, strict=True))):
            raise ValueError("Identity native predictions or scoring flags differ")


def analyze(run, frames, circles, *, reference_rows=None):
    """Pool complete paired cases. Undefined estimates remain None."""
    frames = tuple(frames)
    if run.provenance.get("scoring_inputs_sha256") != scoring_identity(frames, circles):
        raise ValueError("Scoring metadata differs from the run provenance")
    if [(f["sample_id"], f["image_id"]) for f in frames] != [
            (f.sample_id, f.frame_id) for f in run.frames]:
        raise ValueError("Scoring frame identity or order differs from run")
    models = run.config.conditions
    records = run.scoring_records()
    if reference_rows is not None:
        for record, reference in zip(records, reference_rows, strict=True):
            record["models"]["identity"] = reference
    metrics, differences, coverage = aggregate_paired(
        frames, records, circles, models, "identity",
        tuple((c, "modified") for c in models if c != "identity"),
    )
    for row in differences:
        clean, modified = row.pop("rapid"), row.pop("yolo")
        delta = row.pop("delta")
        delta = None if delta is None else -delta
        ci = row.pop("delta_ci")
        row.pop("role")
        row.update(condition=row.pop("baseline"), identity=clean, modified=modified,
                   delta_pp=None if delta is None else 100 * delta,
                   relative_pct=None if not clean or delta is None else 100 * delta / clean,
                   ci_pp=dict(low=None if ci["high"] is None else -100 * ci["high"],
                              high=None if ci["low"] is None else -100 * ci["low"],
                              finite=ci["finite"]))
    return dict(run_digest=run.run_digest, metrics=metrics, comparisons=differences, circle_coverage=coverage)


def write_analysis(run, frames, circles, *, reference_rows=None):
    """Publish deterministic JSON, CSV and overall recall SVG without overwriting."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    result = analyze(run, frames, circles, reference_rows=reference_rows)
    table = StringIO(newline="")
    fields = ("group", "key", "iou", "metric", "condition", "identity", "modified",
              "delta_pp", "relative_pct", "ci_low_pp", "ci_high_pp", "finite")
    writer = csv.DictWriter(table, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in result["comparisons"]:
        ci = row["ci_pp"]
        writer.writerow({**{k: row[k] for k in fields if k in row},
                         "ci_low_pp": ci["low"], "ci_high_pp": ci["high"], "finite": ci["finite"]})
    overall = [r for r in result["comparisons"] if r["group"] == "overall"
               and r["iou"] == .3 and r["metric"] == "recall" and r["delta_pp"] is not None]
    svg = BytesIO()
    with rc_context({"svg.hashsalt": "rapid-robustness", "svg.fonttype": "none"}):
        figure = Figure(figsize=(7, max(2.5, .35 * len(overall) + 1.5)), layout="constrained")
        ax = figure.subplots()
        for i, row in enumerate(overall):
            ci = row["ci_pp"]
            if ci["finite"]:
                ax.hlines(i, ci["low"], ci["high"])
            ax.plot(row["delta_pp"], i, "o", color="C0")
        ax.set_yticks(range(len(overall)), [r["condition"] for r in overall])
        ax.invert_yaxis()
        ax.axvline(0, color="gray", linewidth=.8)
        ax.set_xlabel("Recall change at IoU 0.30 (percentage points)")
        if not overall:
            ax.set_title("No defined overall recall comparisons")
        figure.savefig(svg, format="svg", metadata={"Date": None})
    for name, payload in (("statistics.json", encode(result)), ("comparisons.csv", table.getvalue().encode()),
                          ("recall.svg", svg.getvalue())):
        path = run._path("analysis_v1", name)
        try:
            publish(path, payload)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Existing analysis differs: {path}")
    return result
