"""Synthetic-capable runner for predetermined, non-adaptive image conditions."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import re
import time
from uuid import uuid4

import cv2
import numpy as np
import torch

from corruptions import _to_uint8, jpeg
from phase2_rapid_geometry import comparison_rows, scoring_predictions
from phase2_rapid_run import encode, publish


PROTOCOL = "draft-0.2"
SCHEMA = 1
CONDITIONS = {
    "identity": ("identity", None),
    "noise-2": ("noise", 2),
    "noise-8": ("noise", 8),
    "blur-1": ("blur", (1, 7)),
    "blur-2": ("blur", (2, 13)),
    "brightness-08": ("brightness", .8),
    "brightness-12": ("brightness", 1.2),
    "contrast-08": ("contrast", .8),
    "contrast-12": ("contrast", 1.2),
    "jpeg-90": ("jpeg", 90),
    "jpeg-50": ("jpeg", 50),
}
LABEL = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
HEX = re.compile(r"[0-9a-f]{64}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pixel_digest(pixels):
    """Identify the decoded shape, dtype and pixels, regardless of strides."""
    return digest(encode([pixels.shape, pixels.dtype.str]) + pixels.tobytes())


@dataclass(frozen=True)
class FrameSpec:
    sample_id: int
    frame_id: str
    image_digest: str
    roi_digest: str


@dataclass(frozen=True)
class ExperimentConfig:
    run_id: str
    dataset_id: str
    detector_id: str
    conditions: tuple[str, ...] = tuple(CONDITIONS)
    seed: int = 2026
    protocol: str = PROTOCOL

    def __post_init__(self):
        if self.protocol not in (PROTOCOL, "yolo11n-v1"):
            raise ValueError("Unknown robustness protocol")
        labels = (self.run_id, self.dataset_id, self.detector_id)
        if not all(isinstance(x, str) and LABEL.fullmatch(x) for x in labels):
            raise ValueError("Expected safe lowercase run, dataset and detector identifiers")
        if (type(self.conditions) is not tuple or
                any(not isinstance(c, str) or c not in CONDITIONS for c in self.conditions) or
                len(set(self.conditions)) != len(self.conditions) or "identity" not in self.conditions):
            raise ValueError("Expected unique known conditions including identity")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("Expected an unsigned 64-bit seed")


def _is_image(image):
    return (isinstance(image, np.ndarray) and image.dtype == np.uint8
            and image.ndim == 3 and image.shape[2] == 3 and image.size > 0)


def transform(image, condition, frame_id, seed, *, protocol=PROTOCOL):
    """Transform an original-resolution BGR uint8 frame for the existing adapter."""
    if not _is_image(image):
        raise ValueError("Expected a nonempty BGR uint8 image")
    family, value = CONDITIONS[condition]
    if family == "identity":
        result = image.copy()
    elif family == "noise":
        key = encode([protocol, condition, frame_id, seed])
        rng = np.random.Generator(np.random.PCG64(int(digest(key), 16)))
        noise = rng.normal(0, value, size=image.shape).astype(np.float32)
        result = _to_uint8(image.astype(np.float32) + noise)
    elif family == "blur":
        sigma, kernel = value
        result = cv2.GaussianBlur(image, (kernel, kernel), sigma, sigmaY=sigma,
                                  borderType=cv2.BORDER_REFLECT_101)
    elif family == "brightness":
        result = _to_uint8(image.astype(np.float32) * value)
    elif family == "contrast":
        result = _to_uint8((image.astype(np.float32) - 127.5) * value + 127.5)
    else:
        result = jpeg(image, value)
    if not _is_image(result) or result.shape != image.shape:
        raise ValueError("Transformation changed image format or dimensions")
    return result


class Run:
    """Run one detector over paired frames. Callbacks own decoding and inference."""

    def __init__(self, workspace, config, frames, *, provenance=None):
        self.config = config
        self.frames = tuple(frames)
        self._provenance = encode({} if provenance is None else provenance)
        if (not self.frames or any(
                not isinstance(f, FrameSpec) or type(f.sample_id) is not int or
                f.sample_id <= 0 or not isinstance(f.frame_id, str) or not f.frame_id or
                not all(isinstance(x, str) and HEX.fullmatch(x)
                        for x in (f.image_digest, f.roi_digest)) for f in self.frames)
                or len({f.sample_id for f in self.frames}) != len(self.frames)
                or len({f.frame_id for f in self.frames}) != len(self.frames)):
            raise ValueError("Expected a nonempty ordered manifest with unique frame IDs and pixel hashes")
        self.root = Path(workspace).resolve(strict=True)
        if any(tuple(p.name.lower() for p in (parent.parent.parent, parent.parent, parent))
               == ("results", "phase2_rapid", "full_v1")
               for parent in (self.root, *self.root.parents)):
            raise ValueError("Workspace is inside the protected baseline")
        study = "phase2_yolo11n" if config.protocol == "yolo11n-v1" else "phase2_rapid"
        self.relative = Path("results") / study / "robustness_v1" / f"run-{config.run_id}"
        metadata = dict(schema=SCHEMA, protocol=config.protocol, config=asdict(config),
                        provenance=self.provenance,
                        conditions={c: CONDITIONS[c] for c in config.conditions},
                        manifest=[asdict(f) for f in self.frames],
                        implementation={name: digest(Path(__file__).with_name(name).read_bytes())
                                        for name in (Path(__file__).name, "corruptions.py",
                                                     "phase2_rapid.py", "phase2_rapid_run.py",
                                                     "phase2_rapid_robustness_analysis.py",
                                                     "phase2_rapid_geometry.py",
                                                     "phase2_feasibility.py")},
                        python=platform.python_version(),
                        opencv=cv2.__version__, opencv_build=digest(cv2.getBuildInformation().encode()),
                        numpy=np.__version__, torch=str(torch.__version__))
        raw = encode(metadata)
        self.run_digest = digest(raw)
        manifest = self._path("manifest.json")
        if not manifest.exists():
            try:
                publish(manifest, raw)
            except FileExistsError:
                pass
        if manifest.read_bytes() != raw:
            raise ValueError(f"Incompatible run manifest: {manifest}")

    @property
    def provenance(self):
        return json.loads(self._provenance)

    def _path(self, *parts):
        path = self.root / self.relative / Path(*parts)
        # Reject redirected paths anywhere below the workspace, including junctions.
        if path.resolve() != path:
            raise ValueError(f"Redirected result path: {path}")
        return path

    def _read(self, frame, condition):
        path = self._path("frames", condition, f"{frame.sample_id}.json")
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            packet = json.loads(raw)
            record = packet["record"]
            if (packet["sha256"] != digest(encode(record))
                    or record["run_digest"] != self.run_digest
                    or record["frame"] != asdict(frame) or record["condition"] != condition
                    or record["status"] != "complete" or not isinstance(record["rows"], list)):
                raise ValueError("Record integrity or identity mismatch")
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid completed result: {path}") from exc
        return record

    def execute(self, load, predict, *, score=scoring_predictions, progress=None):
        """Retry failed or absent pairs. Keep each failure and each successful result."""
        counts = dict(completed=0, resumed=0, failed=0)
        for frame in self.frames:
            if progress is not None:
                progress(counts)
            pending = []
            for condition in self.config.conditions:
                if self._read(frame, condition) is None:
                    pending.append(condition)
                else:
                    counts["resumed"] += 1
            if not pending:
                continue
            image = roi = None
            for condition in pending:
                start = time.perf_counter()
                stage = "input"
                record = dict(run_digest=self.run_digest, frame=asdict(frame), condition=condition)
                try:
                    if image is None:
                        candidate, mask = load(frame)
                        if (not _is_image(candidate) or not isinstance(mask, np.ndarray)
                                or mask.dtype != np.uint8 or mask.shape != candidate.shape[:2]
                                or pixel_digest(candidate) != frame.image_digest
                                or pixel_digest(mask) != frame.roi_digest):
                            raise ValueError("Input format or manifest pixel digest mismatch")
                        image, roi = candidate, mask
                    stage = "transform"
                    modified = transform(image, condition, frame.frame_id, self.config.seed,
                                         protocol=self.config.protocol)
                    modified_digest = pixel_digest(modified)
                    stage = "predict"
                    detections = predict(modified)
                    stage = "scoring"
                    rows = list(comparison_rows(score(
                        detections, sample_id=frame.sample_id,
                        width=image.shape[1], height=image.shape[0], roi=roi)))
                    record.update(status="complete", rows=rows, image_digest=modified_digest,
                                  elapsed_seconds=time.perf_counter() - start)
                    payload = encode(dict(record=record, sha256=digest(encode(record))))
                except Exception as exc:
                    record.update(status="failed", stage=stage, error_type=type(exc).__name__,
                                  message=str(exc), elapsed_seconds=time.perf_counter() - start)
                    publish(self._path("failures", condition, f"{frame.sample_id}-{uuid4().hex}.json"),
                            encode(record))
                    counts["failed"] += 1
                    continue
                try:
                    publish(self._path("frames", condition, f"{frame.sample_id}.json"), payload)
                except FileExistsError:
                    if self._read(frame, condition) is None:
                        raise
                    counts["resumed"] += 1
                else:
                    counts["completed"] += 1
        return counts

    def scoring_records(self):
        """Return complete manifest-ordered records for the frozen prepare/pooled helpers."""
        records = []
        for frame in self.frames:
            rows = {}
            for condition in self.config.conditions:
                record = self._read(frame, condition)
                if record is None:
                    raise ValueError(f"Incomplete run at {frame.frame_id}/{condition}")
                rows[condition] = record["rows"]
            records.append(dict(models=rows))
        return records
