"""CPU inference on original Phase 2 OpenCV frames using a pinned RAPiD checkout."""

import hashlib
import logging
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import torch


SOURCE_COMMIT = "3e55294e0e419166bf152a15271c6b2fbd75b5cd"
CHECKPOINT = "pL1_MWHB1024_Mar11_4000.ckpt"
CHECKPOINT_SHA256 = "9da85a06000d66856c43c0b10629b35eedde09b0d91f5544478c6a4833a4813e"
SCORE_FLOOR = 0.001


class RapidAdapter:
    """Load once with an external source directory and optional checkpoint path."""

    def __init__(self, source_dir, checkpoint_path=None):
        source = Path(source_dir).resolve(strict=True)
        checkpoint = (Path(checkpoint_path) if checkpoint_path is not None
                      else source / "weights" / CHECKPOINT).resolve(strict=True)
        git = ["git", "-C", str(source)]
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if revision != SOURCE_COMMIT:
            raise ValueError(f"Unexpected RAPiD source revision {revision}")
        subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "api.py", "models", "utils"],
                       check=True)
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != CHECKPOINT_SHA256:
            raise ValueError(f"Unexpected RAPiD checkpoint SHA-256 {digest}")

        # The official API uses absolute imports under these generic module names.
        for name, module in sys.modules.copy().items():
            if name.split(".")[0] in {"api", "models", "utils"}:
                origin = getattr(module, "__file__", None)
                if not origin or not Path(origin).resolve().is_relative_to(source):
                    raise ImportError(f"{name} already loaded from outside {source}")
        old_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(source))
        try:
            from api import Detector
            self.detector = Detector(model_name="rapid", weights_path=str(checkpoint),
                                     use_cuda=False, input_size=1024, conf_thres=SCORE_FLOOR)
        finally:
            sys.path.remove(str(source))
            sys.dont_write_bytecode = old_bytecode
        logging.getLogger(__name__).info(
            "RAPiD source=%s revision=%s checkpoint=%s sha256=%s device=cpu "
            "input_size=1024 score_floor=%s rotated_nms_iou=0.45 pre_nms_top_k=1000 "
            "post_nms_cap=none", source, revision, checkpoint, digest, SCORE_FLOOR)

    def predict(self, image):
        """Return an (N, 6) tensor of original-pixel cx, cy, w, h, degrees, score."""
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or not image.size):
            raise ValueError("Expected a nonempty H x W x 3 uint8 BGR frame")
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        rows = self.detector.detect_one(pil_img=rgb, visualize=False)
        if (not isinstance(rows, torch.Tensor) or not rows.is_floating_point()
                or rows.ndim != 2 or rows.shape[1] != 6):
            raise ValueError("Expected a floating-point RAPiD tensor of shape (N, 6)")
        if not torch.isfinite(rows).all():
            raise ValueError("Nonfinite RAPiD detection")
        if (rows[:, 2:4] <= 0).any():
            raise ValueError("Nonpositive RAPiD detection dimensions")
        if ((rows[:, 5] < SCORE_FLOOR) | (rows[:, 5] > 1)).any():
            raise ValueError("RAPiD confidence outside [0.001, 1]")
        return rows
