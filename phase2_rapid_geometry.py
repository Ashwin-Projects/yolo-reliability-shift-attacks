"""Map original-image RAPiD rows into Phase 2 common-box prediction records."""

import math

import numpy as np
import torch

from phase2_feasibility import in_roi, normalized_radius, rotated_to_aabb


def scoring_predictions(detections, *, sample_id, width, height, roi):
    """Return all rows in detector order. Apply comparison_rows before evaluation.

    bbox is clipped pixel xywh. corners are unclipped and ordered as in RAPiD
    xywha2vertex (local TL, TR, BR, BL). radius uses the feasibility scorer's
    half-diagonal convention; clip-specific circle analysis is a separate step.
    """
    if (not isinstance(roi, np.ndarray) or roi.dtype != np.uint8
            or roi.shape != (height, width) or min(width, height) <= 0):
        raise ValueError("Expected an image-sized, nonempty uint8 grayscale ROI")
    if (not isinstance(detections, torch.Tensor) or not detections.is_floating_point()
            or detections.ndim != 2 or detections.shape[1] != 6):
        raise ValueError("Expected a floating-point (N, 6) RAPiD tensor")

    records = []
    for index, row in enumerate(detections.tolist()):
        cx, cy, w, h, degrees, score = row
        if not all(map(math.isfinite, row)) or min(w, h) <= 0 or not 0 <= score <= 1:
            raise ValueError(f"Invalid RAPiD detection at row {index}: {row}")
        bbox = rotated_to_aabb(row[:5], width, height, allow_empty=True)
        theta = math.radians(degrees)
        c, s = math.cos(theta), math.sin(theta)
        corners = [[cx + a*c - b*s, cy + a*s + b*c]
                   for a, b in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2))]
        x, y, bw, bh = bbox
        mx, my = x + bw / 2, y + bh / 2
        records.append(dict(sample_id=sample_id, rotated_bbox=row[:5], corners=corners,
                            bbox=bbox, score=score, roi_valid=in_roi(roi, mx, my),
                            radius=normalized_radius(mx, my, width, height)))
    return records


def comparison_rows(records):
    """Assign a common post-NMS budget before spatial exclusions; retain every raw row."""
    ranked = sorted(enumerate(records), key=lambda item: -item[1]["score"])
    for rank, (index, row) in enumerate(ranked, 1):
        reason = None
        if row["score"] < 0.001:
            reason = "below_floor"
        elif rank > 300:
            reason = "over_cap"
        elif min(row["bbox"][2:]) <= 0:
            reason = "outside_image"
        elif not row["roi_valid"]:
            reason = "outside_roi"
        yield dict(row, detection_index=index, rank=rank, exclusion=reason)
