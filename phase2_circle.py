"""Descriptive (post hoc) per-radius table with radius normalised by the fisheye image circle.

Not pre-registered and not part of the feasibility decision. The pre-registered table
(results/phase2/feasibility_by_radius.csv) uses half-diagonal normalisation and is unchanged.
Method: docs/PHASE2_FEASIBILITY_RESULTS.md, section "Circle-radius normalisation".

Circle per clip:
1. The WEPDTOF ROI masks are not used: they trace annotation exclusions, not the lens circle.
2. Non-black region: the pixel-wise maximum of every k-th annotation-listed frame
   (k = max(1, n // 20)) in grayscale, thresholded at > 25, opened with a 5 x 5 kernel; largest
   connected component; its outer boundary points that are not on the image border.
3. Robust fit: least-squares (Kasa) circle fit, iteratively refitted on the points whose
   absolute residual is <= max(3 px, 2.5 x median residual). Accepted if inlier RMS <= 5 px.
4. Otherwise, fallback: centre = image centre, radius = median boundary-point distance.
   Accepted if the interquartile range of those distances is <= 0.16 x radius.
5. Otherwise, no circle is estimable and the clip is excluded from the circle table.
The thresholds in steps 3-4 were set after visual inspection of all 16 fits (post hoc).
"""
import json
import math

import cv2
import numpy as np

import phase2_feasibility as p2

GRAY_MIN = 25
OPEN_KERNEL = 5
N_STACK = 20
RMS_MAX_PX = 5.0
IQR_FRAC_MAX = 0.16
LABEL = "fisheye circle radius (descriptive, post hoc; not pre-registered)"


def _boundary_points(mask):
    """Outer boundary of the largest component, excluding points within 2 px of the image border."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        raise ValueError("No non-black region")
    big = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(contours, key=len)[:, 0, :].astype(float)
    h, w = mask.shape
    keep = (pts[:, 0] > 2) & (pts[:, 0] < w - 3) & (pts[:, 1] > 2) & (pts[:, 1] < h - 3)
    return pts[keep, 0], pts[keep, 1]


def _kasa(x, y):
    a_mat = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (a, b, c), *_ = np.linalg.lstsq(a_mat, x ** 2 + y ** 2, rcond=None)
    return float(a), float(b), float(math.sqrt(c + a ** 2 + b ** 2))


def fit_circle(mask):
    """Apply steps 2-5 to a binary non-black mask; returns a dict with method, cx, cy, r and quality."""
    h, w = mask.shape
    x, y = _boundary_points(mask)
    if len(x) < 10:
        return dict(method="none", cx=math.nan, cy=math.nan, r=math.nan, n_points=int(len(x)),
                    inlier_rms_px=math.nan, inlier_frac=math.nan, iqr_frac=math.nan)
    inl = np.ones(len(x), bool)
    for _ in range(20):
        a, b, r = _kasa(x[inl], y[inl])
        res = np.abs(np.hypot(x - a, y - b) - r)
        new = res <= max(3.0, 2.5 * float(np.median(res[inl])))
        if new.sum() < 10 or (new == inl).all():
            break
        inl = new
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))
    out = dict(n_points=int(len(x)), inlier_rms_px=rms, inlier_frac=float(inl.mean()))
    if rms <= RMS_MAX_PX:
        return dict(method="robust_fit", cx=a, cy=b, r=r, iqr_frac=math.nan, **out)
    cx, cy = w / 2, h / 2
    d = np.hypot(x - cx, y - cy)
    r0 = float(np.median(d))
    iqr_frac = float((np.percentile(d, 75) - np.percentile(d, 25)) / r0)
    if iqr_frac <= IQR_FRAC_MAX:
        return dict(method="centre_fixed", cx=cx, cy=cy, r=r0, iqr_frac=iqr_frac, **out)
    return dict(method="none", cx=math.nan, cy=math.nan, r=math.nan, iqr_frac=iqr_frac, **out)


def nonblack_mask(frames_gray):
    stack = np.max(np.stack(frames_gray), axis=0)
    kernel = np.ones((OPEN_KERNEL, OPEN_KERNEL), np.uint8)
    return cv2.morphologyEx((stack > GRAY_MIN).astype(np.uint8), cv2.MORPH_OPEN, kernel)


def circle_radius(cx, cy, circle):
    return math.hypot(cx - circle["cx"], cy - circle["cy"]) / circle["r"]


def estimate_circles(root):
    circles = {}
    for path in sorted((root / "annotations").glob("*.json")):
        clip = path.stem
        names = sorted(im["file_name"] for im in json.loads(path.read_text(encoding="utf-8"))["images"])
        step = max(1, len(names) // N_STACK)
        gray = [cv2.imread(str(root / "frames" / clip / n), cv2.IMREAD_GRAYSCALE) for n in names[::step]]
        if any(g is None for g in gray):
            raise FileNotFoundError(f"Unreadable frame in {clip}")
        h, w = gray[0].shape
        circles[clip] = dict(clip=clip, width=w, height=h, n_stack_frames=len(gray),
                             **fit_circle(nonblack_mask(gray)))
    return circles


def _overview(root, frames, circles, path):
    tiles = []
    for clip in sorted(circles):
        f = next(x for x in frames if x["clip"] == clip)
        im = cv2.imread(str(root / f["file_name"]))
        c = circles[clip]
        if c["method"] != "none":
            cv2.circle(im, (round(c["cx"]), round(c["cy"])), round(c["r"]), (0, 0, 255), max(2, im.shape[1] // 300))
            cv2.circle(im, (round(c["cx"]), round(c["cy"])), max(4, im.shape[1] // 200), (0, 0, 255), -1)
        im = cv2.resize(im, (320, round(320 * im.shape[0] / im.shape[1])))[:360]
        tile = np.zeros((385, 320, 3), np.uint8)
        tile[25:25 + im.shape[0]] = im
        cv2.putText(tile, f"{clip}: {c['method']}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Cannot save {path}")


def run():
    import pandas as pd
    import config

    root = config.DATA_DIR / "WEPDTOF"
    out = config.RESULTS_DIR / "phase2"
    frames, _ = p2.load_dataset(root)
    selected = p2.sample_frames(frames)
    saved = pd.read_csv(out / "selected_frames.csv")
    if [f["image_id"] for f in selected] != list(saved["image_id"]) or \
            [f["sample_id"] for f in selected] != list(saved["sample_id"]):
        raise ValueError("Rebuilt sample differs from results/phase2/selected_frames.csv")
    circles = estimate_circles(root)
    pd.DataFrame(list(circles.values())).to_csv(out / "circle_by_clip.csv", index=False)
    _overview(root, selected, circles, out / "vis" / "circle_fits.jpg")

    kept = [f for f in selected if circles[f["clip"]]["method"] != "none"]
    by_id = {f["sample_id"]: f for f in kept}
    excluded = sorted({f["clip"] for f in selected} - {f["clip"] for f in kept})
    n_gt_excluded = sum(len(f["gts"]) for f in selected if f["sample_id"] not in by_id)
    rows = []
    for size in (640, 1024):
        cache = json.loads((out / f"predictions_{size}.json").read_text())
        n_gt_over = n_pred_over = 0
        frames_c = []
        for f in kept:
            c = circles[f["clip"]]
            gts = []
            for g in f["gts"]:
                r = circle_radius(g["rotated_bbox"][0], g["rotated_bbox"][1], c)
                n_gt_over += r > 1
                gts.append({**g, "radius": min(r, 1.0)})
            frames_c.append({**f, "gts": gts})
        preds_c = []
        for d in cache["detections"]:
            if d["sample_id"] not in by_id or not d["roi_valid"]:
                continue
            c = circles[by_id[d["sample_id"]]["clip"]]
            x, y, w, h = d["bbox"]
            r = circle_radius(x + w / 2, y + h / 2, c)
            n_pred_over += r > 1 and d["score"] >= .25
            preds_c.append({**d, "radius": min(r, 1.0)})
        for threshold in (.5, .3):
            overall, bins = p2.evaluate(frames_c, preds_c, threshold)
            common = dict(normalisation=LABEL, imgsz=size, iou_threshold=threshold, conf_threshold=.25,
                          ap_conf_min=.001, ap_name="AP50" if threshold == .5 else "AP30",
                          n_frames=len(kept), n_clips=len({f["clip"] for f in kept}),
                          excluded_clips=";".join(excluded), n_gt_excluded=n_gt_excluded)
            rows.append({**common, "radius_bin": "all (included clips)", **overall,
                         "n_gt_r_over_1": n_gt_over, "n_pred_025_r_over_1": n_pred_over})
            for label, row in zip(p2.BIN_NAMES, bins):
                rows.append({**common, "radius_bin": label, **row})
            for k in ("n_gt", "n_tp", "n_fp", "n_tp_ap", "n_fp_ap"):
                if overall[k] != sum(b[k] for b in bins):
                    raise AssertionError(f"Circle-radius bins do not reconcile: {k}")
    pd.DataFrame(rows).to_csv(out / "feasibility_radius_circle.csv", index=False)
    print(pd.DataFrame(list(circles.values()))[["clip", "method", "cx", "cy", "r", "inlier_rms_px", "iqr_frac"]]
          .to_string(index=False))
    print(f"Excluded clips (no circle): {excluded}; GT excluded: {n_gt_excluded}")
    print(pd.DataFrame(rows)[["imgsz", "iou_threshold", "radius_bin", "n_gt", "n_tp", "n_fp", "recall",
                              "precision", "ap"]].to_string(index=False))
    return rows, circles
