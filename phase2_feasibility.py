"""CPU YOLO11n feasibility on WEPDTOF; see docs/PHASE2_FEASIBILITY_DESIGN.md."""
import collections
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BIN_NAMES = ["[0,0.33)", "[0.33,0.66)", "[0.66,1]"]
ARCHIVE_SHA256 = "21ab06344133d079ffae9b98b5836d9cdd7f01161ead533367b8986dc7f0c048"


def rotated_to_aabb(box, width, height, *, allow_empty=False):
    cx, cy, w, h, degrees = box
    if not all(math.isfinite(v) for v in box) or min(w, h) <= 0:
        raise ValueError(f"Invalid rotated box: {box}")
    c, s = abs(math.cos(math.radians(degrees))), abs(math.sin(math.radians(degrees)))
    bw, bh = w * c + h * s, w * s + h * c
    x1, y1 = min(width, max(0., cx - bw / 2)), min(height, max(0., cy - bh / 2))
    x2, y2 = max(0., min(float(width), cx + bw / 2)), max(0., min(float(height), cy + bh / 2))
    if not allow_empty and (x2 <= x1 or y2 <= y1):
        raise ValueError(f"Box lies outside image: {box}")
    return [x1, y1, x2 - x1, y2 - y1]


def normalized_radius(cx, cy, width, height):
    return math.hypot(cx - width / 2, cy - height / 2) / math.hypot(width / 2, height / 2)


def radial_bin(radius):
    if not math.isfinite(radius) or not 0 <= radius <= 1 + 1e-12:
        raise ValueError(f"Invalid normalized radius: {radius}")
    return 0 if radius < .33 else 1 if radius < .66 else 2


def in_roi(mask, cx, cy):
    h, w = mask.shape
    return bool(0 <= cx < w and 0 <= cy < h and mask[int(cy), int(cx)] != 0)


def _quotas(n, keys, rng):
    quotas = dict.fromkeys(keys, n // len(keys))
    remainder = n % len(keys)
    if remainder:
        for i in rng.permutation(len(keys))[:remainder]:
            quotas[keys[i]] += 1
    return quotas


def sample_frames(frames, n=200, seed=0):
    if not 0 < n <= len(frames):
        raise ValueError(f"Need {n} unique frames, available: {len(frames)}")
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set()
    for f in frames:
        key = (f['clip'], f['frame_index'])
        if key in seen:
            raise ValueError(f"Duplicate frame key: {key}")
        seen.add(key)
        grouped[f['scene']][f['clip']].append(f)
    rng = np.random.default_rng(seed)
    scenes = sorted(grouped)
    scene_q = _quotas(n, scenes, rng)
    selected = {}
    for scene in scenes:
        clips = sorted(grouped[scene])
        clip_q = _quotas(scene_q[scene], clips, rng)
        for clip in clips:
            candidates = sorted(grouped[scene][clip], key=lambda f: f['frame_index'])
            q = clip_q[clip]
            if q > len(candidates):
                raise ValueError(f"Clip {clip}: {q} frames required, only {len(candidates)} available")
            if q:
                strata = np.array_split(np.arange(len(candidates)), q)
                selected[clip] = [dict(candidates[int(rng.choice(s))]) for s in strata]
    result = []
    for i in range(max(map(len, selected.values()))):
        for clip in sorted(selected):
            if i < len(selected[clip]):
                result.append({**selected[clip][i], 'sample_id': len(result) + 1})
    return result


def _ious(box, boxes):
    if not boxes:
        return np.empty(0)
    x, y, w, h = box
    b = np.asarray(boxes, dtype=float)
    overlap = np.maximum(0, np.minimum(x + w, b[:, 0] + b[:, 2]) - np.maximum(x, b[:, 0]))
    overlap *= np.maximum(0, np.minimum(y + h, b[:, 1] + b[:, 3]) - np.maximum(y, b[:, 1]))
    return overlap / np.maximum(w * h + b[:, 2] * b[:, 3] - overlap, 1e-12)


def _summarize(scored, n_gt):
    scored = sorted(scored, key=lambda r: -r['score'])
    high = [r for r in scored if r['score'] >= .25]
    tp = sum(r['tp'] for r in high)
    fp = len(high) - tp
    ap = math.nan
    if n_gt:
        ap = 0.
        if scored:
            tp_curve = np.cumsum([r['tp'] for r in scored])
            recall = tp_curve / n_gt
            precision = tp_curve / np.arange(1, len(scored) + 1)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            indices = np.searchsorted(recall, np.arange(101) / 100, side='left')
            ap = float(sum(envelope[i] if i < len(envelope) else 0. for i in indices) / 101)
    return dict(n_gt=int(n_gt), n_tp=int(tp), n_fp=int(fp),
                recall=tp / n_gt if n_gt else math.nan,
                precision=tp / (tp + fp) if tp + fp else math.nan, ap=ap,
                n_tp_ap=int(sum(r['tp'] for r in scored)),
                n_fp_ap=int(sum(not r['tp'] for r in scored)))


def match_detections(frames, predictions, iou_threshold):
    """Globally match first, then attribute TP to GT bins and FP to prediction bins."""
    by_frame = collections.defaultdict(list)
    valid_ids = {f['sample_id'] for f in frames}
    for d in predictions:
        if d['sample_id'] not in valid_ids:
            raise ValueError(f"Unknown prediction frame: {d['sample_id']}")
        if d['score'] >= .001:
            by_frame[d['sample_id']].append(d)
    scored, gt_bins = [], [0, 0, 0]
    for f in frames:
        gts = f['gts']
        for gt in gts:
            gt_bins[radial_bin(gt['radius'])] += 1
        used = np.zeros(len(gts), dtype=bool)
        for d in sorted(by_frame[f['sample_id']], key=lambda d: -d['score']):
            ious = _ious(d['bbox'], [g['bbox'] for g in gts])
            ious[used] = -1
            best = int(np.argmax(ious)) if len(ious) else -1
            tp = best >= 0 and ious[best] >= iou_threshold
            if tp:
                used[best] = True
            radius = gts[best]['radius'] if tp else d['radius']
            scored.append(dict(score=d['score'], tp=bool(tp), bin=radial_bin(radius)))
    return scored, gt_bins


def evaluate(frames, predictions, iou_threshold):
    scored, gt_bins = match_detections(frames, predictions, iou_threshold)
    overall = _summarize(scored, sum(gt_bins))
    bins = [_summarize([r for r in scored if r['bin'] == i], n) for i, n in enumerate(gt_bins)]
    return overall, bins


def usable(rows):
    return any(r['iou_threshold'] == .3 and r['recall'] >= .5 for r in rows)


def prediction_settings():
    # Ultralytics NMS uses strict >; use the float32 predecessor to keep score == .001.
    cutoff = float(np.nextafter(np.float32(.001), np.float32(-np.inf)))
    return dict(device='cpu', half=False, conf=cutoff, iou=.7, max_det=300,
                augment=False, rect=True, classes=[0], batch=1)


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_dataset(root):
    root = Path(root).resolve()
    annotation_files = sorted((root / 'annotations').glob('*.json'))
    if not annotation_files:
        raise FileNotFoundError(f"No WEPDTOF annotations under {root}")
    frames, hashes, clip_counts = [], {}, {}
    for path in annotation_files:
        clip = path.stem
        scene = clip[:-2] if clip in ('jewelry_store_2', 'large_office_2') else clip
        roi_path = root / 'ROI_maps' / f'{clip}.png'
        if not roi_path.is_file():
            raise FileNotFoundError(roi_path)
        roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
        if roi is None:
            raise ValueError(f"Unreadable ROI: {roi_path}")
        for p in (path, roi_path):
            hashes[p.relative_to(root).as_posix()] = sha256(p)
        dataset = json.loads(path.read_text(encoding='utf-8'))
        images = {im['id']: im for im in dataset['images']}
        if len(images) != len(dataset['images']):
            raise ValueError(f"Duplicate image IDs in {path}")
        annotations = collections.defaultdict(list)
        for index, ann in enumerate(dataset['annotations']):
            if ann['image_id'] not in images or ann['category_id'] != 1 or ann.get('iscrowd', 0):
                raise ValueError(f"Unexpected annotation in {path}: {index}")
            annotations[ann['image_id']].append((index, ann))
        for image_id, im in images.items():
            width, height = im['width'], im['height']
            if roi.shape != (height, width):
                raise ValueError(f"ROI/image size mismatch: {clip}/{image_id}")
            image_path = (root / 'frames' / clip / im['file_name']).resolve()
            if not image_path.is_relative_to(root) or not image_path.is_file():
                raise FileNotFoundError(image_path)
            gts, ignored = [], 0
            for index, ann in annotations[image_id]:
                box = ann['bbox']
                if not in_roi(roi, box[0], box[1]):
                    ignored += 1
                    continue
                gts.append(dict(annotation_index=index, bbox=rotated_to_aabb(box, width, height),
                                rotated_bbox=box, radius=normalized_radius(box[0], box[1], width, height)))
            frames.append(dict(scene=scene, clip=clip, image_id=image_id,
                               frame_index=int(im['file_name'].rsplit('_', 1)[1].split('.')[0]),
                               file_name=image_path.relative_to(root).as_posix(),
                               width=width, height=height, gts=gts, n_ignored_roi_gt=ignored))
        clip_counts[clip] = len(images)
    return frames, dict(input_hashes=hashes, clip_frame_counts=clip_counts,
                        scene_clips={s: sorted({f['clip'] for f in frames if f['scene'] == s})
                                     for s in sorted({f['scene'] for f in frames})})


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _visualizations(root, out, frames, predictions):
    eligible = [f for f in frames if f['gts']]
    center = sorted(eligible, key=lambda f: min(g['radius'] for g in f['gts']))[:3]
    used = {f['sample_id'] for f in center}
    edge = sorted([f for f in eligible if f['sample_id'] not in used],
                  key=lambda f: -max(g['radius'] for g in f['gts']))[:3]
    output = []
    (out / 'vis').mkdir(exist_ok=True)
    for group, group_frames in [('center', center), ('edge', edge)]:
        for rank, frame in enumerate(group_frames, 1):
            src = cv2.imread(str(root / frame['file_name']))
            tiles = []
            for size in (640, 1024):
                tile = src.copy()
                for gt in frame['gts']:
                    x, y, w, h = gt['bbox']
                    cv2.rectangle(tile, (round(x), round(y)), (round(x + w), round(y + h)), (0, 255, 0), 3)
                for pred in predictions[size]:
                    if pred['sample_id'] != frame['sample_id'] or pred['score'] < .25 or not pred['roi_valid']:
                        continue
                    x, y, w, h = pred['bbox']
                    cv2.rectangle(tile, (round(x), round(y)), (round(x + w), round(y + h)), (0, 0, 255), 3)
                    cv2.putText(tile, f"{pred['score']:.2f}", (round(x), max(20, round(y) - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
                # Labels occupy a separate strip; the image geometry is unchanged.
                strip = np.full((55, tile.shape[1], 3), 35, dtype=np.uint8)
                cv2.putText(strip, f"{frame['image_id']}  imgsz={size}  GT green / predictions red",
                            (12, 35), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
                tiles.append(np.vstack([strip, tile]))
            name = f"vis/{group}_{rank}_{frame['image_id']}.jpg"
            if not cv2.imwrite(str(out / name), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(f"Cannot save visualization {name}")
            output.append(dict(path=name, group=group, sample_id=frame['sample_id'],
                               image_id=frame['image_id'], min_gt_radius=min(g['radius'] for g in frame['gts']),
                               max_gt_radius=max(g['radius'] for g in frame['gts'])))
    if len(eligible) >= 6 and len(output) != 6:
        raise RuntimeError('Expected six distinct visualization frames')
    return output


def run(limit=None, force=False):
    import pandas as pd
    import torch
    import config
    import infer

    if limit is not None and not 0 < limit <= 200:
        raise ValueError('--limit must be between 1 and 200')
    if config.DEVICE != 'cpu':
        raise ValueError('Phase 2 feasibility is CPU-only')
    start = time.perf_counter()
    root = config.DATA_DIR / 'WEPDTOF'
    archive_hash = sha256(root / 'WEPDTOF.zip')
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError('WEPDTOF archive hash differs from the documented release')
    frames, inputs = load_dataset(root)
    if len(frames) != 10463 or len(inputs['clip_frame_counts']) != 16 or len(inputs['scene_clips']) != 14:
        raise ValueError('WEPDTOF release counts differ from the documented dataset')
    selected = sample_frames(frames)
    if limit is not None:
        selected = selected[:limit]
    out = config.RESULTS_DIR / 'phase2'
    if limit is not None:
        out = out / f'smoke_limit{limit}'
    out.mkdir(parents=True, exist_ok=True)
    messages = []

    def log(message):
        print(message, flush=True)
        messages.append(message)
        (out / 'run.log').write_text('\n'.join(messages) + '\n', encoding='utf-8')

    log(f"WEPDTOF: {len(selected)} frames, {len(inputs['scene_clips'])} available scenes, CPU only")
    sample_table = []
    for frame in selected:
        frame['image_sha256'] = sha256(root / frame['file_name'])
        sample_table.append({k: v for k, v in frame.items() if k != 'gts'})
    pd.DataFrame(sample_table).to_csv(out / 'selected_frames.csv', index=False)
    _write_json(out / 'ground_truth.json', selected)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    infer.set_seed(0)
    versions = {name: importlib.metadata.version(name)
                for name in ('numpy', 'pandas', 'torch', 'ultralytics', 'opencv-python')}
    weights = config.WEIGHTS_DIR / config.MODEL_WEIGHTS
    settings = prediction_settings()
    meta = dict(run_label='SMOKE ONLY' if limit is not None else 'FEASIBILITY',
                dataset='WEPDTOF', archive_sha256=archive_hash, sample_seed=0,
                n_frames=len(selected), available_frames=len(frames), **inputs,
                weights_sha256=sha256(weights), packages=versions, cpu_threads=torch.get_num_threads(),
                settings=settings, radius_center='image center', radius_normalization='image half-diagonal',
                design_sha256=sha256(config.ROOT / 'docs/PHASE2_FEASIBILITY_DESIGN.md'),
                scene_sample_counts=dict(collections.Counter(f['scene'] for f in selected)),
                clip_sample_counts=dict(collections.Counter(f['clip'] for f in selected)),
                python=sys.version,
                sample_sha256=sha256(out / 'ground_truth.json'))
    all_predictions, inference_times, model = {}, {}, None
    for size in (640, 1024):
        cache = out / f'predictions_{size}.json'
        key = dict(sample_sha256=meta['sample_sha256'], weights_sha256=meta['weights_sha256'],
                   settings={**settings, 'imgsz': size}, packages=versions,
                   input_hashes=inputs['input_hashes'], cpu_threads=meta['cpu_threads'])
        cached = json.loads(cache.read_text()) if cache.exists() and not force else None
        if cached and cached['meta'] == key:
            preds, elapsed = cached['detections'], cached['inference_seconds']
            log(f"imgsz={size}: reused matching prediction cache")
        else:
            if model is None:
                model = infer.load_model().to('cpu')
                model.model.float()
            preds, times = [], []
            rois = {}
            for index, frame in enumerate(selected, 1):
                image = cv2.imread(str(root / frame['file_name']))
                if image is None or image.shape[:2] != (frame['height'], frame['width']):
                    raise ValueError(f"Unreadable or dimension-mismatched image: {frame['file_name']}")
                if frame['clip'] not in rois:
                    rois[frame['clip']] = cv2.imread(str(root / 'ROI_maps' / f"{frame['clip']}.png"),
                                                   cv2.IMREAD_GRAYSCALE)
                tic = time.perf_counter()
                result = model.predict(image, imgsz=size, verbose=False, **settings)[0]
                times.append(time.perf_counter() - tic)
                for coords, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                    if float(score) < .001:
                        continue
                    x1, y1, x2, y2 = map(float, coords)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    preds.append(dict(sample_id=frame['sample_id'], bbox=[x1, y1, x2 - x1, y2 - y1],
                                      score=float(score), radius=normalized_radius(cx, cy, frame['width'], frame['height']),
                                      roi_valid=in_roi(rois[frame['clip']], cx, cy)))
                if index % 10 == 0 or index == len(selected):
                    log(f"imgsz={size}: {index}/{len(selected)} frames, {sum(times):.2f} inference seconds")
            elapsed = sum(times)
            _write_json(cache, dict(meta=key, detections=preds, inference_seconds=elapsed,
                                   per_frame_seconds=times))
        all_predictions[size], inference_times[str(size)] = preds, elapsed
    overall_rows, radius_rows = [], []
    for size, preds in all_predictions.items():
        valid = [d for d in preds if d['roi_valid']]
        for threshold in (.5, .3):
            overall, bins = evaluate(selected, valid, threshold)
            common = dict(imgsz=size, iou_threshold=threshold, conf_threshold=.25, ap_conf_min=.001,
                          ap_name='AP50' if threshold == .5 else 'AP30', n_frames=len(selected),
                          run_label=meta['run_label'])
            overall_rows.append({**common, **overall, 'n_ignored_roi_gt': sum(f['n_ignored_roi_gt'] for f in selected),
                                 'n_ignored_roi_pred_025': sum(not d['roi_valid'] and d['score'] >= .25 for d in preds),
                                 'n_ignored_roi_pred_001': len(preds) - len(valid)})
            for label, row in zip(BIN_NAMES, bins):
                radius_rows.append({**common, 'radius_bin': label, **row})
            for k in ('n_gt', 'n_tp', 'n_fp', 'n_tp_ap', 'n_fp_ap'):
                if overall[k] != sum(b[k] for b in bins):
                    raise AssertionError(f'Radial counts do not reconcile: {k}')
    pd.DataFrame(overall_rows).to_csv(out / 'feasibility.csv', index=False)
    pd.DataFrame(radius_rows).to_csv(out / 'feasibility_by_radius.csv', index=False)
    if limit is None:
        decision = ('YOLO11n is usable for Phase 2' if usable(overall_rows)
                    else 'Phase 2 must use a fisheye-specific detector (RAPiD)')
    else:
        decision = 'SMOKE ONLY: no feasibility decision'
    _write_json(out / 'decision.json', dict(decision=decision, n_frames=len(selected),
                                          run_label=meta['run_label'],
                                          recall_iou_030={str(r['imgsz']): r['recall'] for r in overall_rows
                                                          if r['iou_threshold'] == .3}))
    meta['visualizations'] = _visualizations(root, out, selected, all_predictions)
    meta['inference_seconds'] = inference_times
    meta['total_wall_seconds'] = time.perf_counter() - start
    _write_json(out / 'metadata.json', meta)
    log(pd.DataFrame(overall_rows).to_string(index=False))
    log(f"Decision: {decision}")
    log(f"Total wall time: {meta['total_wall_seconds']:.3f} seconds; outputs: {out}")
    return overall_rows, radius_rows, meta
