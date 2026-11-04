# Phase 2 feasibility results: WEPDTOF and YOLO11n

Date: 2026-11-05. Design: [PHASE2_FEASIBILITY_DESIGN.md](PHASE2_FEASIBILITY_DESIGN.md), committed as `098f903` before implementation or inference. Dataset provenance: [PHASE2_DATASETS.md](PHASE2_DATASETS.md), commit `5329d74`. Implementation and verified runs: `4f93794`.

**Decision: Phase 2 must use a fisheye-specific detector (RAPiD).** RAPiD will be designed separately; it was not run here.

## Sample and scoring

The fixed seed-0 sample contains 200 unique annotated frames across 14 scenes and 16 clips, with 14-15 frames per scene. There are 1918 ROI-valid person boxes. The release contains 10,463 annotation-listed frames; the 81 unlisted JPEGs are not treated as empty annotated frames.

YOLO11n runs on CPU in float32 at input sizes 640 and 1024. Recall and precision use confidence >= 0.25. AP uses scores >= 0.001 and 101-point interpolation. AP50 is evaluated at IoU >= 0.50; the corresponding metric at IoU >= 0.30 is called AP30. All metric values below are percentages, rounded to four decimal places.

GT rotated body boxes are converted to enclosing axis-aligned boxes and clipped to the image. This approximation includes background and is not rotated-IoU evaluation. GT/prediction centers outside the published nonzero ROI masks are excluded. No selected GT was excluded by the ROI rule.

Radius is measured from the image center and divided by the half-diagonal; no calibrated circle center/radius is supplied. Matches are made globally before binning: TP uses matched GT radius, unmatched FP uses prediction-center radius. Undefined precision means there are no ROI-valid predictions at confidence >= 0.25 in that bin.

## Overall

| Input size | IoU | GT | TP | FP | Recall (%) | Precision (%) | AP metric | AP (%) |
|---|---|---|---|---|---|---|---|---|
| 640 | 0.50 | 1918 | 182 | 56 | 9.4891 | 76.4706 | AP50 | 24.1542 |
| 640 | 0.30 | 1918 | 216 | 22 | 11.2617 | 90.7563 | AP30 | 37.6337 |
| 1024 | 0.50 | 1918 | 290 | 112 | 15.1199 | 72.1393 | AP50 | 29.2311 |
| 1024 | 0.30 | 1918 | 357 | 45 | 18.6131 | 88.8060 | AP30 | 44.3014 |

The max_det = 300 cap truncated low-score boxes on 29 frames (640) and 23 frames (1024). Truncation can raise or lower AP, and its effect on AP was not measured; recall at confidence >= 0.25 and the decision are unaffected.

## By normalized radial distance (half-diagonal normalisation, as pre-registered)

**Note (added after the Codex audit):** these bins divide the distance from the image centre by the image half-diagonal, as pre-registered. On WEPDTOF's mostly non-square frames the fisheye rim lies at about 0.5-0.7 of the half-diagonal, so these bins do not represent center vs edge: [0.66,1] holds only 19 of 1918 people, and the periphery of the image circle falls in [0.33,0.66). The table is unchanged. A descriptive circle-radius table follows, and all future Phase 2 work uses circle-radius normalisation. The decision does not use any radial bin and is unaffected.

| Input size | IoU | Radius bin | GT | TP | FP | Recall (%) | Precision (%) | AP metric | AP (%) |
|---|---|---|---|---|---|---|---|---|---|
| 640 | 0.50 | [0,0.33) | 365 | 84 | 11 | 23.0137 | 88.4211 | AP50 | 52.1537 |
| 640 | 0.50 | [0.33,0.66) | 1534 | 98 | 45 | 6.3885 | 68.5315 | AP50 | 17.6406 |
| 640 | 0.50 | [0.66,1] | 19 | 0 | 0 | 0.0000 | undefined | AP50 | 13.0473 |
| 640 | 0.30 | [0,0.33) | 365 | 93 | 5 | 25.4795 | 94.8980 | AP30 | 67.0300 |
| 640 | 0.30 | [0.33,0.66) | 1534 | 123 | 17 | 8.0183 | 87.8571 | AP30 | 30.4869 |
| 640 | 0.30 | [0.66,1] | 19 | 0 | 0 | 0.0000 | undefined | AP30 | 13.0473 |
| 1024 | 0.50 | [0,0.33) | 365 | 124 | 41 | 33.9726 | 75.1515 | AP50 | 53.6946 |
| 1024 | 0.50 | [0.33,0.66) | 1534 | 166 | 71 | 10.8214 | 70.0422 | AP50 | 23.5404 |
| 1024 | 0.50 | [0.66,1] | 19 | 0 | 0 | 0.0000 | undefined | AP50 | 12.6791 |
| 1024 | 0.30 | [0,0.33) | 365 | 142 | 30 | 38.9041 | 82.5581 | AP30 | 70.7499 |
| 1024 | 0.30 | [0.33,0.66) | 1534 | 215 | 15 | 14.0156 | 93.4783 | AP30 | 38.1827 |
| 1024 | 0.30 | [0.66,1] | 19 | 0 | 0 | 0.0000 | undefined | AP30 | 12.9988 |

## Circle-radius normalisation (descriptive, post hoc; not pre-registered)

This section was added after the Codex audit. It is descriptive only, was not pre-registered, and does not enter the decision. All future Phase 2 work uses circle-radius normalisation.

**Why:** the pre-registered bins divide the distance from the image centre by the half-diagonal. Most WEPDTOF frames are non-square, with the fisheye image circle inside the frame, so the circle rim lies at about 0.5-0.7 of the half-diagonal. The pre-registered [0.66,1] bin therefore holds only 19 of 1918 people, and those bins do not represent center vs edge.

**How the circle is found** (`phase2_circle.py`, `python run.py --stage phase2_circle`; constants fixed in the module):

1. The WEPDTOF ROI masks are not used for the circle: they trace annotation exclusions, and their boundaries deviate from a circle by up to 77 px RMS.
2. **Non-black region:** the pixel-wise maximum of about 20 evenly spaced annotation-listed frames per clip, in grayscale, thresholded at > 25 and opened with a 5 x 5 kernel. The outer boundary of its largest component is used, without points on the image border.
3. **Robust fit:** a least-squares circle fit, iteratively refitted on boundary points with residual <= max(3 px, 2.5 x median). It is accepted if the inlier RMS is <= 5 px.
4. **Fallback:** the centre is the image centre and the radius is the median boundary-point distance. It is accepted if the interquartile range is <= 0.16 x radius.
5. **Otherwise** the clip is excluded.

The thresholds in steps 3-4 were set after visual inspection of all 16 fits. All fits are drawn in [vis/circle_fits.jpg](../results/phase2/vis/circle_fits.jpg), and the parameters are in [circle_by_clip.csv](../results/phase2/circle_by_clip.csv).

**Circles:** 12 clips use the robust fit and 2 the fallback (repair_store, warehouse). 2 clips have no estimable circle (exhibition_setup, street_grocery): the frame is a crop inside a larger image circle. They are excluded here, leaving 172 frames, 14 clips and 1757 GT (161 GT excluded). Within the included clips, 0 GT and 0 predictions with conf >= 0.25 lie outside their circle (r > 1).

**Coverage:** the circle-radius table covers 1,757 of the 1,918 non-crowd people. The other 161 belong to the 2 excluded clips (exhibition_setup, street_grocery), whose frames are crops inside a larger fisheye circle, so no valid image circle can be determined from these frames. Full-sample coverage is therefore not possible with this normalisation. This is a documented exclusion, not missing data.

Matching, metrics and bin attribution are the same as in the pre-registered analysis (`phase2_feasibility.evaluate`, unchanged), applied to the saved predictions. Values are percentages. The "all" rows cover the included clips only, so they differ from the pre-registered overall rows, which remain the basis of the decision.

| Input size | IoU | Radius bin (circle) | GT | TP | FP | Recall (%) | Precision (%) | AP metric | AP (%) |
|---|---|---|---|---|---|---|---|---|---|
| 640 | 0.50 | all (included clips) | 1757 | 181 | 56 | 10.3017 | 76.3713 | AP50 | 25.5475 |
| 640 | 0.50 | [0,0.33) | 95 | 40 | 6 | 42.1053 | 86.9565 | AP50 | 62.5513 |
| 640 | 0.50 | [0.33,0.66) | 808 | 97 | 39 | 12.0050 | 71.3235 | AP50 | 33.1824 |
| 640 | 0.50 | [0.66,1] | 854 | 44 | 11 | 5.1522 | 80.0000 | AP50 | 14.2594 |
| 640 | 0.30 | all (included clips) | 1757 | 215 | 22 | 12.2368 | 90.7173 | AP30 | 39.5169 |
| 640 | 0.30 | [0,0.33) | 95 | 43 | 3 | 45.2632 | 93.4783 | AP30 | 73.3329 |
| 640 | 0.30 | [0.33,0.66) | 808 | 121 | 12 | 14.9752 | 90.9774 | AP30 | 52.3321 |
| 640 | 0.30 | [0.66,1] | 854 | 51 | 7 | 5.9719 | 87.9310 | AP30 | 23.0118 |
| 1024 | 0.50 | all (included clips) | 1757 | 276 | 109 | 15.7086 | 71.6883 | AP50 | 29.6727 |
| 1024 | 0.50 | [0,0.33) | 95 | 47 | 5 | 49.4737 | 90.3846 | AP50 | 69.6188 |
| 1024 | 0.50 | [0.33,0.66) | 808 | 160 | 86 | 19.8020 | 65.0407 | AP50 | 36.6258 |
| 1024 | 0.50 | [0.66,1] | 854 | 69 | 18 | 8.0796 | 79.3103 | AP50 | 17.5846 |
| 1024 | 0.30 | all (included clips) | 1757 | 341 | 44 | 19.4081 | 88.5714 | AP30 | 45.3753 |
| 1024 | 0.30 | [0,0.33) | 95 | 49 | 3 | 51.5789 | 94.2308 | AP30 | 79.7581 |
| 1024 | 0.30 | [0.33,0.66) | 808 | 216 | 40 | 26.7327 | 84.3750 | AP30 | 58.4518 |
| 1024 | 0.30 | [0.66,1] | 854 | 76 | 1 | 8.8993 | 98.7013 | AP30 | 27.8449 |

Full precision: [feasibility_radius_circle.csv](../results/phase2/feasibility_radius_circle.csv).


## Decision under the fixed rule

YOLO11n is usable only if overall recall at confidence >= 0.25 and IoU >= 0.30 is >= 50% at either size.
- Input 640: 216/1918 = 11.2617% recall; threshold not met.
- Input 1024: 357/1918 = 18.6131% recall; threshold not met.

Neither size meets the rule. **Phase 2 must use a fisheye-specific detector (RAPiD).** No other metric or subset enters this decision.

## Runtime and reproducibility

Full 200-frame CPU stage wall time: **236.407 s** (3.94 min). This includes archive validation, loading, inference, scoring and visualization, and excludes Python/import startup, the separate download, smoke run and external verification.

Inference time: **60.666 s at 640**, **119.571 s at 1024**. CPU threads: 8. No GPU inference or cached predictions were used in this full run.

```powershell
python run.py --stage phase2_feasibility --limit 10
python run.py --stage phase2_feasibility
```

Both commands completed successfully after the logged preflight fixes. The smoke outputs are separate under `results/phase2/smoke_limit10/` and contain no feasibility decision. All 37 CPU unit tests passed. Independent pycocotools matching and overall AP, followed by independent radial recomputation, verified all 128 numeric fields in the four overall and twelve radial rows; see [verification.json](../results/phase2/verification.json).

Weights SHA-256: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. Archive SHA-256: `21ab06344133d079ffae9b98b5836d9cdd7f01161ead533367b8986dc7f0c048`. Package versions, exact prediction settings (including the float32 predecessor used for Ultralytics' strict internal cutoff), sample/input hashes, per-size timing and visualization selection are in [metadata.json](../results/phase2/metadata.json).

Raw ROI-tagged predictions, selected frame paths and hashes are committed under `results/phase2/`. The rotated and axis-aligned GT (`ground_truth.json`, a copy of WEPDTOF annotations) is written by the stage but not committed, and dataset images and the archive remain gitignored. Full precision tables: [overall CSV](../results/phase2/feasibility.csv), [radial CSV](../results/phase2/feasibility_by_radius.csv). Earlier CPU and confirmatory results are unchanged.

## Six visualizations

Frames from WEPDTOF (Tezcan et al., WACV 2022), CC BY-NC 4.0, used for non-commercial research.

Each image shows 640 on the left and 1024 on the right, with GT enclosing boxes green and ROI-valid predictions at confidence >= 0.25 red. Image geometry is unchanged; labels occupy a separate strip. The three center frames are ranked by minimum GT radius, and three further edge frames by maximum GT radius, as fixed in the design.

**Limitation of this selection (noted after the Codex audit):**
- All three edge images come from one clip (street_grocery, frames 167, 173 and 186, about 1 s apart), and center_2/center_3 are two large_office frames.
- The GT boxes align with people in all six images. Five images contain no prediction at conf >= 0.25, and the only red box (center_1, both sizes) lies on what appears to be a picture of a person, not an annotated person. So none of the six shows a correct YOLO11n detection.
- Prediction alignment was checked numerically instead: re-running YOLO11n on 3 sampled frames reproduced the saved boxes exactly, and the TP counts were recomputed independently.
- Future visualizations should use distinct clips and include at least one frame with TP detections.

- [vis/center_1_convenience_store_000033.jpg](../results/phase2/vis/center_1_convenience_store_000033.jpg) (center; GT radius range 0.0272-0.4772).
- [vis/center_2_large_office_000924.jpg](../results/phase2/vis/center_2_large_office_000924.jpg) (center; GT radius range 0.0437-0.4820).
- [vis/center_3_large_office_000873.jpg](../results/phase2/vis/center_3_large_office_000873.jpg) (center; GT radius range 0.0508-0.4820).
- [vis/edge_1_street_grocery_000167.jpg](../results/phase2/vis/edge_1_street_grocery_000167.jpg) (edge; GT radius range 0.2412-0.7606).
- [vis/edge_2_street_grocery_000173.jpg](../results/phase2/vis/edge_2_street_grocery_000173.jpg) (edge; GT radius range 0.2412-0.7603).
- [vis/edge_3_street_grocery_000186.jpg](../results/phase2/vis/edge_3_street_grocery_000186.jpg) (edge; GT radius range 0.2457-0.7603).
