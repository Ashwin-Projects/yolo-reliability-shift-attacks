> Archived build. The current version of this report is in [yolo11n-detector-reliability](https://github.com/Ashwin-Projects/yolo11n-detector-reliability/blob/main/report/report.pdf).

# Person Detection Reliability Under Image Shift and Overhead Fisheye Distortion

**Ashwin Lakshminarasimhan**, VIT Vellore

**Research report** | Preliminary COCO study and two completed WEPDTOF evaluations

## Abstract

In headcounts and surveillance, a person the detector misses is often the costly error. We ask whether a detector's confidence reveals such misses. We evaluate YOLO11n (CPU, person class only) on 500 COCO val2017 images under 14 synthetic shifts, including a synthetic equidistant fisheye, and on 100 images under a white-box PGD attack with a random-noise control. Under shift, recall at confidence ≥ 0.25 falls from 0.656 to as low as 0.059, while precision stays between 0.747 and 0.873. The detector is underconfident in all 15 clean and shifted conditions; per-detection calibration metrics cannot account for the missed people, because a missed person produces no detection to evaluate. The share of misses recoverable at confidence ≥ 0.05 falls from 0.476 to 0.097. PGD with ε = 4/255 removes all person detections in 96/96 images, random noise of size 8/255 in 0/96. Main limitations: one small model, few images, synthetic fisheye and a non-adaptive attacker.

A separate clean study compares RAPiD and YOLO11n on a frozen WEPDTOF sample. RAPiD had higher pooled recall and recall varied by radial band. The separate YOLO11n study found that both blur recall intervals included zero while AP30 declined at both blur levels. RAPiD robustness remains unmeasured.

## 1 Introduction

People counting, occupancy monitoring and surveillance rely on person detectors. In these uses a missed person (a false negative) is often the costly error: a headcount comes out too low, or a person in a restricted area goes unreported. A detector's confidence score is the usual signal of how far to trust its output, and calibration studies ask whether the confidence of an emitted box matches its probability of being correct. A missed person, however, produces no box and therefore no confidence.

This report asks: when the input to a person detector degrades, through common corruptions, fisheye-like lens distortion or adversarial perturbation, do its confidence scores, or simple test-time signals derived from them, indicate that people are being missed? We study this for one small detector (YOLO11n) on COCO person images. The results are preliminary and are meant to decide where a fuller study should focus.

## 2 Related work

Michaelis et al. [1] showed that object detectors lose substantial accuracy under common image corruptions; our shift conditions follow the same idea with a small set of corruptions. Calibration of detectors is commonly measured with the detection expected calibration error (D-ECE) of Küppers et al. [2], which we use, and Huseljic et al. [3] systematically evaluated uncertainty calibration in pretrained detectors. Park et al. [4] point out that per-prediction calibration does not account for missed objects and study image-level uncertainty for detection transformers; our first finding is an empirical demonstration of this point for a YOLO detector under distribution shift, not a new observation.

Adversarial attacks on person detection are well established: Thys et al. [5] hid persons from a detector with printed adversarial patches. We use projected gradient descent (PGD) [6] in the digital domain. Nesti et al. [7] detect adversarial examples through input transformations, defense perturbations and voting; our fifth finding is consistent with this known effect. Athalye et al. [8] showed that attacks optimised over a distribution of transformations (EOT) stay effective under such transformations, but this study did not evaluate adaptive attacks. For wide-angle imagery, Zhang et al. [9] craft distortion-aware adversarial perturbations for 360° images from perspective views, and Duan et al. [10] address rotation-aware people detection in real overhead fisheye images.

## 3 Method

**Model and data.** YOLO11n, input size 640, CPU only, seed 0. The data are the first 500 COCO val2017 images (by image id) that contain at least one non-crowd person (2042 non-crowd person boxes); only the person class is evaluated. Predictions are kept down to confidence 0.001 for mAP; all other metrics use detections with confidence ≥ 0.25 unless stated.

**Shift conditions (14).** Gaussian blur (σ = 1, 2, 4 px), additive Gaussian noise (std 0.04, 0.08, 0.12 on [0, 1], seeded per image), low light (intensity × 0.5, 0.3, 0.15), JPEG re-encoding (quality 30, 15, 5) and a synthetic equidistant fisheye whose image half-diagonal maps to 60, 80° (s1, s2). For fisheye, ground-truth boxes are warped with the forward mapping (20 points per edge, then the bounding box, clipped); 36 (s1) and 45 (s2) of 2090 person boxes become smaller than 4 px and are dropped.

**Attack.** On the first 100 images (466 non-crowd persons), a white-box PGD "vanishing" attack [6] perturbs the image at its original resolution and minimises the sum of the top-100 person scores over all predictions: 20 sign-gradient steps of 1/255, ε = 4/255 or 8/255, no random start, keeping the iterate with the lowest loss. The letterbox resize and padding are differentiable and reproduce ultralytics' rectangular letterbox. Attacked images are rounded to 8 bits, saved as PNG and evaluated through the normal pipeline. Control: uniform noise in ±8/255 (rand_eps8). Reference: the same 100 clean images (clean_100).

**Matching.** Detections are matched greedily in descending confidence to non-crowd person boxes at IoU ≥ 0.5. An unmatched detection that overlaps a crowd box by at least half of its own area is ignored (COCO crowd rule).

**Metrics.**

- mAP50, mAP50–95: pycocotools COCOeval, person class only.
- Recall at threshold t: matched non-crowd persons / all non-crowd persons, with detections of confidence ≥ t (t = 0.05, 0.10, 0.25).
- Precision at t: TP / (TP + FP); ignored detections are excluded.
- D-ECE [2]: Σ (n_bin / N) · |mean confidence − precision| over 10 equal-width confidence bins.
- Signed calibration gap: Σ (n_bin / N) · (precision − mean confidence) over the same bins; positive means underconfident.
- Recoverable share: (recall at 0.05 − recall at 0.25) / (1 − recall at 0.25), the share of persons missed at 0.25 that are found at 0.05.
- AUROC: separability of true from false positives (box level), of images that miss at least half of their persons (image level), or of attacked from non-attacked images.
- Risk-coverage: false-positive fraction among the detections kept when ranking by a score.
- View signals: consistency = mean over two views (horizontal flip, input size 576) of a detection's best IoU with a detection in that view; view disagreement = mean relative change in the number of detections across views.

**Audit trail.** The preliminary implementation and corrections are documented in RESEARCH_LOG.md.

## 4 Results

**Table 1.** Key conditions. Recall, precision and mean true-positive confidence at confidence ≥ 0.25. "Signed gap" equals D-ECE wherever defined, because no bin is overconfident. "–" = undefined (no detections at confidence ≥ 0.25). The first seven rows use 500 images, the last four the first 100.

| Condition | Images | mAP50 | Recall | Precision | Mean TP conf. | Signed gap | Recov. share |
|---|---|---|---|---|---|---|---|
| clean | 500 | 0.780 | 0.656 | 0.854 | 0.686 | 0.208 | 0.476 |
| gaussian_blur_s3 | 500 | 0.505 | 0.380 | 0.837 | 0.661 | 0.217 | 0.227 |
| gaussian_noise_s3 | 500 | 0.598 | 0.452 | 0.843 | 0.643 | 0.239 | 0.319 |
| low_light_s3 | 500 | 0.738 | 0.585 | 0.872 | 0.676 | 0.230 | 0.413 |
| jpeg_s3 | 500 | 0.135 | 0.059 | 0.747 | 0.494 | 0.289 | 0.097 |
| fisheye_s1 | 500 | 0.757 | 0.612 | 0.858 | 0.678 | 0.220 | 0.456 |
| fisheye_s2 | 500 | 0.708 | 0.564 | 0.857 | 0.670 | 0.225 | 0.372 |
| clean_100 | 100 | 0.794 | 0.663 | 0.866 | 0.684 | 0.220 | 0.446 |
| rand_eps8 | 100 | 0.783 | 0.661 | 0.883 | 0.674 | 0.236 | 0.418 |
| pgd_eps4 | 100 | 0.018 | 0.000 | – | – | – | 0.000 |
| pgd_eps8 | 100 | 0.000 | 0.000 | – | – | – | 0.000 |

**F1 Silent omission under natural shift.** Across the 14 shift conditions, recall at 0.25 ranges from 0.059 (jpeg_s3) to 0.654 (low_light_s1), compared with 0.656 on clean images, while precision stays between 0.747 and 0.873 (clean 0.854). The mean confidence of true positives stays between 0.634 and 0.682 (clean 0.686) in all conditions except jpeg_s3 (0.494) (Figure 1). The signed calibration gap is positive in all 15 clean and shifted conditions (0.208 to 0.289), and none of their 119 populated confidence bins is overconfident. The boxes that are emitted are at least as reliable as their confidence suggests, while a growing share of persons is not reported at all. Per-detection calibration cannot reveal this, as Park et al. [4] noted.

![Figure 1](figures/fig_silent_failure.png)

*Figure 1. Recall at confidence ≥ 0.25 against the mean confidence of true positives, one panel per corruption family (clean → s1 → s2 → s3; grey: all other conditions).*

**F2 Fewer misses are recoverable as severity grows.** On clean images, 0.476 of the persons missed at 0.25 are found at 0.05, at a precision of 0.515 (vs 0.854 at 0.25). In all 5 families this share decreases at every severity step (Figure 2), down to 0.227 (blur s3), 0.319 (noise s3), 0.413 (low light s3), 0.097 (JPEG s3) and 0.372 (fisheye s2). Under strong shift, missed persons are increasingly absent from the low-confidence detections as well, so lowering the threshold recovers fewer of them.

![Figure 2](figures/fig_recoverable.png)

*Figure 2. Recoverable share against severity (clean = 0), one line per corruption family.*

**F3 View consistency does not beat confidence under natural shift.** For separating true from false positives, confidence reaches AUROC 0.823 to 0.865 and view consistency 0.728 to 0.793 in the 14 of 15 clean and shifted conditions where confidence is better. Consistency is higher only for jpeg_s3 (0.776 vs 0.726). At image level (pooled over 7,498 condition-image observations from 500 source images; descriptive only), mean confidence is more strongly associated with the miss rate (Spearman -0.706) than view disagreement is (0.245).

**F4 PGD suppresses all person detections at confidence ≥ 0.25 on the 100-image subset; the random-noise control does not.** With ε = 4/255, all 96 of the 96 images that had at least one person detection at 0.25 lose all of them (mean persons per image 3.95 → 0.00); ε = 8/255 gives 96/96. Uniform noise of size 8/255 removes all persons in 0/96 images (3.95 → 3.87 persons per image), and mAP50 moves from 0.794 to 0.783, compared with 0.018 (ε = 4/255) and 0.000 (ε = 8/255) under PGD. This comparison concerns the tested perturbations and control on this subset.

**F5 Against this non-adaptive attacker, simple views partly undo the attack.** On PGD images, recall at 0.25 is 0 in the original view, but 0.494 with a horizontal flip and 0.481 at input size 576 for ε = 4/255 (0.356 and 0.408 for ε = 8/255), against 0.663 on the clean images. View disagreement separates pgd_eps8 images from clean images with AUROC 0.835 and from random-noise images with 0.831. This is consistent with the known effect used for detection by input transformations [7]. The attack was not optimised over these views, and performance under adaptive evaluation remains unknown. Mean confidence separates attacked from clean images almost perfectly (raw AUROC 0.020, 0.980 with the sign flipped) only because attacked images have no detections; it flags any image without confident detections in the same way.

## 5 Limitations

- One small model (YOLO11n) and only the person class; larger models or other detector families may behave differently.
- 500 images (100 for the attack) and no confidence intervals, so small differences between conditions should not be over-interpreted.
- The fisheye is synthetic, and warped ground-truth boxes are bounding boxes of warped rectangles, looser than boxes drawn on real fisheye images. The drop in mAP50–95 (ratio mAP50–95 / mAP50: 0.684 on clean images, 0.597 for fisheye_s2) may partly reflect these looser warped ground-truth boxes, but this study does not separate that effect from distorted appearance or detector localization.
- The attack is white-box, digital (not a physical patch) and not adaptive to the view transformations.
- At low thresholds many boxes are emitted (precision 0.515 at 0.05 on clean images), so some matches at IoU ≥ 0.5 may be chance overlaps; recall at 0.05 and the recoverable share may be overestimated for this reason.
- Pooled image-level statistics combine 15 conditions of the same 500 images and are descriptive only; no p-values are reported for them.

## 6 Scope of preliminary findings

The preliminary COCO study used synthetic shifts and a separate digital PGD comparison. Section 8 reports the later clean evaluation on real overhead fisheye frames. The present image-quality study and the earlier PGD comparison answer different questions.

## 7 Reproducibility

Code, all result CSVs and the prediction caches are in a local git repository (results frozen at commit `131b6e8`). `reproduce.bat` (Windows) and `reproduce.sh` run all stages and rebuild `results/summary.md`; rerunning them from the caches reproduced all 100 result CSVs byte-identically. `RESEARCH_LOG.md` records every problem, fix and design decision. CPU runtimes as measured on the machine that produced the results (from the README):

| Stage | Full | From cache |
|---|---|---|
| baseline (500 images) | 66 s (+ ~640 s one-off image download, 1.3 s/image) | 9 s |
| shift (14 conditions × 500) | 859 s | 98 s |
| reliability (15 conditions × 2 views × 500) | 2179 s | 119 s |
| attack (100 images; PGD generation ≈ 500 s per eps) | 1162 s | 8 s |
| `--stage attack --gradcheck 5` | 63 s | n/a |
| `reproduce.sh`, all stages + summary | ≈ 4,270 s (≈ 71 min, excl. download) | 290 s |

## 8 Real overhead fisheye evaluation

**Research question.** Does a fisheye-specific detector improve clean-image person detection on a fixed WEPDTOF sample, and how does recall vary with radial position? The study compares RAPiD at 1024 pixels with YOLO11n at 1024 and 640 pixels on the same 200 ordered frames from 14 scenes and 16 clips [11]. Sampling used seed 0, balanced scene and clip quotas, and one random frame per temporal stratum, independent of detections. RAPiD predicts rotated boxes. Its locally verified checkpoint is `pL1_MWHB1024_Mar11_4000.ckpt` from release v0.1, evaluated on CPU using upstream revision `3e55294e0e419166bf152a15271c6b2fbd75b5cd` [10]. See the [frozen comparison protocol](../docs/rapid_protocol_v1.1.md) for the checkpoint and manifest hashes.

**Evaluation.** The shared scorer uses clipped upright enclosing boxes, the frozen ROI rules, confidence-ordered one-to-one matching and a 300-detection cap applied before ROI exclusion. Precision and recall use confidence 0.25. The 101-point AP uses a score floor of 0.001. The intervals in brackets are percentile 95% intervals from 1,000 clip bootstrap resamples. The two columns of thresholded counts refer to matched true positives and unmatched false positives.

*Table 2. Clean detector comparison on the full frozen sample.*

| Model | IoU | Eligible GT | TP | FP | Recall (%) | Precision (%) | AP (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RAPiD 1024 | 0.3 | 1918 | 1038 | 68 | 54.12 [44.43, 65.55] | 93.85 [88.63, 98.36] | 76.66 [68.69, 83.01] |
| YOLO11n 1024 | 0.3 | 1918 | 357 | 45 | 18.61 [11.79, 26.91] | 88.81 [78.83, 96.46] | 44.30 [37.29, 52.79] |
| YOLO11n 640 | 0.3 | 1918 | 216 | 22 | 11.26 [6.00, 17.78] | 90.76 [85.03, 95.31] | 37.63 [28.43, 45.41] |
| RAPiD 1024 | 0.5 | 1918 | 989 | 117 | 51.56 [42.13, 62.83] | 89.42 [84.86, 93.77] | 67.47 [60.09, 74.15] |
| YOLO11n 1024 | 0.5 | 1918 | 290 | 112 | 15.12 [9.67, 22.65] | 72.14 [63.66, 80.94] | 29.23 [24.05, 36.54] |
| YOLO11n 640 | 0.5 | 1918 | 182 | 56 | 9.49 [5.05, 15.16] | 76.47 [67.04, 85.35] | 24.15 [18.42, 29.68] |

**Main result.** At IoU 0.30, RAPiD recall exceeded YOLO11n 1024 by 35.51 percentage points (paired 95% interval 27.38 to 44.01). RAPiD met the frozen 50% point-estimate rule (mechanical decision **ACCEPT**). The interval for RAPiD recall spans 50%, so the study does not establish recall above that threshold on unseen clips. The clean logs record 0 failures and 842.08 seconds of summed frame processing, excluding model setup and aggregation.

**Radial position.** On the 172 frames with fixed fisheye circle estimates, RAPiD recall at IoU 0.30 decreased from the inner to the outer band. These are descriptive group differences. Scene composition, person size, pose, and occlusion may vary with position.

*Table 3. RAPiD recall at IoU 0.30 within the circle-covered subset.*

| Radial band | Eligible GT | TP | Recall (%) |
|---|---:|---:|---:|
| Inner ([0,0.33)) | 95 | 79 | 83.16 [59.08, 96.97] |
| Middle ([0.33,0.66)) | 808 | 557 | 68.94 [57.94, 76.43] |
| Outer ([0.66,1]) | 854 | 356 | 41.69 [30.43, 59.14] |

![Clean recall with clip bootstrap intervals by model and radial band](figures/fig_rapid_clean_recall.svg)

*Figure 3. Recall at confidence 0.25 and IoU 0.30. Points are pooled estimates and bars are 95% clip bootstrap intervals. Panel A uses all 200 frames. Panel B uses the 172-frame radial subset.*

**Scope and limitations.** The results cover one frozen sample, one RAPiD checkpoint and CPU inference. Possible training or source-footage overlap has not been ruled out. The comparison is distinct from the published WEPDTOF benchmark. The researcher approved the non-adaptive robustness design on 29 November 2026. Real-data readiness, pilot and full robustness evaluation remain pending because checkpoint usage terms for the exact asset could not be verified. White-box PGD remains a separate unresolved question. The clean comparison establishes no robustness outcome.

**Reproduction from archived outputs.** Run `python report/build_report.py --clean-only` from the repository root with the existing environment. It reads only committed aggregate and log JSON from `53a2ec6` and regenerates these tables and the figure. Neither the checkpoint nor dataset files are needed.

## 9 Clean-study discussion

The COCO study shows why detection confidence alone cannot account for missed people. The completed WEPDTOF comparison shows higher pooled clean recall for RAPiD than for YOLO11n on the same archived sample. The radial differences show where recall varied in this dataset. The models differ in training data, architecture and box representation, so this comparison cannot isolate the contribution of rotation-aware prediction.

**Ethics and licensing.** WEPDTOF contains people recorded in overhead views. The published dataset terms limit use to non-commercial research, with attribution. This report reproduces aggregate data only. The exact RAPiD checkpoint terms remain unresolved. See the [approval record](../docs/RAPID_ADVERSARIAL_PROTOCOL.md#approval-record) for the evidence and execution decision.

**Future work.** Section 10 reports the separate YOLO11n image-quality benchmark on the same frames. Its outcomes apply to that detector and protocol. Fit-for-purpose validation on independent cameras and source footage is also needed. The approved RAPiD image-quality study awaits the checkpoint usage terms, and RAPiD white-box PGD remains unresolved.

## 10 Separate YOLO11n image-quality benchmark

**Objective and provenance.** Test whether fixed changes in image quality alter the performance of the frozen COCO-pretrained YOLO11n Detect checkpoint on real overhead fisheye footage. The working hypothesis concerns loss of spatial detail under blur. The existing 1024-pixel rectangular CPU pipeline used unchanged weights with SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` and eight CPU threads. The [protocol v1](../docs/YOLO11N_ROBUSTNESS_PROTOCOL.md) binds the ordered 200-frame WEPDTOF sample, the 172-frame radial subset, all eleven conditions and the transform seed.

**Method.** Compare each modified condition with the paired archived clean YOLO11n predictions after validating the fresh identity controls. Use the frozen upright matching and ROI rules, confidence 0.25 for pooled recall and precision, and 101-point AP with the frozen score floor. The primary endpoint is recall change at IoU 0.30. Intervals use 1,000 shared clip bootstrap draws. These are pointwise intervals without multiplicity adjustment. Scene, clip and radial summaries are exploratory. Relative change is undefined at a zero clean denominator.

**Completion.** The first-frame readiness check and both independent 16-frame pilot passes met their acceptance criteria. The full run accepted 2,200 of 2,200 pairs, with 0 failed and 0 skipped. All 200 identity controls matched the archived predictions within the frozen tolerances. A verification resume accepted all 2,200 packets without changing them. The clean reference at IoU 0.30 matched 357 of 1,918 eligible ground-truth annotations.

*Table 4. Pooled YOLO11n performance by condition. The clean reference uses the same 200 frames.*

| Condition | Recall 0.30 (%) | Precision 0.30 (%) | AP30 (%) | Recall 0.50 (%) | Precision 0.50 (%) | AP50 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Archived clean | 18.61 | 88.81 | 44.30 | 15.12 | 72.14 | 29.23 |
| Gaussian noise SD 2 | 18.61 | 91.07 | 44.59 | 15.22 | 74.49 | 29.32 |
| Gaussian noise SD 8 | 18.04 | 91.05 | 43.56 | 14.70 | 74.21 | 29.24 |
| Gaussian blur sigma 1 | 19.76 | 86.73 | 43.73 | 15.75 | 69.11 | 28.35 |
| Gaussian blur sigma 2 | 18.72 | 82.34 | 39.57 | 14.65 | 64.45 | 25.44 |
| Brightness x0.8 | 18.93 | 89.19 | 44.52 | 15.48 | 72.97 | 29.26 |
| Brightness x1.2 | 18.77 | 88.02 | 43.91 | 14.96 | 70.17 | 29.04 |
| Contrast x0.8 | 17.73 | 90.67 | 42.74 | 14.34 | 73.33 | 28.59 |
| Contrast x1.2 | 20.70 | 87.44 | 46.04 | 16.53 | 69.82 | 30.53 |
| JPEG quality 90 | 18.77 | 88.24 | 43.88 | 15.12 | 71.08 | 28.63 |
| JPEG quality 50 | 16.84 | 89.23 | 41.94 | 13.71 | 72.65 | 27.77 |

*Table 5. Primary paired recall comparisons at IoU 0.30. Counts use confidence 0.25. Recall divides TP by 1,918 eligible annotations. Precision divides TP by TP + FP. Intervals and absolute changes are in percentage points (pp).*

| Condition | TP | FP | Recall change (pp) | Paired 95% interval (pp) | Relative change (%) |
|---|---:|---:|---:|---:|---:|
| Gaussian noise SD 2 | 357 | 35 | 0.00 | [-0.51, +0.51] | 0.00 |
| Gaussian noise SD 8 | 346 | 34 | -0.57 | [-2.09, +0.77] | -3.08 |
| Gaussian blur sigma 1 | 379 | 58 | +1.15 | [-1.04, +3.44] | +6.16 |
| Gaussian blur sigma 2 | 359 | 77 | +0.10 | [-4.19, +3.89] | +0.56 |
| Brightness x0.8 | 363 | 44 | +0.31 | [-0.67, +1.44] | +1.68 |
| Brightness x1.2 | 360 | 49 | +0.16 | [-0.52, +0.90] | +0.84 |
| Contrast x0.8 | 340 | 35 | -0.89 | [-1.88, -0.32] | -4.76 |
| Contrast x1.2 | 397 | 57 | +2.09 | [+0.77, +3.68] | +11.20 |
| JPEG quality 90 | 360 | 48 | +0.16 | [-0.50, +0.79] | +0.84 |
| JPEG quality 50 | 323 | 39 | -1.77 | [-3.96, -0.21] | -9.52 |

![Paired recall and precision changes at IoU 0.30](figures/fig_yolo11n_image_quality.svg)

*Figure 4. Modified minus archived clean at IoU 0.30 and confidence 0.25. Markers show pooled differences. Horizontal lines show pointwise 95% paired clip intervals. Axes are labeled separately to preserve readability.*

**Discussion.** At blur sigma 1 and 2, paired recall changed by +1.15 and +0.10 percentage points, while AP30 changed by -0.58 and -4.73 points. This separates thresholded detection from performance across confidence levels. Of the 10 primary pointwise intervals, 2 were wholly below zero, 1 wholly above zero and 7 included zero. The magnitudes describe these fixed transformations. The blur intervals allow both gains and losses in recall. Sixteen clips from 14 scenes provide limited independent information, particularly where clips share a scene. Relative changes are sensitive to the low clean recall. The findings concern one checkpoint, upright geometry and this sample. RAPiD robustness remains unmeasured, and white-box PGD remains a separate unresolved question.

**Resource use and reproduction.** The validated invocation took 16.86 minutes wall time and 59.16 process CPU minutes. Processing used 12.72 minutes wall time, peak working set was 732.8 MiB, and local run artifacts occupied 74.91 MiB. The archive-only build uses the tracked [aggregate JSON](data/yolo11n_v1.json) and regenerates the [metrics CSV](data/yolo11n_v1_metrics.csv), [paired CSV](data/yolo11n_v1_comparisons.csv) and figure. See the [README](../README.md) for configuration identity, analysis and resume commands.

**Research scope.** Individual offline non-commercial evaluation used the documented AGPL-3.0 YOLO11n asset and attributed WEPDTOF research data. The report and aggregate exports contain no images or individual predictions. A future study should use independent sites and pre-register additional conditions before evaluation.

## Acknowledgements

The author is responsible for the design decisions, analyses and conclusions. RESEARCH_LOG.md records the preliminary study history.

## References

[1] Michaelis et al. Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming. arXiv:1907.07484, 2019.

[2] Küppers et al. Multivariate Confidence Calibration for Object Detection. CVPR Workshops, 2020.

[3] Huseljic et al. Systematic Evaluation of Uncertainty Calibration in Pretrained Object Detectors. International Journal of Computer Vision, vol. 133, pp. 1033–1047, 2025.

[4] Park, Sobolewski, Azizan. Uncertainty Quantification in Detection Transformers: Object-Level Calibration and Image-Level Reliability. [arXiv:2412.01782v4](https://arxiv.org/abs/2412.01782v4), 2026.

[5] Thys et al. Fooling Automated Surveillance Cameras: Adversarial Patches to Attack Person Detection. CVPR Workshops, 2019.

[6] Madry et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR, 2018.

[7] Nesti et al. Detecting Adversarial Examples by Input Transformations, Defense Perturbations, and Voting. arXiv:2101.11466, 2021.

[8] Athalye et al. Synthesizing Robust Adversarial Examples. ICML, 2018.

[9] Zhang et al. 360-Attack: Distortion-Aware Perturbations from Perspective-Views. CVPR, 2022.

[10] Duan et al. RAPiD: Rotation-Aware People Detection in Overhead Fisheye Images. CVPR Workshops, 2020.

[11] Tezcan, Duan, Cokbas, Ishwar and Konrad. [WEPDTOF: A Dataset and Benchmark Algorithms for In-the-Wild People Detection and Tracking from Overhead Fisheye Cameras](https://openaccess.thecvf.com/content/WACV2022/html/Tezcan_WEPDTOF_A_Dataset_and_Benchmark_Algorithms_for_In-the-Wild_People_Detection_WACV_2022_paper.html). WACV, 2022.
