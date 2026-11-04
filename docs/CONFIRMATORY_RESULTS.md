# Confirmatory results: position-dependent vulnerability under fisheye geometry

Every number below is copied programmatically from the CSVs in `results_confirmatory/results/confirmatory/` (`selected.csv`, `summary.csv`, `summary_confidence_control.csv`, `decision.csv`), except where another file is named. Design and decision rule: [CONFIRMATORY_DESIGN.md](CONFIRMATORY_DESIGN.md). Differences are first − second; smaller means more vulnerable.

## Provenance

- **Run label:** PRODUCTION
- **Manifest SHA-256:** `2b8c7756e717db9e9db5b1354c592488da5f76164845820026919c3554c498c9` (equals the SHA-256 of the committed `docs/EXECUTION_MANIFEST.json`)
- **GPU:** Tesla T4 (cuda:0, 1 GPU), float32, deterministic algorithms; recorded in every per-target cache and in the manifest
- **Runtime:** Kaggle run wall-clock time: 10,545.2 s (about 2.93 h), reported by the Kaggle version log (not recorded in the output files); per-target runtimes summed to 10,442.4 s in the run log. The probe's pre-run estimate in the manifest was 3.28 h for 852 targets (limit 10 h), so the binding range was targets 101-952.

## Selection

- **Selected:** 852 (targets 101-952, image ids 50811 to 581357).
- **Eligible:** 772. **Excluded:** 80 (not detected on the clean canvas in at least one condition; not replaced).
- **Exclusions per condition** (target not detected in that condition; these overlap, because one target can be missed in several conditions):

| condition | targets not detected |
|---|---|
| center | 32 |
| edge | 69 |
| center_shrunk | 50 |

  Excluded targets missed in exactly 1, 2 and 3 conditions: 32, 25, 23.
- **No overlap with the pilot:** 0 of the 100 pilot image ids (`data/phase1_targets.json`) are among the selected targets.

## Censoring

| condition | steps-to-suppress censored (51) | localized eps_min censored (32/255) |
|---|---|---|
| center | 15 | 1 |
| edge | 8 | 1 |
| center_shrunk | 15 | 0 |

Out of n = 772 eligible targets per condition.

## Per-condition summary

| condition | AUC median | AUC mean | steps median | steps mean | eps_min median | eps_min mean | eps 1 | eps 2 | eps 4 | eps 8 | eps 16 | censored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| center | 0.1066 | 0.1438 | 7 | 9.46 | 2 | 2.19 | 381 | 243 | 112 | 27 | 8 | 1 |
| edge | 0.0646 | 0.1068 | 4 | 7.2 | 1 | 1.88 | 484 | 175 | 85 | 23 | 4 | 1 |
| center_shrunk | 0.082 | 0.1248 | 5 | 8.47 | 1 | 2.14 | 407 | 212 | 113 | 34 | 6 | 0 |

eps columns: number of targets whose localized eps_min is that value (/255); censored = not suppressed at 16/255. Means and medians include censored targets at their censoring values (51 steps; 32/255).

## Paired comparisons (all nine)

Median paired difference with 95% bootstrap CI (10,000 resamples, seed 0); two-sided Wilcoxon signed-rank (zeros dropped); Holm correction across the three comparisons within each metric. more / less / equal = targets where the first condition needs more, less or the same.

| metric | comparison | n | median diff | 95% CI | Wilcoxon p (raw) | Holm p | nonzero | more / less / equal |
|---|---|---|---|---|---|---|---|---|
| AUC (primary) | edge - center | 772 | -0.019 | [-0.0256, -0.0147] | 2.48e-25 | 7.44e-25 | 772 | 242 / 530 / 0 |
| AUC (primary) | edge - center_shrunk | 772 | -0.0092 | [-0.0115, -0.0052] | 2.77e-11 | 5.53e-11 | 772 | 291 / 481 / 0 |
| AUC (primary) | center_shrunk - center | 772 | -0.0123 | [-0.0149, -0.0082] | 2.25e-08 | 2.25e-08 | 772 | 288 / 484 / 0 |
| steps-to-suppress | edge - center | 772 | -1 | [-1, -1] | 1.47e-16 | 4.42e-16 | 653 | 225 / 428 / 119 |
| steps-to-suppress | edge - center_shrunk | 772 | 0 | [-1, 0] | 2.32e-07 | 4.64e-07 | 611 | 242 / 369 / 161 |
| steps-to-suppress | center_shrunk - center | 772 | -0.5 | [-1, 0] | 1.03e-04 | 1.03e-04 | 644 | 258 / 386 / 128 |
| localized eps_min (/255) | edge - center | 772 | 0 | [0, 0] | 5.15e-06 | 1.03e-05 | 315 | 102 / 213 / 457 |
| localized eps_min (/255) | edge - center_shrunk | 772 | 0 | [0, 0] | 4.60e-07 | 1.38e-06 | 269 | 83 / 186 / 503 |
| localized eps_min (/255) | center_shrunk - center | 772 | 0 | [0, 0] | 0.94 | 0.94 | 309 | 148 / 161 / 463 |

## Confidence control

### (a) Regression of the paired AUC difference on the paired clean-confidence difference

| comparison | n | intercept | intercept 95% CI | slope | slope 95% CI |
|---|---|---|---|---|---|
| edge - center | 772 | -0.03 | [-0.0411, -0.019] | 0.1181 | [0.017, 0.2192] |
| edge - center_shrunk | 772 | -0.0165 | [-0.0247, -0.0082] | 0.0582 | [-0.0275, 0.1439] |
| center_shrunk - center | 772 | -0.016 | [-0.025, -0.007] | 0.0907 | [-0.0129, 0.1944] |

Paired clean-confidence differences (all eligible targets):

| comparison | median diff | 95% CI | Wilcoxon p (raw) |
|---|---|---|---|
| edge - center | -0.0395 | [-0.0437, -0.0353] | 2.38e-79 |
| edge - center_shrunk | -0.0157 | [-0.019, -0.0128] | 2.19e-26 |
| center_shrunk - center | -0.0196 | [-0.023, -0.0168] | 2.72e-50 |

### (b) Matched subset: pairs with |Δ clean conf| < 0.02

Subset sizes: edge - center 173, edge - center_shrunk 288, center_shrunk - center 308.

| metric | comparison | subset n | median diff | 95% CI | Wilcoxon p (raw) | Holm p | more / less / equal |
|---|---|---|---|---|---|---|---|
| AUC (primary) | edge - center | 173 | -0.0093 | [-0.0192, -0.0003] | 0.0163 | 0.0362 | 70 / 103 / 0 |
| AUC (primary) | edge - center_shrunk | 288 | -0.0083 | [-0.0163, -0.0001] | 0.0121 | 0.0362 | 127 / 161 / 0 |
| AUC (primary) | center_shrunk - center | 308 | -0.0124 | [-0.0186, -0.001] | 0.0383 | 0.0383 | 127 / 181 / 0 |
| steps-to-suppress | edge - center | 173 | 0 | [-1, 0] | 0.0694 | 0.139 | 63 / 85 / 25 |
| steps-to-suppress | edge - center_shrunk | 288 | -0.5 | [-1, 0] | 0.00947 | 0.0284 | 106 / 144 / 38 |
| steps-to-suppress | center_shrunk - center | 308 | -1 | [-1, 0] | 0.224 | 0.224 | 118 / 155 / 35 |
| localized eps_min (/255) | edge - center | 173 | 0 | [0, 0] | 0.346 | 0.346 | 31 / 41 / 101 |
| localized eps_min (/255) | edge - center_shrunk | 288 | 0 | [0, 0] | 1.78e-04 | 5.33e-04 | 40 / 87 / 161 |
| localized eps_min (/255) | center_shrunk - center | 308 | 0 | [0, 0] | 0.0905 | 0.181 | 72 / 58 / 178 |

The secondary metrics, the secondary comparisons and the matched subset are reported but do not enter the decision.

## Decision

Pre-registered conclusion: **"distortion adds vulnerability"**.

The rule in CONFIRMATORY_DESIGN.md concludes "distortion adds vulnerability" only if all three conditions hold. Each one passed:

1. The 95% bootstrap CI of the median paired AUC difference (edge − center_shrunk) lies entirely below 0: [-0.0115, -0.0052]. **Passed.**
2. The Holm-corrected Wilcoxon p for that comparison is < 0.05: 5.53e-11. **Passed.**
3. The 95% CI of the regression intercept (control a, edge − center_shrunk) lies entirely below 0: [-0.0247, -0.0082] (n = 772). **Passed.**

The mirrored "distortion protects" criteria: median CI entirely above 0: False; Holm-corrected p < 0.05: True; intercept CI entirely above 0: False.

### Effect size

The primary AUC difference is small: the median paired difference (edge − center_shrunk) is -0.0092 (95% CI [-0.0115, -0.0052]) on an AUC scale where the per-condition medians are 0.0646 (edge) and 0.082 (center_shrunk).

## Comparison with the pilot (not pooled)

The pilot (Phase 1b, targets 1-100, CPU) is exploratory and is not pooled with the confirmatory run (GPU). Pilot values are read from `results/phase1b/summary.csv`, which holds raw Wilcoxon p only (no Holm correction).

| run | n | AUC median diff (edge − center_shrunk) | 95% CI | Wilcoxon p (raw) | Holm p | edge more / less / equal |
|---|---|---|---|---|---|---|
| pilot (CPU) | 95 | -0.0125 | [-0.0303, -0.0042] | 0.00127 | not computed | 31 / 64 / 0 |
| confirmatory (GPU) | 772 | -0.0092 | [-0.0115, -0.0052] | 2.77e-11 | 5.53e-11 | 291 / 481 / 0 |

## Scope and limitations

- **Synthetic distortion:** an equidistant fisheye remap of COCO val2017 images, not images from real fisheye cameras.
- **One model:** YOLO11n (`yolo11n.pt`) only.
- **One attacker:** white-box, digital PGD (global eps 1/255 for Measure 1; box-masked for Measure 2), with no physical or transfer attack.
- **Not yet tested** on real overhead fisheye cameras or on other detectors.
