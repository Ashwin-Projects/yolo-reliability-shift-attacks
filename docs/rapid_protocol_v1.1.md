# RAPiD versus YOLO11n on WEPDTOF

**FROZEN v1.1, approved 2026-11-28.** Any subsequent protocol change requires a new version and a written reason. Baseline revision `e3a42ec`. The detector settings precede the one-frame readiness check. The interval procedure was specified after readiness and before full inference. Do not select settings, examples or models using evaluation outcomes.

## Amendment

Author's decision to evaluate the RAPiD checkpoint locally for non-commercial research only. The checkpoint's specific usage permission has not been confirmed and the licence is not claimed as cleared. The checkpoint is not redistributed.

## Sample and model settings

Use the 200 rows in the exact order of the [frame manifest](../results/phase2/selected_frames.csv), including its per-image SHA-256, scene, clip and dimensions. SHA-256 over Git's UTF-8 LF bytes is `7d7b991b4947b3c6217643036a7c3d35acb538efbc3cb20dcbc6013aeada5359`. The equivalent CRLF checkout hashes to `27d0d496033dd66b5f2550d3b9b52c7c2a3e3b2ef4758f0944c34bf5d7576f0e`. Use the common baseline GT snapshot with SHA-256 `5cedf1b110cab3cf411969bab07892e57692dce9fcbf9a5f78619e13fcc7c867`. Preserve empty frames and annotation order. Verify image and ROI identities against baseline records. Missing or mismatched inputs or failed frames render a full result incomplete. Never substitute frames.

RAPiD uses the official CPU float32 Detector at commit `3e55294e0e419166bf152a15271c6b2fbd75b5cd`, batch one, 1024 square letterbox, original-image coordinates. Checkpoint `pL1_MWHB1024_Mar11_4000.ckpt`, SHA-256 `9da85a06000d66856c43c0b10629b35eedde09b0d91f5544478c6a4833a4813e`. The official API filters person confidence ≥0.001, keeps up to 1,000 highest scores before NMS and suppresses at rotated mask IoU ≥0.45. It returns all survivors. Keep every returned row locally. [Pinned API](https://github.com/duanzhiihao/RAPiD/blob/3e55294e0e419166bf152a15271c6b2fbd75b5cd/api.py) · [NMS](https://github.com/duanzhiihao/RAPiD/blob/3e55294e0e419166bf152a15271c6b2fbd75b5cd/utils/utils.py)

Primary comparison uses the saved YOLO11n 1024 predictions. Also report the saved 640 configuration separately. Both use CPU float32, rectangular resizing, person class, axis-aligned NMS at 0.7 and max_det 300. Runtime confidence is the float32 predecessor of 0.001 to account for YOLO's strict internal cutoff. Keep scores ≥0.001. For both detectors use the highest-scoring 300 post-NMS rows per frame before ROI or image exclusions, retaining native order for ties. No backfilling. Report cap hits and exclusions. Native preprocessing, scores and suppression remain model-specific.

## Geometry and scoring

RAPiD and WEPDTOF rotated boxes use original pixel centers, width, height and degrees. At zero the width runs right and the height runs down. Positive rotation is clockwise on the image. Rotate local TL, TR, BR, BL by (x cos θ − y sin θ, x sin θ + y cos θ) then translate by the center. Keep side identities at all angles. Enclose the four corners first and then intersect their axis-aligned bounds with [0,width] × [0,height]. YOLO supplies already clipped axis-aligned bounds. Exclude zero-area intersections. Continuous areas use no inclusive-pixel +1. [Pinned vertex convention](https://github.com/duanzhiihao/RAPiD/blob/3e55294e0e419166bf152a15271c6b2fbd75b5cd/utils/iou_mask.py)

Use the same non-crowd person GT snapshot for both models. The baseline tests original annotated centers for GT eligibility and clipped box midpoints for prediction eligibility. Index the clip ROI at integer floor(y), floor(x) after checking bounds. Any nonzero pixel is eligible. Excluded GT and predictions do not participate in matching. There is no crowd absorption or ignore-region overlap matching. Unexpected crowd/category data require review.

All reported metrics use the shared feasibility evaluator's clipped **axis-aligned IoU**. Match each frame independently at IoU ≥0.30 and ≥0.50. Process detections by descending confidence, assign the highest-IoU unused eligible GT and resolve IoU ties by annotation order. Each GT can match once. Duplicates count as FP. At score ≥0.25 report pooled TP/GT and TP/(TP+FP) at both IoUs. For AP30 and AP50 pool matches down to score ≥0.001 and average the precision envelope at 101 recall points from zero to one. Tied scores preserve manifest order across frames. Unreachable recall points contribute zero. Zero denominators are undefined. With GT and zero detections AP is zero.

Report pooled metrics and counts overall, per scene and per clip. Do not average frame APs. For circle-normalized distance reuse [the fixed circles](../results/phase2/circle_by_clip.csv) on 172 frames, excluding exhibition_setup and street_grocery only from radial reporting. Divide center distance by fitted radius. Match first, attribute TP to original GT center, unmatched FP to clipped prediction midpoint. Use [0,.33), [.33,.66), [.66,1], folding values above one into the outer bin and recording overshoots separately as in the baseline. Include all 200 frames in other reports.

## Confidence intervals and decision

For each reported group, draw 1,000 paired bootstrap samples with replacement from its sorted unique clip IDs, drawing as many clips as the group contains. Reset NumPy PCG64 seed 2026 for each group. Use all frames of each drawn clip with its multiplicity. The radial groups use all circle-eligible clips, including those with zero observations in a bin. Use the same draws for all models and IoUs. Match once per frame, then recompute pooled recall, precision and 101-point AP in each draw using multiplicity weights. Preserve manifest and detector tie order, expanding each identical detection consecutively. Report 2.5th and 97.5th linear percentiles of finite replicates and their count. Zero finite replicates gives an undefined interval. Single-clip groups give degenerate intervals and provide no between-clip uncertainty estimate.

**Acceptance rule.** Accept RAPiD if pooled recall ?50% at IoU ?0.30 and confidence ?0.25 on the complete 200-frame sample. Otherwise reject. Confidence intervals and other metrics are descriptive. Incomplete runs have no decision.

## Known limitations

Author's decision to evaluate the RAPiD checkpoint locally for non-commercial research only. The checkpoint's specific usage permission has not been confirmed and the licence is not claimed as cleared. The checkpoint is not redistributed. Possible overlap between checkpoint training or model-selection imagery and WEPDTOF source videos has not been ruled out. Results do not establish independent evaluation. See the [provenance record](PHASE2_RAPID_PROVENANCE.md).

## Readiness artifact

The fixed readiness case is manifest row 1, `call_center_000017`. The overlay shows the common scoring rectangles for GT and eligible RAPiD and YOLO11n-1024 predictions at confidence ≥0.25. Frame from WEPDTOF, Tezcan et al., WACV 2022, CC BY-NC 4.0. Colored boxes and legend added for non-commercial research. One-frame metric files exercise the output format only.

## Ordered frame IDs

Read left to right on each line, then continue downward. The linked manifest supplies the full paths and individual image digests.

~~~text
call_center_000017 convenience_store_000033 empty_store_000024 exhibition_000039
exhibition_setup_001242 it_office_000084 jewelry_store_000056 jewelry_store_2_000904
kindergarten_000025 large_office_000626 large_office_2_003148 printing_store_000027
repair_store_000006 street_grocery_000012 tech_store_000056 warehouse_000466
call_center_000077 convenience_store_000109 empty_store_000044 exhibition_000071
exhibition_setup_001422 it_office_000120 jewelry_store_000095 jewelry_store_2_001003
kindergarten_000064 large_office_000682 large_office_2_003160 printing_store_000152
repair_store_000097 street_grocery_000034 tech_store_000126 warehouse_000506
call_center_000105 convenience_store_000157 empty_store_000072 exhibition_000110
exhibition_setup_001535 it_office_000161 jewelry_store_000188 jewelry_store_2_001056
kindergarten_000116 large_office_000739 large_office_2_003225 printing_store_000198
repair_store_000156 street_grocery_000049 tech_store_000149 warehouse_000546
call_center_000125 convenience_store_000232 empty_store_000082 exhibition_000153
exhibition_setup_001653 it_office_000177 jewelry_store_000245 jewelry_store_2_001158
kindergarten_000132 large_office_000797 large_office_2_003253 printing_store_000301
repair_store_000254 street_grocery_000052 tech_store_000215 warehouse_000574
call_center_000196 convenience_store_000318 empty_store_000113 exhibition_000204
exhibition_setup_001760 it_office_000216 jewelry_store_000304 jewelry_store_2_001171
kindergarten_000195 large_office_000821 large_office_2_003322 printing_store_000306
repair_store_000323 street_grocery_000071 tech_store_000233 warehouse_000600
call_center_000235 convenience_store_000386 empty_store_000143 exhibition_000253
exhibition_setup_001944 it_office_000230 jewelry_store_000337 jewelry_store_2_001283
kindergarten_000225 large_office_000873 large_office_2_003398 printing_store_000415
repair_store_000389 street_grocery_000100 tech_store_000289 warehouse_000664
call_center_000281 convenience_store_000514 empty_store_000160 exhibition_000310
exhibition_setup_002025 it_office_000256 jewelry_store_000436 jewelry_store_2_001292
kindergarten_000272 large_office_000924 large_office_2_003432 printing_store_000518
repair_store_000471 street_grocery_000104 tech_store_000327 warehouse_000691
call_center_000295 convenience_store_000580 empty_store_000189 exhibition_000363
exhibition_setup_002146 it_office_000300 kindergarten_000284 printing_store_000587
repair_store_000540 street_grocery_000135 tech_store_000368 warehouse_000703
call_center_000332 convenience_store_000666 empty_store_000209 exhibition_000372
exhibition_setup_002346 it_office_000330 kindergarten_000345 printing_store_000636
repair_store_000557 street_grocery_000149 tech_store_000443 warehouse_000765
call_center_000405 convenience_store_000713 empty_store_000233 exhibition_000457
exhibition_setup_002394 it_office_000336 kindergarten_000391 printing_store_000718
repair_store_000620 street_grocery_000167 tech_store_000484 warehouse_000797
call_center_000411 convenience_store_000818 empty_store_000250 exhibition_000485
exhibition_setup_002518 it_office_000363 kindergarten_000395 printing_store_000787
repair_store_000688 street_grocery_000173 tech_store_000499 warehouse_000813
call_center_000472 convenience_store_000906 empty_store_000286 exhibition_000523
exhibition_setup_002708 it_office_000408 kindergarten_000447 printing_store_000870
repair_store_000795 street_grocery_000186 tech_store_000579 warehouse_000863
call_center_000494 convenience_store_000953 empty_store_000292 exhibition_000583
exhibition_setup_002824 it_office_000427 kindergarten_000496 printing_store_000923
repair_store_000879 street_grocery_000208 tech_store_000626 warehouse_000894
call_center_000542 convenience_store_001035 empty_store_000326 exhibition_000625
exhibition_setup_002879 it_office_000462 kindergarten_000515 printing_store_001039
repair_store_000943 street_grocery_000231 tech_store_000639 warehouse_000912
call_center_000590 empty_store_000352 exhibition_000656 it_office_000478
~~~
