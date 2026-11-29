"""Build the clean fisheye report section from immutable archived aggregates."""

from io import StringIO
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
BASELINE = "53a2ec6"
MODEL = {"rapid": "RAPiD 1024", "yolo1024": "YOLO11n 1024", "yolo640": "YOLO11n 640"}
BINS = {"[0,0.33)": "Inner", "[0.33,0.66)": "Middle", "[0.66,1]": "Outer"}


def archived(name):
    path = f"results/phase2_rapid/full_v1/{name}.json"
    return json.loads(subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=ROOT))


def percent(value):
    return f"{100 * value:.2f}"


def estimate(row, metric):
    ci = row["ci"][metric]
    return f"{percent(row[metric])} [{percent(ci['low'])}, {percent(ci['high'])}]"


def figure(overall, radial):
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({"svg.hashsalt": "rapid-clean", "svg.fonttype": "none", "font.size": 9}):
        fig = Figure(figsize=(8, 2.8), layout="constrained")
        for ax, rows, labels, title in (
                (fig.add_subplot(121), overall, MODEL, "A. Full sample"),
                (fig.add_subplot(122), radial, BINS, "B. RAPiD by radial band")):
            positions = range(len(rows))
            values = [100 * r["recall"] for r in rows]
            intervals = [r["ci"]["recall"] for r in rows]
            ax.hlines(list(positions), [100 * i["low"] for i in intervals],
                      [100 * i["high"] for i in intervals], color="#355e83", linewidth=2)
            ax.scatter(values, list(positions), color="#173b5a", s=24, zorder=3)
            field = "model" if rows is overall else "key"
            ax.set_yticks(list(positions), [labels[r[field]] for r in rows])
            ax.invert_yaxis()
            ax.set(xlim=(0, 100), xlabel="Recall (%)", title=title)
            ax.grid(axis="x", alpha=.25)
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
    lines = [line.rstrip() for line in svg.getvalue().splitlines()]
    (REPORT / "figures/fig_rapid_clean_recall.svg").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def clean_section():
    metrics = archived("aggregate/metrics")
    decision = archived("aggregate/decision")
    logs = archived("frame_logs")
    failures = archived("failure_log")
    overall = [r for r in metrics if r["group"] == "overall"]
    main = [r for r in overall if r["iou"] == .3]
    radial = [r for r in metrics if r["group"] == "circle_radius"
              and r["model"] == "rapid" and r["iou"] == .3]
    reference = next(r for r in main if r["model"] == "rapid")
    if (len(overall) != 6 or len(radial) != 3 or len(logs) != reference["frames"]
            or failures or any(r["status"] != "complete" for r in logs)
            or len({r["clip"] for r in logs}) != reference["clips"]
            or any(r["frames"] != 172 for r in radial)
            or decision["decision"] != ("ACCEPT" if reference["recall"] >= .5 else "REJECT")):
        raise ValueError("Archived clean evaluation is inconsistent with its protocol")
    figure(main, radial)
    table = [
        "| Model | IoU | Eligible GT | TP | FP | Recall (%) | Precision (%) | AP (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall:
        cells = [MODEL[row["model"]], row["iou"], row["n_gt"], row["n_tp"], row["n_fp"],
                 *(estimate(row, metric) for metric in ("recall", "precision", "ap"))]
        table.append("| " + " | ".join(map(str, cells)) + " |")
    radial_table = ["| Radial band | Eligible GT | TP | Recall (%) |", "|---|---:|---:|---:|"]
    for row in radial:
        radial_table.append(f"| {BINS[row['key']]} ({row['key']}) | {row['n_gt']} | "
                            f"{row['n_tp']} | {estimate(row, 'recall')} |")
    paired = next(r for r in archived("aggregate/comparisons")
                  if r["group"] == "overall" and r["baseline"] == "yolo1024"
                  and r["iou"] == .3 and r["metric"] == "recall")
    frames, clips = reference["frames"], reference["clips"]
    scenes = len({row["scene"] for row in logs})
    runtime = sum(row["elapsed_seconds"] for row in logs)
    return f"""## 8 Real overhead fisheye evaluation

**Research question.** Does a fisheye-specific detector improve clean-image person detection on a fixed WEPDTOF sample, and how does recall vary with radial position? The study compares RAPiD at 1024 pixels with YOLO11n at 1024 and 640 pixels on the same {frames} ordered frames from {scenes} scenes and {clips} clips [11]. Sampling used seed 0, balanced scene and clip quotas, and one random frame per temporal stratum, independent of detections. RAPiD predicts rotated boxes. Its locally verified checkpoint is `pL1_MWHB1024_Mar11_4000.ckpt` from release v0.1, evaluated on CPU using upstream revision `3e55294e0e419166bf152a15271c6b2fbd75b5cd` [10]. See the [frozen comparison protocol](../docs/rapid_protocol_v1.1.md) for the checkpoint and manifest hashes.

**Evaluation.** The shared scorer uses clipped upright enclosing boxes, the frozen ROI rules, confidence-ordered one-to-one matching and a 300-detection cap applied before ROI exclusion. Precision and recall use confidence 0.25. The 101-point AP uses a score floor of 0.001. The intervals in brackets are percentile 95% intervals from {decision['resamples']:,} clip bootstrap resamples. The two columns of thresholded counts refer to matched true positives and unmatched false positives.

*Table 2. Clean detector comparison on the full frozen sample.*

{chr(10).join(table)}

**Main result.** At IoU 0.30, RAPiD recall exceeded YOLO11n 1024 by {percent(paired['delta'])} percentage points (paired 95% interval {percent(paired['delta_ci']['low'])} to {percent(paired['delta_ci']['high'])}). RAPiD met the frozen 50% point-estimate rule (mechanical decision **{decision['decision']}**). The interval for RAPiD recall spans 50%, so the study does not establish recall above that threshold on unseen clips. The clean logs record {len(failures)} failures and {runtime:.2f} seconds of summed frame processing, excluding model setup and aggregation.

**Radial position.** On the {radial[0]['frames']} frames with fixed fisheye circle estimates, RAPiD recall at IoU 0.30 decreased from the inner to the outer band. These are descriptive group differences. Scene composition, person size, pose, and occlusion may vary with position.

*Table 3. RAPiD recall at IoU 0.30 within the circle-covered subset.*

{chr(10).join(radial_table)}

![Clean recall with clip bootstrap intervals by model and radial band](figures/fig_rapid_clean_recall.svg)

*Figure 3. Recall at confidence 0.25 and IoU 0.30. Points are pooled estimates and bars are 95% clip bootstrap intervals. Panel A uses all {frames} frames. Panel B uses the {radial[0]['frames']}-frame radial subset.*

**Scope and limitations.** The results cover one frozen sample, one RAPiD checkpoint and CPU inference. Possible training or source-footage overlap has not been ruled out. The comparison is distinct from the published WEPDTOF benchmark. The researcher approved the non-adaptive robustness design on 29 November 2026. Real-data readiness, pilot and full robustness evaluation remain pending because checkpoint usage terms for the exact asset could not be verified. White-box PGD remains a separate unresolved question. The clean comparison establishes no robustness outcome.

**Reproduction from archived outputs.** Run `python report/build_report.py --clean-only` from the repository root with the existing environment. It reads only committed aggregate and log JSON from `{BASELINE}` and regenerates these tables and the figure. Neither the checkpoint nor dataset files are needed.

## 9 Clean-study discussion

The COCO study shows why detection confidence alone cannot account for missed people. The completed WEPDTOF comparison shows higher pooled clean recall for RAPiD than for YOLO11n on the same archived sample. The radial differences show where recall varied in this dataset. The models differ in training data, architecture and box representation, so this comparison cannot isolate the contribution of rotation-aware prediction.

**Ethics and licensing.** WEPDTOF contains people recorded in overhead views. The published dataset terms limit use to non-commercial research, with attribution. This report reproduces aggregate data only. The exact RAPiD checkpoint terms remain unresolved. See the [approval record](../docs/RAPID_ADVERSARIAL_PROTOCOL.md#approval-record) for the evidence and execution decision.

**Future work.** A separately specified YOLO11n benchmark could measure sensitivity to fixed image-quality changes on the same frames. Its outcomes would apply to that detector and protocol. Fit-for-purpose validation on independent cameras and source footage is also needed. The approved RAPiD image-quality study awaits the checkpoint usage terms, and RAPiD white-box PGD remains unresolved.
"""


WEPDTOF_REFERENCE = (
    '[11] Tezcan, Duan, Cokbas, Ishwar and Konrad. '
    '[WEPDTOF: A Dataset and Benchmark Algorithms for In-the-Wild People Detection and '
    'Tracking from Overhead Fisheye Cameras]'
    '(https://openaccess.thecvf.com/content/WACV2022/html/Tezcan_WEPDTOF_A_Dataset_and_Benchmark_Algorithms_for_In-the-Wild_People_Detection_WACV_2022_paper.html). '
    'WACV, 2022.'
)


def with_clean_section(markdown, section, *, robustness=""):
    before = markdown.split("## Acknowledgements", 1)
    if len(before) != 2:
        raise ValueError("Missing acknowledgement section")
    body, tail = before
    body = body.split("## 8 Real overhead fisheye evaluation", 1)[0].rstrip()
    body = re.sub(r"(?ms)^## 6 (?:Next steps|Scope of preliminary findings)\n.*?(?=^## 7 )",
                  "## 6 Scope of preliminary findings\n\n"
                  "The preliminary COCO study used synthetic shifts and a separate digital PGD comparison. "
                  "Section 8 reports the later clean evaluation on real overhead fisheye frames. "
                  "The present image-quality study and the earlier PGD comparison answer different questions.\n\n",
                  body)
    overview = ("A separate clean study compares RAPiD and YOLO11n on a frozen WEPDTOF sample. "
                "RAPiD had higher pooled recall and recall varied by radial band. "
                "The proposed WEPDTOF image-quality benchmark remains unexecuted.")
    completed = ("A separate clean study compares RAPiD and YOLO11n on a frozen WEPDTOF sample. "
                 "RAPiD had higher pooled recall and recall varied by radial band. "
                 "The separate YOLO11n study found that both blur recall intervals included zero "
                 "while AP30 declined at both blur levels. RAPiD robustness remains unmeasured.")
    body = body.replace(overview, "").replace(completed, "")
    body = body.replace("\n## 1 Introduction",
                        f"\n{completed if robustness else overview}\n\n## 1 Introduction", 1)
    body = re.sub(r"\n{3,}", "\n\n", body)
    body = re.sub(r"(?m)^\*\*Preliminary results\*\*.*$",
                  "**Research report** | Preliminary COCO study and two completed WEPDTOF evaluations",
                  body)
    if robustness:
        section = section.replace(
            "A separately specified YOLO11n benchmark could measure sensitivity to fixed image-quality changes "
            "on the same frames. Its outcomes would apply to that detector and protocol.",
            "Section 10 reports the separate YOLO11n image-quality benchmark on the same frames. "
            "Its outcomes apply to that detector and protocol.",
        )
    text = f"{body}\n\n{section}\n{robustness}\n## Acknowledgements{tail}".rstrip()
    if WEPDTOF_REFERENCE not in text:
        text += "\n\n" + WEPDTOF_REFERENCE
    return text + "\n"
