"""Render the completed YOLO11n study from shareable aggregate evidence."""

import argparse
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path

from clean_fisheye import REPORT, ROOT, archived, percent


ARCHIVE = REPORT / "data/yolo11n_v1.json"
STAGE = ROOT / "results/phase2_yolo11n/robustness_v1/run-full"
LABELS = {
    "identity": "Archived clean",
    "noise-2": "Gaussian noise SD 2",
    "noise-8": "Gaussian noise SD 8",
    "blur-1": "Gaussian blur sigma 1",
    "blur-2": "Gaussian blur sigma 2",
    "brightness-08": "Brightness x0.8",
    "brightness-12": "Brightness x1.2",
    "contrast-08": "Contrast x0.8",
    "contrast-12": "Contrast x1.2",
    "jpeg-90": "JPEG quality 90",
    "jpeg-50": "JPEG quality 50",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(source):
    """Export aggregate evidence only, excluding images, input lists and predictions."""
    raw = (source / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    validation = json.loads((source / "validation.json").read_bytes())
    stats_raw = (source / "analysis_v1/statistics.json").read_bytes()
    statistics = json.loads(stats_raw)
    packet_count = sum(1 for _ in (source / "frames").glob("*/*.json"))
    if (len(manifest["manifest"]) != 200 or manifest["protocol"] != "yolo11n-v1"
            or manifest["config"]["conditions"] != list(LABELS) or manifest["config"]["seed"] != 2026
            or not validation["passed"] or validation["pairs"] != 2200
            or validation["expected_pairs"] != 2200 or validation["resumed"] != 2200
            or validation["failures"] or validation["skipped_pairs"] or packet_count != 2200
            or not digest(raw) == statistics["run_digest"] == validation["run_digest"]):
        raise ValueError("Completed full-run validation and matching manifest required")
    bundle = dict(
        run=manifest["config"], provenance=manifest["provenance"],
        environment={k: manifest[k] for k in ("python", "opencv", "opencv_build", "numpy", "torch")},
        implementation=manifest["implementation"], statistics=statistics, validation=validation,
        local_artifacts_bytes=sum(p.stat().st_size for p in source.rglob("*") if p.is_file()),
        source_statistics_sha256=digest(stats_raw),
    )
    validate_aggregates(bundle)
    ARCHIVE.parent.mkdir(exist_ok=True)
    ARCHIVE.write_text(json.dumps(bundle, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
                       encoding="utf-8", newline="\n")


def validate_aggregates(bundle):
    """Verify the full matrix and reconcile identity estimates with the historic archive."""
    stats = bundle["statistics"]
    v = bundle["validation"]
    raw = json.dumps(stats, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if (not v["passed"] or stats["run_digest"] != v["run_digest"] or v["pairs"] != 2200
            or v["resumed"] != 2200 or v["failures"] or v["skipped_pairs"]
            or digest(raw) != bundle["source_statistics_sha256"]):
        raise ValueError("Unvalidated aggregate archive")
    overall = {(r["iou"], r["model"]): r for r in stats["metrics"] if r["group"] == "overall"}
    expected = {(iou, condition) for iou in (.3, .5) for condition in LABELS}
    if overall.keys() != expected or any(r["frames"] != 200 or r["clips"] != 16 for r in overall.values()):
        raise ValueError("Overall condition matrix differs from protocol")
    pairs = {(r["iou"], r["condition"], r["metric"]): r
             for r in stats["comparisons"] if r["group"] == "overall"}
    pair_keys = {(iou, c, metric) for iou, c in expected if c != "identity"
                 for metric in ("recall", "precision", f"AP{round(iou*100)}")}
    if pairs.keys() != pair_keys:
        raise ValueError("Missing overall paired comparison")
    for (iou, condition, metric), row in pairs.items():
        key = "ap" if metric.startswith("AP") else metric
        clean, modified = overall[iou,"identity"][key], overall[iou,condition][key]
        delta = None if clean is None or modified is None else (modified - clean) * 100
        if (row["identity"], row["modified"], row["delta_pp"]) != (clean, modified, delta):
            raise ValueError("Overall paired comparison disagrees with pooled metrics")
    historical = {r["iou"]: r for r in archived("aggregate/metrics")
                  if r["group"] == "overall" and r["model"] == "yolo1024"}
    keys = ("n_gt", "n_tp", "n_fp", "recall", "precision", "ap", "ci")
    if historical.keys() != {.3, .5}:
        raise ValueError("Missing original clean evaluation reference")
    for iou, ref in historical.items():
        if any(overall[iou, "identity"][key] != ref[key] for key in keys):
            raise ValueError("Identity aggregate differs from original clean evaluation")
    return overall, pairs


def export_csv(stats):
    """Flat report CSVs retain denominators, percent units and finite draw counts."""
    def write(name, rows):
        path = ARCHIVE.with_name(name)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    metrics = []
    for row in stats["metrics"]:
        entry = {k: row[k] for k in ("group", "key", "frames", "clips", "model", "iou",
                                    "n_gt", "n_tp", "n_fp")}
        for metric in ("recall", "precision", "ap"):
            entry[f"{metric}_pct"] = as_pct(row[metric])
            ci = row["ci"][metric]
            entry.update({f"{metric}_{k}_pct": as_pct(ci[k]) for k in ("low", "high")})
            entry[f"{metric}_finite"] = ci["finite"]
        metrics.append(entry)
    write("yolo11n_v1_metrics.csv", metrics)
    write("yolo11n_v1_comparisons.csv", [
        {**{k: r[k] for k in ("group", "key", "condition", "iou", "metric", "delta_pp", "relative_pct")},
         "clean_pct": as_pct(r["identity"]), "modified_pct": as_pct(r["modified"]),
         "low_pp": r["ci_pp"]["low"], "high_pp": r["ci_pp"]["high"], "finite": r["ci_pp"]["finite"]}
        for r in stats["comparisons"]])


def figure(pairs):
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({"svg.hashsalt": "yolo11n-robustness-v1", "svg.fonttype": "none", "font.size": 9}):
        fig = Figure(figsize=(7.1, 3.3), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        conditions = list(LABELS)[1:]
        for ax, metric in zip(axes, ("recall", "precision"), strict=True):
            for yi, condition in enumerate(conditions):
                row = pairs[.3, condition, metric]
                if row["ci_pp"]["finite"]:
                    ax.hlines(yi, row["ci_pp"]["low"], row["ci_pp"]["high"], color="#315e79", linewidth=1.5)
                if row["delta_pp"] is not None:
                    ax.plot(row["delta_pp"], yi, "o", color="#193849", ms=4)
            ax.axvline(0, color="#808080", linewidth=.8)
            ax.grid(axis="x", alpha=.25)
            ax.set(title=metric.capitalize(), xlabel="Change (percentage points)")
        axes[0].set_yticks(range(len(conditions)), [LABELS[c] for c in conditions])
        axes[0].invert_yaxis()
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
    path = REPORT / "figures/fig_yolo11n_image_quality.svg"
    path.write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n",
                    encoding="utf-8", newline="\n")


def as_pct(value):
    return None if value is None else 100 * value


def display(value):
    return "NA" if value is None else percent(value)


def signed(value):
    return "NA" if value is None else ("0.00" if round(value, 2) == 0 else f"{value:+.2f}")


def yolo_section():
    bundle = json.loads(ARCHIVE.read_bytes())
    overall, pairs = validate_aggregates(bundle)
    export_csv(bundle["statistics"])
    figure(pairs)
    v, p = bundle["validation"], bundle["provenance"]
    table = ["| Condition | Recall 0.30 (%) | Precision 0.30 (%) | AP30 (%) | Recall 0.50 (%) | Precision 0.50 (%) | AP50 (%) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    contrasts = ["| Condition | TP | FP | Recall change (pp) | Paired 95% interval (pp) | Relative change (%) |",
                 "|---|---:|---:|---:|---:|---:|"]
    for condition, name in LABELS.items():
        values = [display(overall[iou, condition][metric]) for iou in (.3,.5)
                  for metric in ("recall","precision","ap")]
        table.append("| " + " | ".join([name, *values]) + " |")
        if condition != "identity":
            row = pairs[.3, condition, "recall"]
            ci = row["ci_pp"]
            metric_row = overall[.3, condition]
            contrasts.append(f"| {name} | {metric_row['n_tp']} | {metric_row['n_fp']} | {signed(row['delta_pp'])} | "
                             f"[{signed(ci['low'])}, {signed(ci['high'])}] | {signed(row['relative_pct'])} |")
    blur = [pairs[.3, f"blur-{n}", "recall"] for n in (1,2)]
    primary = [r for (iou, _, metric), r in pairs.items() if iou == .3 and metric == "recall"]
    below = sum(r["ci_pp"]["high"] is not None and r["ci_pp"]["high"] < 0 for r in primary)
    above = sum(r["ci_pp"]["low"] is not None and r["ci_pp"]["low"] > 0 for r in primary)
    spans = sum(r["ci_pp"]["low"] is not None and r["ci_pp"]["low"] <= 0 <= r["ci_pp"]["high"]
                for r in primary)
    blur_ap = [pairs[.3, f"blur-{n}", "AP30"]["delta_pp"] for n in (1,2)]
    baseline = overall[.3, "identity"]
    runtime = v["resources"]
    storage = bundle["local_artifacts_bytes"] / 2**20
    return f"""## 10 Separate YOLO11n image-quality benchmark

**Objective and provenance.** Test whether fixed changes in image quality alter the performance of the frozen COCO-pretrained YOLO11n Detect checkpoint on real overhead fisheye footage. The working hypothesis concerns loss of spatial detail under blur. The existing 1024-pixel rectangular CPU pipeline used unchanged weights with SHA-256 `{p['checkpoint_sha256']}` and eight CPU threads. The [protocol v1](../docs/YOLO11N_ROBUSTNESS_PROTOCOL.md) binds the ordered 200-frame WEPDTOF sample, the 172-frame radial subset, all eleven conditions and the transform seed.

**Method.** Compare each modified condition with the paired archived clean YOLO11n predictions after validating the fresh identity controls. Use the frozen upright matching and ROI rules, confidence 0.25 for pooled recall and precision, and 101-point AP with the frozen score floor. The primary endpoint is recall change at IoU 0.30. Intervals use 1,000 shared clip bootstrap draws. These are pointwise intervals without multiplicity adjustment. Scene, clip and radial summaries are exploratory. Relative change is undefined at a zero clean denominator.

**Completion.** The first-frame readiness check and both independent 16-frame pilot passes met their acceptance criteria. The full run accepted {v['pairs']:,} of {v['expected_pairs']:,} pairs, with {v['failures']} failed and {v['skipped_pairs']} skipped. All 200 identity controls matched the archived predictions within the frozen tolerances. A verification resume accepted all {v['resumed']:,} packets without changing them. The clean reference at IoU 0.30 matched {baseline['n_tp']:,} of {baseline['n_gt']:,} eligible ground-truth annotations.

*Table 4. Pooled YOLO11n performance by condition. The clean reference uses the same 200 frames.*

{chr(10).join(table)}

*Table 5. Primary paired recall comparisons at IoU 0.30. Counts use confidence 0.25. Recall divides TP by {baseline['n_gt']:,} eligible annotations. Precision divides TP by TP + FP. Intervals and absolute changes are in percentage points (pp).*

{chr(10).join(contrasts)}

![Paired recall and precision changes at IoU 0.30](figures/fig_yolo11n_image_quality.svg)

*Figure 4. Modified minus archived clean at IoU 0.30 and confidence 0.25. Markers show pooled differences. Horizontal lines show pointwise 95% paired clip intervals. Axes are labeled separately to preserve readability.*

**Discussion.** At blur sigma 1 and 2, paired recall changed by {signed(blur[0]['delta_pp'])} and {signed(blur[1]['delta_pp'])} percentage points, while AP30 changed by {signed(blur_ap[0])} and {signed(blur_ap[1])} points. This separates thresholded detection from performance across confidence levels. Of the {len(primary)} primary pointwise intervals, {below} were wholly below zero, {above} wholly above zero and {spans} included zero. The magnitudes describe these fixed transformations. The blur intervals allow both gains and losses in recall. Sixteen clips from 14 scenes provide limited independent information, particularly where clips share a scene. Relative changes are sensitive to the low clean recall. The findings concern one checkpoint, upright geometry and this sample. RAPiD robustness remains unmeasured, and white-box PGD remains a separate unresolved question.

**Resource use and reproduction.** The validated invocation took {v['total_wall']/60:.2f} minutes wall time and {v['total_cpu']/60:.2f} process CPU minutes. Processing used {runtime['processing_wall']/60:.2f} minutes wall time, peak working set was {runtime['peak_working_set_bytes']/2**20:.1f} MiB, and local run artifacts occupied {storage:.2f} MiB. The archive-only build uses the tracked [aggregate JSON](data/yolo11n_v1.json) and regenerates the [metrics CSV](data/yolo11n_v1_metrics.csv), [paired CSV](data/yolo11n_v1_comparisons.csv) and figure. See the [README](../README.md) for configuration identity, analysis and resume commands.

**Research scope.** Individual offline non-commercial evaluation used the documented AGPL-3.0 YOLO11n asset and attributed WEPDTOF research data. The report and aggregate exports contain no images or individual predictions. A future study should use independent sites and pre-register additional conditions before evaluation.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STAGE)
    snapshot(parser.parse_args().source)
