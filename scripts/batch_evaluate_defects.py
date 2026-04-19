#!/usr/bin/env python3
"""
Batch-evaluate injected video defects over multiple seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from detect_video_defects import detect_video
from inject_video_defects import inject_video


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run multiple injection + detection trials and summarize metrics."
    )
    ap.add_argument("--input", required=True, help="Clean input video path")
    ap.add_argument("--output-dir", required=True, help="Output directory for this batch")
    ap.add_argument("--seed-start", type=int, default=1, help="First seed. Default: 1")
    ap.add_argument("--num-seeds", type=int, default=8, help="Number of seeds. Default: 8")
    ap.add_argument("--defect-ratio", type=float, default=0.02, help="Defect ratio. Default: 0.02")
    ap.add_argument("--max-span", type=int, default=2, help="Maximum event span. Default: 2")
    ap.add_argument("--min-gap", type=int, default=6, help="Minimum gap. Default: 6")
    ap.add_argument("--freeze-lookback", type=int, default=8, help="Freeze lookback. Default: 8")
    ap.add_argument("--threshold-z", type=float, default=4.5, help="Detector threshold. Default: 4.5")
    ap.add_argument("--work-max-side", type=int, default=480, help="Detector work size. Default: 480")
    ap.add_argument("--patch-size", type=int, default=32, help="Detector patch size. Default: 32")
    ap.add_argument(
        "--keep-videos",
        action="store_true",
        help="Keep injected videos and annotated videos for each trial.",
    )
    return ap.parse_args()


def normalize_detect_type(detection: dict) -> str:
    defect_type = detection["defect_type"]
    if defect_type in {"bad_region", "transient_artifact"}:
        return "bad_region"
    return defect_type


def greedy_match(gt_frames: list[int], det_frames: list[int], tolerance: int) -> list[tuple[int, int]]:
    unmatched = set(range(len(det_frames)))
    matches = []
    for gt in gt_frames:
        candidates = [idx for idx in unmatched if abs(det_frames[idx] - gt) <= tolerance]
        if not candidates:
            continue
        best = min(candidates, key=lambda idx: (abs(det_frames[idx] - gt), det_frames[idx]))
        unmatched.remove(best)
        matches.append((gt, det_frames[best]))
    return matches


def compare_trial(manifest: dict, detections: list[dict], tolerance: int = 1) -> dict:
    gt_frames = sorted(
        frame
        for event in manifest["events"]
        for frame in range(event["start_frame"], event["end_frame"] + 1)
    )
    det_frames = sorted(d["frame_idx"] for d in detections)
    exact_matches = greedy_match(gt_frames, det_frames, tolerance=0)
    tol_matches = greedy_match(gt_frames, det_frames, tolerance=tolerance)

    gt_frame_to_event = {}
    for event in manifest["events"]:
        for frame in range(event["start_frame"], event["end_frame"] + 1):
            gt_frame_to_event[frame] = event

    det_by_frame = {d["frame_idx"]: d for d in detections}
    exact_type_hits = 0
    exact_subtype_hits = 0
    for gt_frame, det_frame in exact_matches:
        event = gt_frame_to_event[gt_frame]
        detection = det_by_frame[det_frame]
        if normalize_detect_type(detection) == event["defect_type"]:
            exact_type_hits += 1
        if event["defect_type"] == "bad_region":
            expected = str(event["params"].get("mode"))
            if detection.get("defect_subtype") == expected:
                exact_subtype_hits += 1

    matched_tol_gt = {gt for gt, _ in tol_matches}
    event_any_hits = 0
    event_full_hits = 0
    for event in manifest["events"]:
        event_frames = list(range(event["start_frame"], event["end_frame"] + 1))
        num_hit = sum(1 for frame in event_frames if frame in matched_tol_gt)
        if num_hit > 0:
            event_any_hits += 1
        if num_hit == len(event_frames):
            event_full_hits += 1

    exact_tp = len(exact_matches)
    tol_tp = len(tol_matches)
    total_gt = len(gt_frames)
    total_det = len(det_frames)

    return {
        "gt_frame_count": total_gt,
        "detected_frame_count": total_det,
        "exact_tp": exact_tp,
        "tol1_tp": tol_tp,
        "frame_recall_exact": round(exact_tp / max(1, total_gt), 4),
        "frame_recall_tol1": round(tol_tp / max(1, total_gt), 4),
        "frame_precision_exact": round(exact_tp / max(1, total_det), 4) if total_det else 0.0,
        "frame_precision_tol1": round(tol_tp / max(1, total_det), 4) if total_det else 0.0,
        "event_recall_any_tol1": round(event_any_hits / max(1, len(manifest["events"])), 4),
        "event_recall_full_tol1": round(event_full_hits / max(1, len(manifest["events"])), 4),
        "type_accuracy_exact": round(exact_type_hits / max(1, exact_tp), 4) if exact_tp else 0.0,
        "bad_region_subtype_accuracy_exact": round(
            exact_subtype_hits
            / max(1, sum(1 for gt_frame, _ in exact_matches if gt_frame_to_event[gt_frame]["defect_type"] == "bad_region"))
        )
        if exact_tp
        else 0.0,
        "false_positive_frames_exact": sorted(set(det_frames) - set(gt_frames)),
    }


def write_summary_csv(path: Path, trial_rows: list[dict]) -> None:
    fieldnames = [
        "seed",
        "gt_frame_count",
        "detected_frame_count",
        "frame_recall_exact",
        "frame_recall_tol1",
        "frame_precision_exact",
        "frame_precision_tol1",
        "event_recall_any_tol1",
        "event_recall_full_tol1",
        "type_accuracy_exact",
        "bad_region_subtype_accuracy_exact",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in trial_rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_dir = output_dir / "clean_baseline"
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean_summary = detect_video(
        input_path=args.input,
        report_json_path=str(clean_dir / "clean.detect.json"),
        report_csv_path=str(clean_dir / "clean.detect.csv"),
        annotated_video_path=str(clean_dir / "clean.annotated.mp4") if args.keep_videos else None,
        work_max_side=args.work_max_side,
        temporal_radius=2,
        patch_size=args.patch_size,
        threshold_z=args.threshold_z,
    )

    trial_rows = []
    trial_details = []
    for seed in range(args.seed_start, args.seed_start + args.num_seeds):
        trial_dir = output_dir / f"seed_{seed:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        injected_video = trial_dir / "injected.mp4"
        manifest_path = trial_dir / "manifest.json"
        detect_json = trial_dir / "detect.json"
        detect_csv = trial_dir / "detect.csv"
        annotated_video = trial_dir / "annotated.mp4"

        manifest = inject_video(
            input_path=args.input,
            output_path=str(injected_video),
            manifest_path=str(manifest_path),
            defect_ratio=args.defect_ratio,
            max_span=args.max_span,
            min_gap=args.min_gap,
            seed=seed,
            freeze_lookback=args.freeze_lookback,
        )
        detect_summary = detect_video(
            input_path=str(injected_video),
            report_json_path=str(detect_json),
            report_csv_path=str(detect_csv),
            annotated_video_path=str(annotated_video) if args.keep_videos else None,
            work_max_side=args.work_max_side,
            temporal_radius=2,
            patch_size=args.patch_size,
            threshold_z=args.threshold_z,
        )
        metrics = compare_trial(manifest, detect_summary["detections"], tolerance=1)
        row = {"seed": seed, **metrics}
        trial_rows.append(row)
        trial_details.append(
            {
                "seed": seed,
                "manifest_path": str(manifest_path),
                "detect_json_path": str(detect_json),
                "metrics": metrics,
            }
        )

        if not args.keep_videos:
            injected_video.unlink(missing_ok=True)
            annotated_video.unlink(missing_ok=True)

    aggregates = {}
    aggregate_keys = [
        "frame_recall_exact",
        "frame_recall_tol1",
        "frame_precision_exact",
        "frame_precision_tol1",
        "event_recall_any_tol1",
        "event_recall_full_tol1",
        "type_accuracy_exact",
        "bad_region_subtype_accuracy_exact",
    ]
    for key in aggregate_keys:
        values = [row[key] for row in trial_rows]
        aggregates[key] = {
            "mean": round(sum(values) / max(1, len(values)), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        }

    summary = {
        "input_video": args.input,
        "settings": {
            "seed_start": args.seed_start,
            "num_seeds": args.num_seeds,
            "defect_ratio": args.defect_ratio,
            "max_span": args.max_span,
            "min_gap": args.min_gap,
            "freeze_lookback": args.freeze_lookback,
            "threshold_z": args.threshold_z,
            "work_max_side": args.work_max_side,
            "patch_size": args.patch_size,
        },
        "clean_baseline": {
            "num_detections": clean_summary["num_detections"],
            "json_report": str(clean_dir / "clean.detect.json"),
            "csv_report": str(clean_dir / "clean.detect.csv"),
        },
        "aggregates": aggregates,
        "trials": trial_details,
    }

    summary_json = output_dir / "summary.json"
    summary_csv = output_dir / "summary.csv"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary_csv(summary_csv, trial_rows)

    print(f"Batch output dir: {output_dir}")
    print(f"Clean baseline detections: {clean_summary['num_detections']}")
    print(f"Summary JSON: {summary_json}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Mean frame recall tol1: {summary['aggregates']['frame_recall_tol1']['mean']:.4f}")
    print(f"Mean event recall full tol1: {summary['aggregates']['event_recall_full_tol1']['mean']:.4f}")


if __name__ == "__main__":
    main()
