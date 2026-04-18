#!/usr/bin/env python3
"""
Detect transient video defects without a golden reference video.

The detector builds a temporal reference from neighboring frames, measures
global and local deviations, and uses robust outlier scoring to report
transient anomalies such as flicker, noise, and broken render regions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Detect transient defects in a video without a golden reference."
    )
    ap.add_argument("--input", required=True, help="Input video path")
    ap.add_argument(
        "--report-json",
        default=None,
        help="Output JSON report path",
    )
    ap.add_argument(
        "--report-csv",
        default=None,
        help="Output CSV report path",
    )
    ap.add_argument(
        "--annotated-video",
        default=None,
        help="Optional output video with anomaly overlays",
    )
    ap.add_argument(
        "--work-max-side",
        type=int,
        default=480,
        help="Maximum side length used for detection. Default: 480",
    )
    ap.add_argument(
        "--temporal-radius",
        type=int,
        default=2,
        help="Neighbor radius used to build the temporal reference. Default: 2",
    )
    ap.add_argument(
        "--threshold-z",
        type=float,
        default=5.0,
        help="Robust z-score threshold for defect reporting. Default: 5.0",
    )
    ap.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec used for the optional annotated video. Default: mp4v",
    )
    return ap.parse_args()


def open_video(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")
    return cap


def fit_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    if max(width, height) <= max_side:
        return width, height
    scale = max_side / float(max(width, height))
    out_w = max(16, int(round(width * scale)))
    out_h = max(16, int(round(height * scale)))
    return out_w, out_h


def load_work_frames(
    path: str, max_side: int
) -> tuple[list[np.ndarray], float, int, int, int, int]:
    cap = open_video(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    work_w, work_h = fit_size(src_w, src_h, max_side)

    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != work_w or frame.shape[0] != work_h:
            frame = cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError("The input video contains no frames.")

    return frames, fps, src_w, src_h, work_w, work_h


def robust_zscores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    scale = 1.4826 * mad
    if scale < 1e-6:
        return np.zeros_like(values)
    return (values - median) / scale


def temporal_reference(frames: list[np.ndarray], index: int, radius: int) -> np.ndarray:
    neighbor_frames = []
    start = max(0, index - radius)
    end = min(len(frames), index + radius + 1)
    for j in range(start, end):
        if j == index:
            continue
        neighbor_frames.append(frames[j])

    if not neighbor_frames:
        return frames[index]

    stack = np.stack(neighbor_frames, axis=0).astype(np.float32)
    return np.median(stack, axis=0).astype(np.uint8)


def compute_component_stats(mask: np.ndarray) -> tuple[float, float, float, int, list[int] | None]:
    area = float(mask.shape[0] * mask.shape[1])
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest_ratio = 0.0
    small_ratio = 0.0
    component_count = max(0, num_labels - 1)
    largest_bbox: list[int] | None = None
    small_area_limit = max(6, int(area * 0.0004))

    for label in range(1, num_labels):
        x, y, w, h, comp_area = stats[label].tolist()
        ratio = comp_area / area
        if comp_area <= small_area_limit:
            small_ratio += ratio
        if ratio > largest_ratio:
            largest_ratio = ratio
            largest_bbox = [int(x), int(y), int(w), int(h)]

    mask_area_ratio = float(mask.mean() / 255.0)
    return mask_area_ratio, largest_ratio, small_ratio, component_count, largest_bbox


def extract_features(
    frames: list[np.ndarray], fps: float, temporal_radius: int
) -> tuple[list[dict], np.ndarray]:
    results: list[dict] = []
    global_diff_mean = []

    for frame_idx, frame in enumerate(frames):
        ref = temporal_reference(frames, frame_idx, temporal_radius)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        prev_gray = cv2.cvtColor(frames[max(0, frame_idx - 1)], cv2.COLOR_BGR2GRAY)
        next_gray = cv2.cvtColor(
            frames[min(len(frames) - 1, frame_idx + 1)], cv2.COLOR_BGR2GRAY
        )

        diff = cv2.absdiff(gray, gray_ref).astype(np.float32)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        lap_ref = np.abs(cv2.Laplacian(gray_ref, cv2.CV_32F))
        highfreq_excess = max(0.0, float(np.mean(lap) - np.mean(lap_ref))) / 255.0
        brightness_jump = abs(float(np.mean(gray) - np.mean(gray_ref))) / 255.0
        prev_curr_mean = float(np.mean(cv2.absdiff(prev_gray, gray))) / 255.0
        curr_next_mean = float(np.mean(cv2.absdiff(gray, next_gray))) / 255.0
        neighbor_diff_mean = float(np.mean(cv2.absdiff(prev_gray, next_gray))) / 255.0

        median = float(np.median(diff))
        mad = float(np.median(np.abs(diff - median)))
        robust_sigma = 1.4826 * mad
        diff_threshold = max(12.0, median + 4.0 * robust_sigma)
        mask = (diff > diff_threshold).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        mask_area_ratio, largest_ratio, small_ratio, component_count, largest_bbox = (
            compute_component_stats(mask)
        )

        diff_mean = float(np.mean(diff)) / 255.0
        diff_p99 = float(np.percentile(diff, 99.0)) / 255.0

        results.append(
            {
                "frame_idx": frame_idx,
                "time_sec": round(frame_idx / fps, 4) if fps > 0 else None,
                "diff_mean": diff_mean,
                "diff_p99": diff_p99,
                "brightness_jump": brightness_jump,
                "highfreq_excess": highfreq_excess,
                "prev_curr_mean": prev_curr_mean,
                "curr_next_mean": curr_next_mean,
                "neighbor_diff_mean": neighbor_diff_mean,
                "mask_area_ratio": mask_area_ratio,
                "largest_component_ratio": largest_ratio,
                "small_component_ratio": small_ratio,
                "component_count": component_count,
                "bbox": largest_bbox,
            }
        )
        global_diff_mean.append(diff_mean)

    return results, np.asarray(global_diff_mean, dtype=np.float32)


def add_peak_scores(results: list[dict], global_diff_mean: np.ndarray) -> None:
    peak_values = []
    for idx, value in enumerate(global_diff_mean):
        prev_value = global_diff_mean[idx - 1] if idx > 0 else value
        next_value = global_diff_mean[idx + 1] if idx + 1 < len(global_diff_mean) else value
        peak = float(value - 0.5 * (prev_value + next_value))
        results[idx]["peak_diff"] = peak
        peak_values.append(peak)

    peak_z = robust_zscores(np.asarray(peak_values, dtype=np.float32))
    diff_z = robust_zscores(np.asarray([r["diff_mean"] for r in results], dtype=np.float32))
    diff_p99_z = robust_zscores(np.asarray([r["diff_p99"] for r in results], dtype=np.float32))
    bright_z = robust_zscores(
        np.asarray([r["brightness_jump"] for r in results], dtype=np.float32)
    )
    hf_z = robust_zscores(
        np.asarray([r["highfreq_excess"] for r in results], dtype=np.float32)
    )
    area_z = robust_zscores(
        np.asarray([r["mask_area_ratio"] for r in results], dtype=np.float32)
    )
    neighbor_z = robust_zscores(
        np.asarray([r["neighbor_diff_mean"] for r in results], dtype=np.float32)
    )
    largest_z = robust_zscores(
        np.asarray([r["largest_component_ratio"] for r in results], dtype=np.float32)
    )
    small_z = robust_zscores(
        np.asarray([r["small_component_ratio"] for r in results], dtype=np.float32)
    )
    comp_z = robust_zscores(
        np.asarray([r["component_count"] for r in results], dtype=np.float32)
    )

    for idx, result in enumerate(results):
        result["z_diff_mean"] = float(diff_z[idx])
        result["z_diff_p99"] = float(diff_p99_z[idx])
        result["z_brightness_jump"] = float(bright_z[idx])
        result["z_highfreq_excess"] = float(hf_z[idx])
        result["z_mask_area_ratio"] = float(area_z[idx])
        result["z_neighbor_diff_mean"] = float(neighbor_z[idx])
        result["z_largest_component_ratio"] = float(largest_z[idx])
        result["z_small_component_ratio"] = float(small_z[idx])
        result["z_component_count"] = float(comp_z[idx])
        result["z_peak_diff"] = float(peak_z[idx])


def classify_frame(result: dict, threshold_z: float) -> tuple[bool, str, float]:
    min_side_diff = min(result["prev_curr_mean"], result["curr_next_mean"])
    flicker_score = max(
        result["z_brightness_jump"] + 0.8 * result["z_mask_area_ratio"],
        result["z_diff_mean"] + 0.4 * result["z_peak_diff"],
    )
    noise_score = (
        result["z_highfreq_excess"]
        + 0.45 * result["z_small_component_ratio"]
        + 0.25 * result["z_component_count"]
        + 0.20 * result["z_peak_diff"]
    )
    region_score = (
        result["z_largest_component_ratio"]
        + 0.55 * result["z_diff_p99"]
        + 0.35 * result["z_peak_diff"]
    )
    generic_score = max(
        result["z_diff_mean"],
        result["z_diff_p99"],
        result["z_mask_area_ratio"] + 0.25 * result["z_peak_diff"],
    )

    scores = {
        "flicker": float(flicker_score),
        "noise": float(noise_score),
        "bad_region": float(region_score),
        "transient_artifact": float(generic_score),
    }
    defect_type = max(scores, key=scores.get)
    score = scores[defect_type]

    is_defect = False
    if defect_type == "flicker":
        is_defect = (
            score >= threshold_z
            and result["z_peak_diff"] >= 1.0
            and (
                result["brightness_jump"] >= 0.006
                or result["z_brightness_jump"] >= 2.5
                or result["diff_mean"] >= 0.008
            )
            and min_side_diff >= 0.003
            and result["neighbor_diff_mean"] < 0.08
        )
    elif defect_type == "noise":
        is_defect = (
            score >= threshold_z
            and result["z_peak_diff"] >= 0.5
            and (result["diff_mean"] >= 0.006 or result["diff_p99"] >= 0.03)
            and (
                result["highfreq_excess"] >= 0.006
                or result["z_highfreq_excess"] >= 2.5
            )
            and (
                result["small_component_ratio"] >= 0.0008
                or result["component_count"] >= 3
            )
        )
    elif defect_type == "bad_region":
        is_defect = (
            score >= threshold_z
            and result["z_peak_diff"] >= 0.5
            and (
                result["largest_component_ratio"] >= 0.003
                or result["z_largest_component_ratio"] >= 2.5
            )
            and result["mask_area_ratio"] >= 0.003
        )
    else:
        is_defect = score >= threshold_z and result["z_peak_diff"] >= 1.0

    return is_defect, defect_type, float(score)


def scale_bbox(
    bbox: list[int] | None, src_w: int, src_h: int, work_w: int, work_h: int
) -> list[int] | None:
    if bbox is None:
        return None
    sx = src_w / float(work_w)
    sy = src_h / float(work_h)
    x, y, w, h = bbox
    return [
        int(round(x * sx)),
        int(round(y * sy)),
        int(round(w * sx)),
        int(round(h * sy)),
    ]


def save_reports(
    json_path: Path,
    csv_path: Path,
    input_path: Path,
    fps: float,
    src_w: int,
    src_h: int,
    detections: list[dict],
) -> None:
    summary = {
        "input_video": str(input_path),
        "fps": fps,
        "width": src_w,
        "height": src_h,
        "num_detections": len(detections),
        "detections": detections,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fieldnames = [
        "frame_idx",
        "time_sec",
        "defect_type",
        "score",
        "confidence",
        "bbox",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in detections:
            writer.writerow({name: row.get(name) for name in fieldnames})


def annotate_video(
    input_path: str,
    output_path: str,
    fps: float,
    src_w: int,
    src_h: int,
    codec: str,
    detections_by_frame: dict[int, dict],
) -> None:
    cap = open_video(input_path)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps if fps > 0 else 30.0,
        (src_w, src_h),
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"Unable to open video writer for {output_path!r} with codec {codec!r}."
        )

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detection = detections_by_frame.get(frame_idx)
        if detection is not None:
            label = (
                f"{detection['defect_type']} "
                f"score={detection['score']:.2f} "
                f"conf={detection['confidence']:.2f}"
            )
            bbox = detection.get("bbox")
            if bbox is None and detection["defect_type"] in {"noise", "flicker"}:
                bbox = [0, 0, frame.shape[1] - 1, frame.shape[0] - 1]
            if bbox is not None:
                x, y, w, h = bbox
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 80, 255), 2)
            cv2.putText(
                frame,
                label,
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 80, 255),
                2,
                cv2.LINE_AA,
            )
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")

    json_path = Path(args.report_json) if args.report_json else input_path.with_name(
        f"{input_path.stem}.defect_report.json"
    )
    csv_path = Path(args.report_csv) if args.report_csv else input_path.with_name(
        f"{input_path.stem}.defect_report.csv"
    )
    annotated_path = (
        Path(args.annotated_video)
        if args.annotated_video
        else input_path.with_name(f"{input_path.stem}.annotated.mp4")
    )

    frames, fps, src_w, src_h, work_w, work_h = load_work_frames(
        str(input_path), args.work_max_side
    )
    results, global_diff_mean = extract_features(
        frames=frames,
        fps=fps,
        temporal_radius=max(1, args.temporal_radius),
    )
    add_peak_scores(results, global_diff_mean)

    detections = []
    for result in results:
        is_defect, defect_type, score = classify_frame(result, args.threshold_z)
        if not is_defect:
            continue

        bbox = scale_bbox(result["bbox"], src_w, src_h, work_w, work_h)
        confidence = float(1.0 - np.exp(-max(0.0, score) / max(1e-6, args.threshold_z)))
        detections.append(
            {
                "frame_idx": result["frame_idx"],
                "time_sec": result["time_sec"],
                "defect_type": defect_type,
                "score": round(score, 4),
                "confidence": round(confidence, 4),
                "bbox": bbox,
            }
        )

    save_reports(
        json_path=json_path,
        csv_path=csv_path,
        input_path=input_path,
        fps=fps,
        src_w=src_w,
        src_h=src_h,
        detections=detections,
    )

    detections_by_frame = {d["frame_idx"]: d for d in detections}
    annotate_video(
        input_path=str(input_path),
        output_path=str(annotated_path),
        fps=fps,
        src_w=src_w,
        src_h=src_h,
        codec=args.codec,
        detections_by_frame=detections_by_frame,
    )

    print(f"Input video: {input_path}")
    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")
    print(f"Annotated video: {annotated_path}")
    print(f"Detected defect frames: {len(detections)}")
    if detections:
        preview = ", ".join(
            f"{item['frame_idx']}:{item['defect_type']}" for item in detections[:10]
        )
        print(f"Preview: {preview}")


if __name__ == "__main__":
    main()
