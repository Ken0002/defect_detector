#!/usr/bin/env python3
"""
Detect transient video defects without a golden reference video.

This version keeps only a small temporal buffer in memory, extracts stronger
regional features for bad-region defects, and reports subtype hints such as
freeze / blank / pixelate when possible.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ANOMALY_BOX_COLOR = (0, 0, 255)
ANOMALY_TEXT_COLOR = (255, 255, 255)
ANOMALY_LABEL_BG = (18, 18, 18)


@dataclass
class VideoMeta:
    input_path: str
    fps: float
    src_w: int
    src_h: int
    work_w: int
    work_h: int
    frame_count: int


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Detect transient defects in a video without a golden reference."
    )
    ap.add_argument("--input", required=True, help="Input video path")
    ap.add_argument("--report-json", default=None, help="Output JSON report path")
    ap.add_argument("--report-csv", default=None, help="Output CSV report path")
    ap.add_argument(
        "--annotated-video",
        default=None,
        help="Output video with red anomaly boxes. Default: <input>.annotated.mp4",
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
        "--patch-size",
        type=int,
        default=32,
        help="Patch size used for local anomaly aggregation. Default: 32",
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
    ap.add_argument(
        "--no-annotated",
        action="store_true",
        help="Advanced option: skip annotated video generation.",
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


def read_video_meta(path: str, max_side: int) -> VideoMeta:
    cap = open_video(path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    work_w, work_h = fit_size(src_w, src_h, max_side)
    if src_w <= 0 or src_h <= 0 or frame_count <= 0:
        raise RuntimeError("Failed to read valid video metadata.")

    return VideoMeta(
        input_path=path,
        fps=fps,
        src_w=src_w,
        src_h=src_h,
        work_w=work_w,
        work_h=work_h,
        frame_count=frame_count,
    )


def prepare_work_gray(frame: np.ndarray, meta: VideoMeta) -> np.ndarray:
    if frame.shape[1] != meta.work_w or frame.shape[0] != meta.work_h:
        frame = cv2.resize(frame, (meta.work_w, meta.work_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def robust_zscores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    scale = 1.4826 * mad
    if scale < 1e-6:
        return np.zeros_like(values)
    return np.clip((values - median) / scale, -12.0, 12.0)


def box_mean(x: np.ndarray, patch_size: int) -> np.ndarray:
    return cv2.boxFilter(
        x,
        ddepth=-1,
        ksize=(patch_size, patch_size),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def compute_blockiness(gray_u8: np.ndarray) -> float:
    gray = gray_u8.astype(np.float32) / 255.0
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0.0

    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    base_x = float(gx.mean()) if gx.size else 0.0
    base_y = float(gy.mean()) if gy.size else 0.0
    score = 0.0

    for step in (8, 12, 16):
        if gx.shape[1] >= step:
            boundary_x = gx[:, step - 1 :: step]
            if boundary_x.size:
                score = max(score, float(boundary_x.mean()) - base_x)
        if gy.shape[0] >= step:
            boundary_y = gy[step - 1 :: step, :]
            if boundary_y.size:
                score = max(score, float(boundary_y.mean()) - base_y)

    return max(0.0, score)


def clamp_bbox(x: int, y: int, w: int, h: int, width: int, height: int) -> list[int]:
    x = int(np.clip(x, 0, max(0, width - 1)))
    y = int(np.clip(y, 0, max(0, height - 1)))
    w = int(np.clip(w, 1, width - x))
    h = int(np.clip(h, 1, height - y))
    return [x, y, w, h]


def fallback_bbox_from_peak(combined_map: np.ndarray, patch_size: int) -> list[int]:
    _, _, _, max_loc = cv2.minMaxLoc(combined_map)
    peak_x, peak_y = max_loc
    half = max(8, patch_size // 2)
    return clamp_bbox(
        peak_x - half,
        peak_y - half,
        patch_size,
        patch_size,
        combined_map.shape[1],
        combined_map.shape[0],
    )


def component_summary(mask: np.ndarray) -> tuple[float, float, float, int, list[int] | None]:
    if not np.any(mask):
        return 0.0, 0.0, 0.0, 0, None

    area = float(mask.shape[0] * mask.shape[1])
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest_ratio = 0.0
    small_ratio = 0.0
    component_count = max(0, num_labels - 1)
    largest_bbox: list[int] | None = None
    small_area_limit = max(6, int(area * 0.0005))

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


def compute_region_stats(
    bbox: list[int] | None,
    gray: np.ndarray,
    ref_gray: np.ndarray,
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    diff_map: np.ndarray,
    prev_curr_map: np.ndarray,
    curr_next_map: np.ndarray,
    prev_next_map: np.ndarray,
) -> dict:
    default = {
        "bbox": bbox,
        "region_diff_mean": 0.0,
        "region_prev_curr_mean": 0.0,
        "region_curr_next_mean": 0.0,
        "region_prev_next_mean": 0.0,
        "region_temporal_gap": 0.0,
        "region_curr_std": 0.0,
        "region_ref_std": 0.0,
        "region_flatness_gain": 0.0,
        "region_blockiness": 0.0,
        "region_ref_blockiness": 0.0,
        "region_blockiness_excess": 0.0,
    }
    if bbox is None:
        return default

    x, y, w, h = bbox
    gray_roi = gray[y : y + h, x : x + w]
    ref_roi = ref_gray[y : y + h, x : x + w]
    prev_roi = prev_gray[y : y + h, x : x + w]
    next_roi = next_gray[y : y + h, x : x + w]

    if gray_roi.size == 0 or ref_roi.size == 0:
        return default

    region_prev_curr_mean = float(np.mean(prev_curr_map[y : y + h, x : x + w]))
    region_curr_next_mean = float(np.mean(curr_next_map[y : y + h, x : x + w]))
    region_prev_next_mean = float(np.mean(prev_next_map[y : y + h, x : x + w]))
    region_curr_std = float(np.std(gray_roi.astype(np.float32) / 255.0))
    region_ref_std = float(np.std(ref_roi.astype(np.float32) / 255.0))
    region_blockiness = compute_blockiness(gray_roi)
    region_ref_blockiness = compute_blockiness(ref_roi)

    return {
        "bbox": bbox,
        "region_diff_mean": float(np.mean(diff_map[y : y + h, x : x + w])),
        "region_prev_curr_mean": region_prev_curr_mean,
        "region_curr_next_mean": region_curr_next_mean,
        "region_prev_next_mean": region_prev_next_mean,
        "region_temporal_gap": max(
            0.0, region_prev_next_mean - min(region_prev_curr_mean, region_curr_next_mean)
        ),
        "region_curr_std": region_curr_std,
        "region_ref_std": region_ref_std,
        "region_flatness_gain": max(0.0, region_ref_std - region_curr_std),
        "region_blockiness": region_blockiness,
        "region_ref_blockiness": region_ref_blockiness,
        "region_blockiness_excess": max(0.0, region_blockiness - region_ref_blockiness),
    }


def compute_frame_features(
    frame_idx: int,
    gray: np.ndarray,
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    temporal_ref: np.ndarray,
    fps: float,
    patch_size: int,
) -> dict:
    gray_f = gray.astype(np.float32) / 255.0
    prev_f = prev_gray.astype(np.float32) / 255.0
    next_f = next_gray.astype(np.float32) / 255.0
    ref_f = temporal_ref.astype(np.float32) / 255.0

    diff_map = np.abs(gray_f - ref_f)
    prev_curr_map = np.abs(gray_f - prev_f)
    curr_next_map = np.abs(gray_f - next_f)
    prev_next_map = np.abs(prev_f - next_f)

    lap_curr = np.abs(cv2.Laplacian(gray, cv2.CV_32F)) / 255.0
    lap_ref = np.abs(cv2.Laplacian(temporal_ref, cv2.CV_32F)) / 255.0
    highfreq_map = np.clip(lap_curr - lap_ref, 0.0, None)
    asym_map = np.abs(prev_curr_map - curr_next_map)
    freeze_support_map = np.clip(
        prev_next_map - np.minimum(prev_curr_map, curr_next_map),
        0.0,
        None,
    )

    patch_diff_map = box_mean(diff_map, patch_size)
    patch_freeze_map = box_mean(freeze_support_map, patch_size)
    patch_asym_map = box_mean(asym_map, patch_size)
    patch_highfreq_map = box_mean(highfreq_map, patch_size)
    combined_map = (
        patch_diff_map
        + 0.85 * patch_freeze_map
        + 0.55 * patch_asym_map
        + 0.45 * patch_highfreq_map
    )
    combined_map = cv2.GaussianBlur(combined_map, (0, 0), 1.0)

    combined_hi = float(np.percentile(combined_map, 99.5))
    diff_hi = float(np.percentile(diff_map, 99.5))
    freeze_hi = float(np.percentile(patch_freeze_map, 99.5))
    combined_th = max(0.02, combined_hi * 0.58, 0.012 + 0.30 * freeze_hi)
    diff_th = max(0.012, diff_hi * 0.40)
    freeze_gate = max(0.010, freeze_hi * 0.60)

    mask = (
        (combined_map >= combined_th)
        & ((diff_map >= diff_th) | (patch_freeze_map >= freeze_gate))
    ).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    mask_area_ratio, largest_ratio, small_ratio, component_count, bbox = component_summary(mask)
    patch_score_max = float(np.max(combined_map))
    if bbox is None and patch_score_max >= 0.025:
        bbox = fallback_bbox_from_peak(combined_map, patch_size)
    elif bbox is not None and largest_ratio < 0.0015 and patch_score_max >= 0.03:
        bbox = fallback_bbox_from_peak(combined_map, patch_size)

    region_stats = compute_region_stats(
        bbox=bbox,
        gray=gray,
        ref_gray=temporal_ref,
        prev_gray=prev_gray,
        next_gray=next_gray,
        diff_map=diff_map,
        prev_curr_map=prev_curr_map,
        curr_next_map=curr_next_map,
        prev_next_map=prev_next_map,
    )

    return {
        "frame_idx": frame_idx,
        "time_sec": round(frame_idx / fps, 4) if fps > 0 else None,
        "diff_mean": float(np.mean(diff_map)),
        "diff_p99": float(np.percentile(diff_map, 99.0)),
        "brightness_jump": abs(float(np.mean(gray_f) - np.mean(ref_f))),
        "highfreq_excess": float(np.mean(highfreq_map)),
        "neighbor_diff_mean": float(np.mean(prev_next_map)),
        "prev_curr_mean": float(np.mean(prev_curr_map)),
        "curr_next_mean": float(np.mean(curr_next_map)),
        "mask_area_ratio": mask_area_ratio,
        "largest_component_ratio": largest_ratio,
        "small_component_ratio": small_ratio,
        "component_count": component_count,
        "patch_score_max": patch_score_max,
        "patch_score_p99": float(np.percentile(combined_map, 99.5)),
        "freeze_score_max": float(np.max(patch_freeze_map)),
        "freeze_score_p99": float(np.percentile(patch_freeze_map, 99.5)),
        "highfreq_patch_max": float(np.max(patch_highfreq_map)),
        **region_stats,
    }


def temporal_reference_from_buffer(gray_buffer: deque[np.ndarray], radius: int) -> np.ndarray:
    neighbors = [gray_buffer[idx] for idx in range(len(gray_buffer)) if idx != radius]
    if not neighbors:
        return gray_buffer[radius]
    stack = np.stack(neighbors, axis=0).astype(np.float32)
    return np.median(stack, axis=0).astype(np.uint8)


def extract_stream_features(
    path: str,
    max_side: int,
    temporal_radius: int,
    patch_size: int,
) -> tuple[VideoMeta, list[dict]]:
    meta = read_video_meta(path, max_side)
    cap = open_video(path)

    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("The input video contains no frames.")

    first_gray = prepare_work_gray(frame, meta)
    last_gray = first_gray.copy()
    gray_buffer: deque[np.ndarray] = deque([first_gray.copy() for _ in range(temporal_radius + 1)])

    while len(gray_buffer) < (2 * temporal_radius + 1):
        ok, frame = cap.read()
        if not ok:
            gray_buffer.append(last_gray.copy())
            continue
        prepared = prepare_work_gray(frame, meta)
        gray_buffer.append(prepared)
        last_gray = prepared

    results: list[dict] = []
    for frame_idx in range(meta.frame_count):
        gray = gray_buffer[temporal_radius]
        prev_gray = gray_buffer[max(0, temporal_radius - 1)]
        next_gray = gray_buffer[min(len(gray_buffer) - 1, temporal_radius + 1)]
        temporal_ref = temporal_reference_from_buffer(gray_buffer, temporal_radius)
        results.append(
            compute_frame_features(
                frame_idx=frame_idx,
                gray=gray,
                prev_gray=prev_gray,
                next_gray=next_gray,
                temporal_ref=temporal_ref,
                fps=meta.fps,
                patch_size=patch_size,
            )
        )

        gray_buffer.popleft()
        ok, frame = cap.read()
        if not ok:
            gray_buffer.append(last_gray.copy())
        else:
            prepared = prepare_work_gray(frame, meta)
            gray_buffer.append(prepared)
            last_gray = prepared

    cap.release()
    return meta, results


def add_robust_scores(results: list[dict]) -> None:
    feature_keys = [
        "diff_mean",
        "diff_p99",
        "brightness_jump",
        "highfreq_excess",
        "neighbor_diff_mean",
        "mask_area_ratio",
        "largest_component_ratio",
        "small_component_ratio",
        "component_count",
        "patch_score_max",
        "patch_score_p99",
        "freeze_score_max",
        "freeze_score_p99",
        "highfreq_patch_max",
        "region_diff_mean",
        "region_prev_next_mean",
        "region_temporal_gap",
        "region_flatness_gain",
        "region_blockiness_excess",
    ]

    for key in feature_keys:
        z = robust_zscores(np.asarray([item[key] for item in results], dtype=np.float32))
        for idx, item in enumerate(results):
            item[f"z_{key}"] = float(z[idx])

    peak_values = []
    for idx, value in enumerate([item["diff_mean"] for item in results]):
        prev_value = results[idx - 1]["diff_mean"] if idx > 0 else value
        next_value = results[idx + 1]["diff_mean"] if idx + 1 < len(results) else value
        peak = float(value - 0.5 * (prev_value + next_value))
        results[idx]["peak_diff"] = peak
        peak_values.append(peak)

    peak_patch_values = []
    for idx, value in enumerate([item["patch_score_max"] for item in results]):
        prev_value = results[idx - 1]["patch_score_max"] if idx > 0 else value
        next_value = results[idx + 1]["patch_score_max"] if idx + 1 < len(results) else value
        peak = float(value - 0.5 * (prev_value + next_value))
        results[idx]["peak_patch"] = peak
        peak_patch_values.append(peak)

    peak_z = robust_zscores(np.asarray(peak_values, dtype=np.float32))
    peak_patch_z = robust_zscores(np.asarray(peak_patch_values, dtype=np.float32))
    for idx, item in enumerate(results):
        item["z_peak_diff"] = float(peak_z[idx])
        item["z_peak_patch"] = float(peak_patch_z[idx])


def classify_bad_region_subtype(result: dict) -> str | None:
    if result["region_prev_next_mean"] >= 0.015 and (
        min(result["region_prev_curr_mean"], result["region_curr_next_mean"])
        <= 0.45 * max(1e-6, result["region_prev_next_mean"])
    ):
        return "freeze"

    if (
        result["region_flatness_gain"] >= 0.035
        and result["region_curr_std"] <= 0.055
        and result["region_diff_mean"] >= 0.025
    ):
        return "blank"

    if (
        result["region_blockiness_excess"] >= 0.006
        and result["region_diff_mean"] >= 0.020
        and result["region_curr_std"] <= 0.9 * max(1e-6, result["region_ref_std"])
    ):
        return "pixelate"

    return None


def classify_frame(result: dict, threshold_z: float) -> tuple[bool, str | None, str | None, float]:
    scene_change_like = (
        result["neighbor_diff_mean"] >= 0.10
        and result["brightness_jump"] >= 0.04
        and result["mask_area_ratio"] >= 0.20
    )
    if scene_change_like:
        return False, None, None, 0.0

    flicker_score = max(
        result["z_brightness_jump"] + 0.75 * result["z_diff_mean"] + 0.35 * result["z_patch_score_max"],
        result["z_diff_mean"] + 0.45 * result["z_peak_diff"] + 0.25 * result["z_peak_patch"],
    )
    noise_score = (
        result["z_highfreq_excess"]
        + 0.60 * result["z_highfreq_patch_max"]
        + 0.35 * result["z_small_component_ratio"]
        + 0.20 * result["z_component_count"]
        + 0.20 * result["z_peak_patch"]
    )
    region_score = (
        result["z_patch_score_max"]
        + 0.65 * result["z_largest_component_ratio"]
        + 0.45 * result["z_region_diff_mean"]
        + 0.35 * result["z_peak_patch"]
    )
    freeze_region_score = (
        result["z_freeze_score_max"]
        + 0.55 * result["z_region_temporal_gap"]
        + 0.45 * result["z_patch_score_max"]
    )
    generic_score = max(
        result["z_patch_score_max"] + 0.30 * result["z_peak_patch"],
        result["z_diff_p99"] + 0.30 * result["z_peak_diff"],
    )

    valid_scores: dict[str, float] = {}
    blank_like = (
        result["region_flatness_gain"] >= 0.035
        and result["region_curr_std"] <= 0.055
        and result["region_diff_mean"] >= 0.025
    )
    pixelate_like = (
        result["region_blockiness_excess"] >= 0.006
        and result["region_diff_mean"] >= 0.020
        and result["region_curr_std"] <= 0.9 * max(1e-6, result["region_ref_std"])
    )
    generic_region_like = (
        result["largest_component_ratio"] >= 0.020
        and result["region_diff_mean"] >= 0.040
        and result["patch_score_max"] >= 0.030
    )

    if (
        flicker_score >= threshold_z
        and result["patch_score_max"] >= 0.020
        and (result["brightness_jump"] >= 0.004 or result["diff_mean"] >= 0.008)
        and result["neighbor_diff_mean"] < 0.12
        and min(result["prev_curr_mean"], result["curr_next_mean"]) >= 0.002
    ):
        valid_scores["flicker"] = float(flicker_score)

    if (
        noise_score >= threshold_z
        and result["patch_score_max"] >= 0.018
        and (result["diff_mean"] >= 0.006 or result["diff_p99"] >= 0.030)
        and result["highfreq_excess"] >= 0.004
        and (result["small_component_ratio"] >= 0.0005 or result["component_count"] >= 2)
        and result["brightness_jump"] <= 0.030
    ):
        valid_scores["noise"] = float(noise_score)

    if (
        max(region_score, freeze_region_score) >= threshold_z
        and (blank_like or pixelate_like or generic_region_like)
    ):
        valid_scores["bad_region"] = float(max(region_score, freeze_region_score))

    if (
        not valid_scores
        and generic_score >= threshold_z
        and result["patch_score_max"] >= 0.020
        and result["diff_p99"] >= 0.050
    ):
        valid_scores["transient_artifact"] = float(generic_score)

    if not valid_scores:
        return False, None, None, 0.0

    defect_type = max(valid_scores, key=valid_scores.get)
    if "bad_region" not in valid_scores:
        if "noise" in valid_scores and (
            result["highfreq_excess"] >= 0.012
            and result["highfreq_excess"] >= 0.75 * max(1e-6, result["brightness_jump"])
        ):
            defect_type = "noise"
        elif "flicker" in valid_scores and (
            result["brightness_jump"] >= 0.006
            and result["brightness_jump"] >= 0.75 * result["highfreq_excess"]
        ):
            defect_type = "flicker"
    subtype = None
    if defect_type == "bad_region":
        subtype = classify_bad_region_subtype(result)
    return True, defect_type, subtype, float(valid_scores[defect_type])


def scale_bbox(
    bbox: list[int] | None,
    src_w: int,
    src_h: int,
    work_w: int,
    work_h: int,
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
    meta: VideoMeta,
    threshold_z: float,
    temporal_radius: int,
    patch_size: int,
    detections: list[dict],
) -> None:
    summary = {
        "input_video": meta.input_path,
        "fps": meta.fps,
        "width": meta.src_w,
        "height": meta.src_h,
        "num_detections": len(detections),
        "settings": {
            "temporal_radius": temporal_radius,
            "patch_size": patch_size,
            "threshold_z": threshold_z,
            "streaming_buffer_size": 2 * temporal_radius + 1,
        },
        "detections": detections,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fieldnames = [
        "frame_idx",
        "time_sec",
        "defect_type",
        "defect_subtype",
        "score",
        "confidence",
        "bbox",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in detections:
            writer.writerow({name: row.get(name) for name in fieldnames})


def build_overlay_label(detection: dict) -> str:
    label = "ANOMALY"
    hint = detection["defect_type"]
    subtype = detection.get("defect_subtype")
    if subtype:
        hint = f"{hint}/{subtype}"
    if hint:
        label += f" | {hint}"
    return label


def draw_overlay_label(
    frame: np.ndarray,
    label: str,
    origin: tuple[int, int],
    box_color: tuple[int, int, int] = ANOMALY_BOX_COLOR,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.58
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    x = int(np.clip(origin[0], 8, max(8, frame.shape[1] - text_w - 14)))
    y = int(np.clip(origin[1], text_h + 10, max(text_h + 10, frame.shape[0] - baseline - 8)))

    top_left = (x - 6, y - text_h - 6)
    bottom_right = (x + text_w + 6, y + baseline + 4)
    cv2.rectangle(frame, top_left, bottom_right, ANOMALY_LABEL_BG, thickness=-1)
    cv2.rectangle(frame, top_left, bottom_right, box_color, thickness=1)
    cv2.putText(
        frame,
        label,
        (x, y),
        font,
        font_scale,
        ANOMALY_TEXT_COLOR,
        thickness,
        cv2.LINE_AA,
    )


def annotate_video(
    meta: VideoMeta,
    output_path: str,
    codec: str,
    detections_by_frame: dict[int, dict],
) -> None:
    cap = open_video(meta.input_path)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        meta.fps if meta.fps > 0 else 30.0,
        (meta.src_w, meta.src_h),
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
            label = build_overlay_label(detection)

            bbox = detection.get("bbox")
            if bbox is None and detection["defect_type"] in {"noise", "flicker"}:
                bbox = [0, 0, frame.shape[1] - 1, frame.shape[0] - 1]
            if bbox is not None:
                x, y, w, h = bbox
                cv2.rectangle(frame, (x, y), (x + w, y + h), ANOMALY_BOX_COLOR, 2)
                label_origin = (x + 4, y - 10 if y >= 28 else y + h + 24)
            else:
                label_origin = (16, 28)
            draw_overlay_label(frame, label, label_origin)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def detect_video(
    input_path: str,
    report_json_path: str | None = None,
    report_csv_path: str | None = None,
    annotated_video_path: str | None = None,
    work_max_side: int = 480,
    temporal_radius: int = 2,
    patch_size: int = 32,
    threshold_z: float = 5.0,
    codec: str = "mp4v",
) -> dict:
    input_video = Path(input_path)
    if not input_video.exists():
        raise FileNotFoundError(f"Input video does not exist: {input_video}")

    meta, results = extract_stream_features(
        path=str(input_video),
        max_side=work_max_side,
        temporal_radius=max(1, temporal_radius),
        patch_size=max(8, patch_size),
    )
    add_robust_scores(results)

    json_path = Path(report_json_path) if report_json_path else input_video.with_name(
        f"{input_video.stem}.defect_report.json"
    )
    csv_path = Path(report_csv_path) if report_csv_path else input_video.with_name(
        f"{input_video.stem}.defect_report.csv"
    )

    detections = []
    for result in results:
        is_defect, defect_type, defect_subtype, score = classify_frame(result, threshold_z)
        if not is_defect or defect_type is None:
            continue

        bbox = scale_bbox(result["bbox"], meta.src_w, meta.src_h, meta.work_w, meta.work_h)
        confidence = float(1.0 - np.exp(-max(0.0, score) / max(1e-6, threshold_z)))
        detections.append(
            {
                "frame_idx": result["frame_idx"],
                "time_sec": result["time_sec"],
                "defect_type": defect_type,
                "defect_subtype": defect_subtype,
                "score": round(score, 4),
                "confidence": round(confidence, 4),
                "bbox": bbox,
            }
        )

    save_reports(
        json_path=json_path,
        csv_path=csv_path,
        meta=meta,
        threshold_z=threshold_z,
        temporal_radius=temporal_radius,
        patch_size=patch_size,
        detections=detections,
    )

    if annotated_video_path is not None:
        annotate_video(
            meta=meta,
            output_path=str(annotated_video_path),
            codec=codec,
            detections_by_frame={d["frame_idx"]: d for d in detections},
        )

    return {
        "input_video": str(input_video),
        "json_report": str(json_path),
        "csv_report": str(csv_path),
        "annotated_video": str(annotated_video_path) if annotated_video_path else None,
        "num_detections": len(detections),
        "detections": detections,
    }


def main() -> None:
    args = parse_args()
    input_video = Path(args.input)
    annotated_path = None
    if not args.no_annotated:
        annotated_path = Path(args.annotated_video) if args.annotated_video else input_video.with_name(
            f"{input_video.stem}.annotated.mp4"
        )

    summary = detect_video(
        input_path=args.input,
        report_json_path=args.report_json,
        report_csv_path=args.report_csv,
        annotated_video_path=str(annotated_path) if annotated_path else None,
        work_max_side=args.work_max_side,
        temporal_radius=args.temporal_radius,
        patch_size=args.patch_size,
        threshold_z=args.threshold_z,
        codec=args.codec,
    )

    print(f"Input video: {summary['input_video']}")
    print(f"JSON report: {summary['json_report']}")
    print(f"CSV report: {summary['csv_report']}")
    print(f"Annotated video: {summary['annotated_video']}")
    print(f"Detected defect frames: {summary['num_detections']}")
    if summary["detections"]:
        preview = ", ".join(
            f"{item['frame_idx']}:{item['defect_type']}"
            + (f":{item['defect_subtype']}" if item["defect_subtype"] else "")
            for item in summary["detections"][:10]
        )
        print(f"Preview: {preview}")


if __name__ == "__main__":
    main()
