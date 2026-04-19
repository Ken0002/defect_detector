#!/usr/bin/env python3
"""
Inject sparse TV-like transient defects into a video.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


MAX_DEFECT_RATIO = 0.10


@dataclass
class DefectEvent:
    event_id: int
    start_frame: int
    length: int
    defect_type: str
    params: dict

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.length - 1


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Inject mild transient defects into a video."
    )
    ap.add_argument("--input", required=True, help="Input video path")
    ap.add_argument("--output", default=None, help="Output video path")
    ap.add_argument(
        "--manifest",
        default=None,
        help="Optional JSON manifest describing injected defects",
    )
    ap.add_argument(
        "--defect-ratio",
        type=float,
        default=0.01,
        help="Target ratio of affected frames. Default: 0.01",
    )
    ap.add_argument(
        "--max-defect-ratio",
        type=float,
        default=MAX_DEFECT_RATIO,
        help="Safety cap for affected-frame ratio. Default: 0.10",
    )
    ap.add_argument(
        "--max-span",
        type=int,
        default=2,
        help="Maximum consecutive frames per defect event. Default: 2",
    )
    ap.add_argument(
        "--min-gap",
        type=int,
        default=6,
        help="Minimum clean-frame gap between defect events. Default: 6",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for repeatable injection. Default: 7",
    )
    ap.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec used by OpenCV VideoWriter. Default: mp4v",
    )
    ap.add_argument(
        "--freeze-lookback",
        type=int,
        default=3,
        help="How many clean frames back a freeze block should reuse. Default: 3",
    )
    return ap.parse_args()


def get_video_info(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")

    info = VideoInfo(
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
    )
    cap.release()

    if info.width <= 0 or info.height <= 0:
        raise RuntimeError("Failed to read video dimensions.")
    if info.frame_count <= 0:
        raise RuntimeError(
            "Failed to read frame count. Please re-encode the input video first."
        )

    return info


def choose_events(
    frame_count: int,
    target_ratio: float,
    max_ratio: float,
    max_span: int,
    min_gap: int,
    rng: np.random.Generator,
    frame_activity_scores: np.ndarray | None = None,
) -> list[DefectEvent]:
    max_ratio = float(np.clip(max_ratio, 0.0, MAX_DEFECT_RATIO))
    safe_ratio = float(np.clip(target_ratio, 0.0, max_ratio))
    target_frames = int(round(frame_count * min(safe_ratio, max_ratio)))
    if safe_ratio > 0 and target_frames == 0:
        target_frames = 1
    if target_frames <= 0:
        return []

    occupied = np.zeros(frame_count, dtype=bool)
    events: list[DefectEvent] = []
    affected = 0
    event_id = 1
    attempts = 0
    max_attempts = max(200, frame_count * 40)

    defect_types = np.array(["noise", "flicker", "bad_region"])
    defect_probs = np.array([0.45, 0.25, 0.30], dtype=np.float64)

    while affected < target_frames and attempts < max_attempts:
        attempts += 1
        remaining = target_frames - affected
        defect_type = str(rng.choice(defect_types, p=defect_probs))
        params = build_event_params(defect_type, rng)
        span = int(rng.integers(1, max(2, max_span + 1)))
        if defect_type == "bad_region" and str(params.get("mode")) == "freeze":
            span = max(span, 2)
        span = min(span, remaining)
        if span <= 0 or span > frame_count:
            continue

        start = sample_start_index(
            frame_count=frame_count,
            span=span,
            occupied=occupied,
            min_gap=min_gap,
            rng=rng,
            defect_type=defect_type,
            params=params,
            frame_activity_scores=frame_activity_scores,
        )
        if start is None:
            continue

        events.append(
            DefectEvent(
                event_id=event_id,
                start_frame=start,
                length=span,
                defect_type=defect_type,
                params=params,
            )
        )
        occupied[start : start + span] = True
        affected += span
        event_id += 1

    if not events and frame_count > 0:
        defect_type = str(rng.choice(defect_types, p=defect_probs))
        events.append(
            DefectEvent(
                event_id=1,
                start_frame=min(frame_count - 1, max(0, frame_count // 2)),
                length=1,
                defect_type=defect_type,
                params=build_event_params(defect_type, rng),
            )
        )

    return sorted(events, key=lambda e: e.start_frame)


def sample_start_index(
    frame_count: int,
    span: int,
    occupied: np.ndarray,
    min_gap: int,
    rng: np.random.Generator,
    defect_type: str,
    params: dict,
    frame_activity_scores: np.ndarray | None,
) -> int | None:
    valid_starts = []
    weights = []

    for start in range(0, frame_count - span + 1):
        lo = max(0, start - min_gap)
        hi = min(frame_count, start + span + min_gap)
        if occupied[lo:hi].any():
            continue

        weight = 1.0
        if frame_activity_scores is not None:
            local_activity = float(np.mean(frame_activity_scores[start : start + span]))
            if defect_type == "bad_region":
                mode = str(params.get("mode"))
                if mode == "freeze":
                    weight = 0.10 + (4.0 * local_activity)
                elif mode == "pixelate":
                    weight = 0.20 + (2.5 * local_activity)
                else:
                    weight = 0.25 + (2.0 * local_activity)
            elif defect_type == "flicker":
                weight = 0.35 + (1.4 * local_activity)
            else:
                weight = 0.60 + (0.8 * local_activity)

        valid_starts.append(start)
        weights.append(max(weight, 1e-6))

    if not valid_starts:
        return None

    weights_arr = np.asarray(weights, dtype=np.float64)
    weights_arr /= weights_arr.sum()
    return int(rng.choice(valid_starts, p=weights_arr))


def estimate_frame_activity_scores(path: str, max_side: int = 320) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")

    scores = []
    prev_gray = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max(frame.shape[:2]) > max_side:
            scale = max_side / float(max(frame.shape[:2]))
            size = (int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        texture = float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F)))) / 255.0
        if prev_gray is None:
            motion = 0.0
        else:
            motion = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0
        scores.append(motion + 0.35 * texture)
        prev_gray = gray

    cap.release()
    if not scores:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(scores, dtype=np.float32)


def build_event_params(defect_type: str, rng: np.random.Generator) -> dict:
    if defect_type == "noise":
        return {
            "sigma": round(float(rng.uniform(8.0, 18.0)), 3),
            "speckle_prob": round(float(rng.uniform(0.0002, 0.0015)), 6),
        }

    if defect_type == "flicker":
        return {
            "gain": round(float(rng.uniform(0.88, 1.14)), 4),
            "bias": round(float(rng.uniform(-10.0, 10.0)), 3),
            "channel_jitter": [
                round(float(x), 4)
                for x in rng.uniform(0.97, 1.03, size=3).tolist()
            ],
        }

    if defect_type == "bad_region":
        return {
            "x_frac": round(float(rng.uniform(0.08, 0.72)), 4),
            "y_frac": round(float(rng.uniform(0.08, 0.72)), 4),
            "w_frac": round(float(rng.uniform(0.10, 0.24)), 4),
            "h_frac": round(float(rng.uniform(0.10, 0.26)), 4),
            "mode": str(rng.choice(np.array(["freeze", "pixelate", "blank"]))),
        }

    raise ValueError(f"Unsupported defect type: {defect_type}")


def apply_noise(
    frame: np.ndarray, params: dict, rng: np.random.Generator
) -> np.ndarray:
    out = frame.astype(np.float32)
    out += rng.normal(0.0, float(params["sigma"]), size=frame.shape).astype(np.float32)

    speckle_prob = float(params["speckle_prob"])
    speckle_mask = rng.random(frame.shape[:2]) < speckle_prob
    if np.any(speckle_mask):
        random_pixels = rng.integers(0, 256, size=(int(speckle_mask.sum()), 3))
        out[speckle_mask] = 0.65 * out[speckle_mask] + 0.35 * random_pixels

    return np.clip(out, 0, 255).astype(np.uint8)


def apply_flicker(frame: np.ndarray, params: dict) -> np.ndarray:
    out = frame.astype(np.float32)
    out *= np.asarray(params["channel_jitter"], dtype=np.float32).reshape(1, 1, 3)
    out = out * float(params["gain"]) + float(params["bias"])
    return np.clip(out, 0, 255).astype(np.uint8)


def region_from_params(params: dict, width: int, height: int) -> tuple[int, int, int, int]:
    x = int(float(params["x_frac"]) * width)
    y = int(float(params["y_frac"]) * height)
    bw = max(16, int(float(params["w_frac"]) * width))
    bh = max(16, int(float(params["h_frac"]) * height))
    x = int(np.clip(x, 0, max(0, width - bw)))
    y = int(np.clip(y, 0, max(0, height - bh)))
    return x, y, bw, bh


def clamp_region(x: int, y: int, bw: int, bh: int, width: int, height: int) -> list[int]:
    x = int(np.clip(x, 0, max(0, width - bw)))
    y = int(np.clip(y, 0, max(0, height - bh)))
    return [x, y, int(bw), int(bh)]


def select_activity_aware_region(
    frame: np.ndarray,
    reference_frame: np.ndarray | None,
    params: dict,
    rng: np.random.Generator,
) -> tuple[list[int], str]:
    default_region = list(region_from_params(params, frame.shape[1], frame.shape[0]))
    if reference_frame is None:
        return default_region, "param_fallback"

    _, _, bw, bh = default_region
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ref_gray = cv2.cvtColor(reference_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    motion = np.abs(gray - ref_gray)
    texture = np.abs(cv2.Laplacian((gray * 255.0).astype(np.uint8), cv2.CV_32F)) / 255.0

    mode = str(params["mode"])
    if mode == "freeze":
        score = 1.45 * motion + 0.55 * texture
    elif mode == "pixelate":
        score = 0.95 * motion + 0.85 * texture
    else:
        score = 0.85 * motion + 1.00 * texture

    score = cv2.boxFilter(
        score,
        ddepth=-1,
        ksize=(bw, bh),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    margin_x = max(1, bw // 2)
    margin_y = max(1, bh // 2)
    valid = score[margin_y : score.shape[0] - margin_y, margin_x : score.shape[1] - margin_x]
    if valid.size == 0 or float(valid.max()) < 0.0025:
        return default_region, "param_fallback"

    flat = valid.reshape(-1)
    top_k = min(24, flat.size)
    candidate_indices = np.argpartition(flat, -top_k)[-top_k:]
    weights = np.maximum(flat[candidate_indices].astype(np.float64), 1e-9)
    weights /= weights.sum()
    choice = int(rng.choice(candidate_indices, p=weights))
    cy, cx = np.unravel_index(choice, valid.shape)
    cx += margin_x
    cy += margin_y
    region = clamp_region(cx - bw // 2, cy - bh // 2, bw, bh, frame.shape[1], frame.shape[0])
    return region, "activity_aware"


def apply_bad_region(
    frame: np.ndarray,
    params: dict,
    reference_frame: np.ndarray | None,
    rng: np.random.Generator,
    region: list[int] | None = None,
) -> tuple[np.ndarray, list[int]]:
    if region is None:
        x, y, bw, bh = region_from_params(params, frame.shape[1], frame.shape[0])
    else:
        x, y, bw, bh = region
    out = frame.copy()
    roi = out[y : y + bh, x : x + bw]
    mode = str(params["mode"])

    if mode == "freeze" and reference_frame is not None:
        out[y : y + bh, x : x + bw] = reference_frame[y : y + bh, x : x + bw]
    elif mode == "pixelate":
        shrink_w = max(2, bw // 12)
        shrink_h = max(2, bh // 12)
        small = cv2.resize(roi, (shrink_w, shrink_h), interpolation=cv2.INTER_AREA)
        out[y : y + bh, x : x + bw] = cv2.resize(
            small, (bw, bh), interpolation=cv2.INTER_NEAREST
        )
    else:
        fill_color = np.mean(roi, axis=(0, 1), keepdims=True)
        fill = np.repeat(np.repeat(fill_color, bh, axis=0), bw, axis=1)
        fill += rng.normal(0.0, 3.0, size=fill.shape)
        out[y : y + bh, x : x + bw] = np.clip(fill, 0, 255).astype(np.uint8)

    return out, [int(x), int(y), int(bw), int(bh)]


def apply_defect_to_frame(
    frame: np.ndarray,
    event: DefectEvent,
    rng: np.random.Generator,
    reference_frame: np.ndarray | None = None,
    region: list[int] | None = None,
) -> tuple[np.ndarray, list[int] | None]:
    if event.defect_type == "noise":
        return apply_noise(frame, event.params, rng), None
    if event.defect_type == "flicker":
        return apply_flicker(frame, event.params), None
    if event.defect_type == "bad_region":
        out, region = apply_bad_region(
            frame,
            event.params,
            reference_frame,
            rng,
            region=region,
        )
        return out, region
    raise ValueError(f"Unsupported defect type: {event.defect_type}")


def ensure_writer(
    output_path: str, codec: str, fps: float, width: int, height: int
) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps if fps > 0 else 30.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(
            f"Unable to open video writer for {output_path!r} with codec {codec!r}."
        )
    return writer


def inject_video(
    input_path: str,
    output_path: str | None = None,
    manifest_path: str | None = None,
    defect_ratio: float = 0.01,
    max_defect_ratio: float = MAX_DEFECT_RATIO,
    max_span: int = 2,
    min_gap: int = 6,
    seed: int = 7,
    codec: str = "mp4v",
    freeze_lookback: int = 3,
) -> dict:
    src_path = Path(input_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {src_path}")

    output = Path(output_path) if output_path else src_path.with_name(
        f"{src_path.stem}.defected.mp4"
    )
    manifest = Path(manifest_path) if manifest_path else output.with_suffix(".manifest.json")

    info = get_video_info(str(src_path))
    rng = np.random.default_rng(seed)
    frame_activity_scores = estimate_frame_activity_scores(str(src_path))
    events = choose_events(
        frame_count=info.frame_count,
        target_ratio=defect_ratio,
        max_ratio=max_defect_ratio,
        max_span=max(1, max_span),
        min_gap=max(0, min_gap),
        rng=rng,
        frame_activity_scores=frame_activity_scores,
    )
    frame_to_event: dict[int, DefectEvent] = {}
    for event in events:
        for frame_idx in range(event.start_frame, event.start_frame + event.length):
            frame_to_event[frame_idx] = event

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {src_path}")
    writer = ensure_writer(str(output), codec, info.fps, info.width, info.height)

    frame_idx = 0
    affected_frames = 0
    last_clean_frame: np.ndarray | None = None
    clean_history: deque[np.ndarray] = deque(maxlen=max(1, freeze_lookback))
    manifest_events = []
    resolved_regions: dict[int, list[int]] = {}
    region_selection: dict[int, str] = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        output_frame = frame
        event = frame_to_event.get(frame_idx)
        region = None
        if event is not None:
            affected_frames += 1
            reference_frame = last_clean_frame
            if event.defect_type == "bad_region" and str(event.params.get("mode")) == "freeze":
                if clean_history:
                    reference_frame = clean_history[0]
            if event.defect_type == "bad_region":
                if event.event_id not in resolved_regions:
                    resolved_regions[event.event_id], region_selection[event.event_id] = (
                        select_activity_aware_region(
                            frame=frame,
                            reference_frame=reference_frame,
                            params=event.params,
                            rng=rng,
                        )
                    )
                region = resolved_regions[event.event_id]
            output_frame, region = apply_defect_to_frame(
                frame=frame,
                event=event,
                rng=rng,
                reference_frame=reference_frame,
                region=region,
            )
        else:
            last_clean_frame = frame.copy()
            clean_history.append(frame.copy())

        writer.write(output_frame)

        if event is not None and frame_idx == event.start_frame:
            record = asdict(event)
            record["end_frame"] = event.end_frame
            record["start_time_sec"] = (
                round(event.start_frame / info.fps, 4) if info.fps > 0 else None
            )
            record["end_time_sec"] = (
                round(event.end_frame / info.fps, 4) if info.fps > 0 else None
            )
            if event.defect_type == "bad_region":
                record["region"] = region or resolved_regions.get(event.event_id) or list(
                    region_from_params(event.params, info.width, info.height)
                )
                record["region_selection"] = region_selection.get(
                    event.event_id, "param_fallback"
                )
                if str(event.params.get("mode")) == "freeze":
                    record["freeze_lookback"] = max(1, freeze_lookback)
            manifest_events.append(record)

        frame_idx += 1

    cap.release()
    writer.release()

    summary = {
        "input_video": str(src_path),
        "output_video": str(output),
        "fps": info.fps,
        "width": info.width,
        "height": info.height,
        "frame_count": info.frame_count,
        "seed": seed,
        "requested_defect_ratio": defect_ratio,
        "effective_defect_ratio": round(affected_frames / max(1, info.frame_count), 6),
        "affected_frame_count": affected_frames,
        "events": manifest_events,
    }
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    summary = inject_video(
        input_path=args.input,
        output_path=args.output,
        manifest_path=args.manifest,
        defect_ratio=args.defect_ratio,
        max_defect_ratio=args.max_defect_ratio,
        max_span=args.max_span,
        min_gap=args.min_gap,
        seed=args.seed,
        codec=args.codec,
        freeze_lookback=args.freeze_lookback,
    )
    print(f"Input video: {summary['input_video']}")
    print(f"Output video: {summary['output_video']}")
    print(f"Manifest: {Path(args.manifest) if args.manifest else Path(summary['output_video']).with_suffix('.manifest.json')}")
    print(
        f"Affected frames: {summary['affected_frame_count']}/{summary['frame_count']} "
        f"({summary['effective_defect_ratio']:.2%})"
    )


if __name__ == "__main__":
    main()
