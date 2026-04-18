#!/usr/bin/env python3
"""
Inject sparse TV-like transient defects into a video.

The script keeps the affected-frame ratio low by default (1%) and never allows
more than 10% of the full sequence to be modified.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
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

    def contains(self, frame_idx: int) -> bool:
        return self.start_frame <= frame_idx <= self.end_frame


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
    return ap.parse_args()


def get_video_info(path: str) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError("Failed to read video dimensions.")
    if frame_count <= 0:
        raise RuntimeError(
            "Failed to read frame count. Please re-encode the input video first."
        )

    return fps, width, height, frame_count


def choose_events(
    frame_count: int,
    target_ratio: float,
    max_ratio: float,
    max_span: int,
    min_gap: int,
    rng: np.random.Generator,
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
        span = int(rng.integers(1, max(2, max_span + 1)))
        span = min(span, remaining)
        if span <= 0 or span > frame_count:
            continue

        start = int(rng.integers(0, frame_count - span + 1))
        lo = max(0, start - min_gap)
        hi = min(frame_count, start + span + min_gap)
        if occupied[lo:hi].any():
            continue

        defect_type = str(rng.choice(defect_types, p=defect_probs))
        params = build_event_params(defect_type, rng)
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
    noise = rng.normal(0.0, float(params["sigma"]), size=frame.shape).astype(np.float32)
    out += noise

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


def apply_bad_region(
    frame: np.ndarray,
    params: dict,
    reference_frame: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[int]]:
    x, y, bw, bh = region_from_params(params, frame.shape[1], frame.shape[0])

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


def region_from_params(params: dict, width: int, height: int) -> tuple[int, int, int, int]:
    x = int(float(params["x_frac"]) * width)
    y = int(float(params["y_frac"]) * height)
    bw = max(16, int(float(params["w_frac"]) * width))
    bh = max(16, int(float(params["h_frac"]) * height))
    x = int(np.clip(x, 0, max(0, width - bw)))
    y = int(np.clip(y, 0, max(0, height - bh)))
    return x, y, bw, bh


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


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")

    output_path = Path(args.output) if args.output else input_path.with_name(
        f"{input_path.stem}.defected.mp4"
    )
    manifest_path = Path(args.manifest) if args.manifest else output_path.with_suffix(
        ".manifest.json"
    )

    fps, width, height, frame_count = get_video_info(str(input_path))
    rng = np.random.default_rng(args.seed)
    events = choose_events(
        frame_count=frame_count,
        target_ratio=args.defect_ratio,
        max_ratio=args.max_defect_ratio,
        max_span=max(1, args.max_span),
        min_gap=max(0, args.min_gap),
        rng=rng,
    )
    frame_to_event: dict[int, DefectEvent] = {}
    for event in events:
        for frame_idx in range(event.start_frame, event.start_frame + event.length):
            frame_to_event[frame_idx] = event

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {input_path}")
    writer = ensure_writer(str(output_path), args.codec, fps, width, height)

    frame_idx = 0
    affected_frames = 0
    last_clean_frame: np.ndarray | None = None
    manifest_events = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        output_frame = frame
        event = frame_to_event.get(frame_idx)
        region = None
        if event is not None:
            affected_frames += 1
            if event.defect_type == "noise":
                output_frame = apply_noise(frame, event.params, rng)
            elif event.defect_type == "flicker":
                output_frame = apply_flicker(frame, event.params)
            elif event.defect_type == "bad_region":
                output_frame, region = apply_bad_region(
                    frame, event.params, last_clean_frame, rng
                )
            else:
                raise ValueError(f"Unsupported defect type: {event.defect_type}")
        else:
            last_clean_frame = frame.copy()

        writer.write(output_frame)

        if event is not None and frame_idx == event.start_frame:
            record = {
                "event_id": event.event_id,
                "defect_type": event.defect_type,
                "start_frame": event.start_frame,
                "end_frame": event.end_frame,
                "length": event.length,
                "start_time_sec": round(event.start_frame / fps, 4) if fps > 0 else None,
                "end_time_sec": round(event.end_frame / fps, 4) if fps > 0 else None,
                "params": event.params,
            }
            if event.defect_type == "bad_region":
                record["region"] = region or list(region_from_params(event.params, width, height))
            manifest_events.append(record)

        frame_idx += 1

    cap.release()
    writer.release()

    manifest = {
        "input_video": str(input_path),
        "output_video": str(output_path),
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "seed": args.seed,
        "requested_defect_ratio": args.defect_ratio,
        "effective_defect_ratio": round(affected_frames / max(1, frame_count), 6),
        "affected_frame_count": affected_frames,
        "events": manifest_events,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Input video: {input_path}")
    print(f"Output video: {output_path}")
    print(f"Manifest: {manifest_path}")
    print(
        f"Affected frames: {affected_frames}/{frame_count} "
        f"({affected_frames / max(1, frame_count):.2%})"
    )


if __name__ == "__main__":
    main()
