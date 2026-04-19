#!/usr/bin/env python3
"""
Generate documentation images for the defect types used in experiments.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from inject_video_defects import DefectEvent, apply_defect_to_frame

BOX_COLOR = (0, 0, 255)
TEXT_COLOR = (245, 245, 245)
SUBTEXT_COLOR = (210, 210, 210)
PANEL_BG = (16, 16, 16)
FOOTER_BG = (20, 20, 20)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate documentation images for defect types.")
    ap.add_argument(
        "--input",
        default="inputs/synthetic/sample_clean.mp4",
        help="Source clean video used to render the documentation figures.",
    )
    ap.add_argument(
        "--output-dir",
        default="docs/images",
        help="Directory to store generated documentation images.",
    )
    ap.add_argument("--seed", type=int, default=17, help="Random seed. Default: 17")
    return ap.parse_args()


def read_frame(path: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Unable to read frame {frame_idx} from {path}")
    return frame


def region_from_xywh(x: int, y: int, w: int, h: int, width: int, height: int) -> dict:
    return {
        "x_frac": x / float(width),
        "y_frac": y / float(height),
        "w_frac": w / float(width),
        "h_frac": h / float(height),
    }


def labeled_panel(
    title: str,
    frame: np.ndarray,
    region: list[int] | None = None,
    subtitle: str | None = None,
) -> np.ndarray:
    bottom_pad = 30 if subtitle else 8
    canvas = cv2.copyMakeBorder(frame, 48, bottom_pad, 8, 8, cv2.BORDER_CONSTANT, value=PANEL_BG)
    cv2.putText(
        canvas,
        title,
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            canvas,
            subtitle,
            (18, canvas.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            SUBTEXT_COLOR,
            1,
            cv2.LINE_AA,
        )
    if region is not None:
        x, y, w, h = region
        cv2.rectangle(canvas, (x + 8, y + 48), (x + 8 + w, y + 48 + h), BOX_COLOR, 2)
    return canvas


def stack_grid(images: list[np.ndarray], columns: int = 3, gap: int = 8) -> np.ndarray:
    rows = []
    for start in range(0, len(images), columns):
        row_imgs = images[start : start + columns]
        while len(row_imgs) < columns:
            row_imgs.append(np.zeros_like(images[0]))
        row = row_imgs[0]
        for img in row_imgs[1:]:
            spacer = np.full((row.shape[0], gap, 3), 12, dtype=np.uint8)
            row = np.hstack([row, spacer, img])
        rows.append(row)

    grid = rows[0]
    for row in rows[1:]:
        spacer = np.full((gap, grid.shape[1], 3), 12, dtype=np.uint8)
        grid = np.vstack([grid, spacer, row])
    return grid


def add_footer_note(image: np.ndarray, lines: list[str]) -> np.ndarray:
    footer_h = 18 + 24 * len(lines)
    footer = np.full((footer_h, image.shape[1], 3), FOOTER_BG, dtype=np.uint8)
    for idx, line in enumerate(lines):
        cv2.putText(
            footer,
            line,
            (16, 28 + 24 * idx),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )
    return np.vstack([image, footer])


def add_overlay_demo(frame: np.ndarray, region: list[int], label: str) -> np.ndarray:
    demo = labeled_panel(
        "Overlay Example",
        frame,
        region=region,
        subtitle="red box = detected anomaly location",
    )
    x, y, w, h = region
    box_x = x + 8
    box_y = y + 48
    label_origin = (box_x + 4, box_y - 10 if box_y >= 32 else box_y + h + 24)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.58
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    label_x = int(np.clip(label_origin[0], 8, max(8, demo.shape[1] - text_w - 14)))
    label_y = int(
        np.clip(
            label_origin[1],
            text_h + 10,
            max(text_h + 10, demo.shape[0] - baseline - 8),
        )
    )
    top_left = (label_x - 6, label_y - text_h - 6)
    bottom_right = (label_x + text_w + 6, label_y + baseline + 4)
    cv2.rectangle(demo, top_left, bottom_right, FOOTER_BG, thickness=-1)
    cv2.rectangle(demo, top_left, bottom_right, BOX_COLOR, thickness=1)
    cv2.putText(
        demo,
        label,
        (label_x, label_y),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        cv2.LINE_AA,
    )
    return demo


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    prev_frame = read_frame(args.input, 84)
    clean_frame = read_frame(args.input, 90)

    h, w = clean_frame.shape[:2]
    region = [110, 48, 94, 70]
    region_params = {
        **region_from_xywh(*region, w, h),
        "mode": "blank",
    }
    noise_event = DefectEvent(
        event_id=1,
        start_frame=90,
        length=1,
        defect_type="noise",
        params={"sigma": 14.0, "speckle_prob": 0.0011},
    )
    flicker_event = DefectEvent(
        event_id=2,
        start_frame=90,
        length=1,
        defect_type="flicker",
        params={"gain": 1.10, "bias": -7.0, "channel_jitter": [1.02, 0.98, 1.01]},
    )
    blank_event = DefectEvent(
        event_id=3,
        start_frame=90,
        length=1,
        defect_type="bad_region",
        params={**region_params, "mode": "blank"},
    )
    pixelate_event = DefectEvent(
        event_id=4,
        start_frame=90,
        length=1,
        defect_type="bad_region",
        params={**region_params, "mode": "pixelate"},
    )
    freeze_event = DefectEvent(
        event_id=5,
        start_frame=90,
        length=1,
        defect_type="bad_region",
        params={**region_params, "mode": "freeze"},
    )

    noise_frame, _ = apply_defect_to_frame(clean_frame, noise_event, rng)
    flicker_frame, _ = apply_defect_to_frame(clean_frame, flicker_event, rng)
    blank_frame, blank_region = apply_defect_to_frame(clean_frame, blank_event, rng, clean_frame, region)
    pixelate_frame, pixelate_region = apply_defect_to_frame(clean_frame, pixelate_event, rng, clean_frame, region)
    freeze_frame, freeze_region = apply_defect_to_frame(clean_frame, freeze_event, rng, prev_frame, region)

    overview = stack_grid(
        [
            labeled_panel("Clean", clean_frame, subtitle="no injected defect"),
            labeled_panel("Noise", noise_frame, subtitle="full-frame transient noise"),
            labeled_panel("Flicker", flicker_frame, subtitle="full-frame brightness/color jump"),
            labeled_panel(
                "Bad Region / Blank",
                blank_frame,
                blank_region,
                subtitle="local patch loses valid content",
            ),
            labeled_panel(
                "Bad Region / Pixelate",
                pixelate_frame,
                pixelate_region,
                subtitle="local patch becomes blocky / coarse",
            ),
            labeled_panel(
                "Bad Region / Freeze",
                freeze_frame,
                freeze_region,
                subtitle="local patch stays on stale content",
            ),
        ],
        columns=3,
    )
    overview = add_footer_note(
        overview,
        [
            "Red box = anomaly location annotation added by the tool. The red box is not the defect itself.",
            "Noise and flicker usually affect the full frame, so they are shown without a local box.",
        ],
    )
    cv2.imwrite(str(output_dir / "defect_types_overview.png"), overview)

    freeze_doc = stack_grid(
        [
            labeled_panel(
                "Prev Clean",
                prev_frame,
                region,
                subtitle="older content source",
            ),
            labeled_panel(
                "Current Clean",
                clean_frame,
                region,
                subtitle="expected content now",
            ),
            labeled_panel(
                "Current + Freeze",
                freeze_frame,
                freeze_region,
                subtitle="only this local patch is stale",
            ),
        ],
        columns=3,
    )
    freeze_doc = add_footer_note(
        freeze_doc,
        [
            "freeze bad_region = only one local patch is frozen on old content, not the whole frame.",
            "The red box is an explanation marker showing the stale patch location.",
        ],
    )
    cv2.imwrite(str(output_dir / "freeze_bad_region_explained.png"), freeze_doc)

    overlay_demo = add_overlay_demo(freeze_frame, freeze_region, "ANOMALY | freeze hint")
    overlay_demo = add_footer_note(
        overlay_demo,
        [
            "same red box as annotated.mp4",
            "type text = hint only",
            "main outputs = time + bbox",
        ],
    )
    cv2.imwrite(str(output_dir / "detector_overlay_example.png"), overlay_demo)

    print(f"Generated: {output_dir / 'defect_types_overview.png'}")
    print(f"Generated: {output_dir / 'freeze_bad_region_explained.png'}")
    print(f"Generated: {output_dir / 'detector_overlay_example.png'}")


if __name__ == "__main__":
    main()
