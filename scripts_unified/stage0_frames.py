"""Stage 0: keep the sharpest frame from each of N equal time windows of a video.

Same method as scripts/extract_frames.py: sharpness = variance of the Laplacian on a grayscale
copy resized to `work_width` pixels wide; the winner of each window is resized so its longest
side is at most `max_side` and saved as JPEG.

Input : one video file (source/videos/<video>.<ext>)
Output: <out_dir>/frame_0000.jpg ...   the sharpest frame of each window
        <out_dir>/frames_log.csv       file, window, source_frame, sharpness
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2


def sharpness(frame, work_width=960):
    """Variance of the Laplacian of a grayscale copy scaled to work_width pixels wide."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = work_width / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.Laplacian(small, cv2.CV_64F).var()


def resize_max_side(frame, max_side):
    """Shrink so the longest side is max_side (never enlarges). None = keep full resolution."""
    if max_side is None:
        return frame
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def extract_sharp_frames(video_path, output_dir, n_windows=200, max_side=1920, jpg_quality=95,
                         work_width=960):
    """Returns a summary dict (frames read, header frame count, frames saved)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video reports 0 frames: {video_path}")

    n_windows = min(n_windows, total)   # very short videos still work
    records = []
    current_window = 0
    best_score, best_idx, best_frame = -1.0, -1, None

    def save_best(window):
        name = f"frame_{window:04d}.jpg"
        out = resize_max_side(best_frame, max_side)
        if not cv2.imwrite(str(output_dir / name), out, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality]):
            raise RuntimeError(f"Could not write {output_dir / name}")
        records.append({"file": name, "window": window, "source_frame": best_idx,
                        "sharpness": round(best_score, 2)})

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        window = min(idx * n_windows // total, n_windows - 1)
        if window != current_window:            # entered a new window: save the previous winner
            if best_frame is not None:
                save_best(current_window)
            current_window = window
            best_score, best_idx, best_frame = -1.0, -1, None
        score = sharpness(frame, work_width)
        if score > best_score:
            best_score, best_idx, best_frame = score, idx, frame
        idx += 1

    if best_frame is not None:                  # the last window never "ends", so save it here
        save_best(current_window)
    cap.release()
    if not records:
        raise RuntimeError(f"No frames could be read from {video_path}")

    with open(output_dir / "frames_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print(f"Read {idx} frames (header said {total}); saved {len(records)} to {output_dir}")
    return {"frames_read": idx, "frames_in_header": total, "frames_saved": len(records)}


def run(ctx):
    """Pipeline entry point. ctx comes from run_control.execute."""
    s = ctx["settings"]
    return extract_sharp_frames(ctx["video_path"], ctx["out_dir"], n_windows=s["n_windows"],
                                max_side=s["max_side"] or None, jpg_quality=s["jpg_quality"],
                                work_width=s["work_width"])


def validate_output(out_dir, settings):
    """Problems with a frames folder (used when checking returned outputs)."""
    out_dir = Path(out_dir)
    problems = []
    if not (out_dir / "frames_log.csv").is_file():
        problems.append("frames_log.csv is missing")
    if not list(out_dir.glob("frame_*.jpg")):
        problems.append("no frame_*.jpg files")
    return problems
