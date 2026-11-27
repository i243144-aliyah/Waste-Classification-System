"""Infer a video's waste class, extract sharp frames, and fine-tune the model."""

from __future__ import annotations

import argparse
import re
import statistics
import subprocess
import sys
from pathlib import Path

import cv2


CLASS_NAMES = ("plastic_bottles", "can", "paper_cardboard", "other")
FILENAME_LABEL_PREFIXES = {
    "plastic_bottles": "plastic_bottles",
    "plastic_bottle": "plastic_bottles",
    "paper_cardboard": "paper_cardboard",
    "can": "can",
    "other": "other",
}
SHARPNESS_ANALYSIS_MAX_DIMENSION = 640


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Input .mp4, .avi, .mov, or other video")
    parser.add_argument(
        "--label",
        choices=CLASS_NAMES,
        help="Optional override when the filename does not start with a category",
    )
    parser.add_argument("--fps", type=float, default=3.0, help="Target frame extraction rate")
    parser.add_argument("--blur-threshold", type=float, default=80.0)
    parser.add_argument("--output-dir", type=Path, default=Path("data/custom_videos"))
    training_mode = parser.add_mutually_exclusive_group()
    training_mode.add_argument(
        "--fine-tune",
        dest="fine_tune",
        action="store_true",
        help="Fine-tune after extraction (the default; retained for compatibility)",
    )
    training_mode.add_argument(
        "--extract-only",
        dest="fine_tune",
        action="store_false",
        help="Extract frames without starting fine-tuning",
    )
    parser.set_defaults(fine_tune=True)
    parser.add_argument("--epochs", type=int, default=8)
    return parser.parse_args()


def safe_video_stem(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").casefold()
    return stem or "video"


def infer_label_from_filename(path: Path) -> str:
    """Infer a canonical class from a category-prefixed filename."""
    normalized_stem = safe_video_stem(path)
    matches = {
        label
        for prefix, label in FILENAME_LABEL_PREFIXES.items()
        if normalized_stem == prefix or normalized_stem.startswith(f"{prefix}_")
    }
    if len(matches) == 1:
        return matches.pop()
    expected = ", ".join(f"{prefix}_<suffix>" for prefix in FILENAME_LABEL_PREFIXES)
    raise ValueError(
        f"Cannot infer one category from video filename '{path.name}'. "
        f"Rename it using one of these patterns: {expected}; or pass --label explicitly."
    )


def resolve_label(path: Path, explicit_label: str | None) -> tuple[str, bool]:
    """Resolve the label and reject conflicting filename/CLI labels."""
    if explicit_label is None:
        return infer_label_from_filename(path), True
    try:
        inferred_label = infer_label_from_filename(path)
    except ValueError:
        return explicit_label, False
    if inferred_label != explicit_label:
        raise ValueError(
            f"Filename '{path.name}' indicates '{inferred_label}', but --label is "
            f"'{explicit_label}'. Rename the video or provide the matching label."
        )
    return explicit_label, False


def next_output_index(destination: Path, prefix: str) -> int:
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.jpg$", re.IGNORECASE)
    indices = []
    for path in destination.glob(f"{prefix}*.jpg"):
        match = pattern.match(path.name)
        if match:
            indices.append(int(match.group(1)))
    return max(indices, default=0) + 1


def sharpness_score(frame) -> float:
    """Return a resolution-normalized Laplacian variance score.

    Laplacian variance changes substantially with image resolution. Measuring a
    downscaled analysis copy keeps the CLI threshold meaningful for phone video,
    including 4K footage, while the original full-resolution frame is saved.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    longest_edge = max(height, width)
    if longest_edge > SHARPNESS_ANALYSIS_MAX_DIMENSION:
        scale = SHARPNESS_ANALYSIS_MAX_DIMENSION / longest_edge
        gray = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames(
    video_path: Path,
    label: str,
    target_fps: float,
    blur_threshold: float,
    output_dir: Path,
) -> tuple[list[Path], dict[str, int | float | str]]:
    if target_fps <= 0:
        raise ValueError("--fps must be greater than zero")
    if blur_threshold < 0:
        raise ValueError("--blur-threshold must be zero or greater")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not open video: {video_path}")
    native_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if native_fps <= 0:
        capture.release()
        raise RuntimeError("The video's native FPS is missing or invalid")
    frame_step = max(1, round(native_fps / target_fps))
    destination = output_dir / label
    destination.mkdir(parents=True, exist_ok=True)
    prefix = f"{label}_{safe_video_stem(video_path)}_frame_"
    output_index = next_output_index(destination, prefix)

    total_read = sampled = blurry = 0
    sharpness_scores: list[float] = []
    saved_paths: list[Path] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number = total_read
            total_read += 1
            if frame_number % frame_step != 0:
                continue
            sampled += 1
            sharpness = sharpness_score(frame)
            sharpness_scores.append(sharpness)
            if sharpness < blur_threshold:
                blurry += 1
                continue
            output_path = destination / f"{prefix}{output_index:04d}.jpg"
            # OpenCV stores BGR arrays but converts them to standard JPEG color
            # channel order while encoding, producing a normal RGB-viewable file.
            if not cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write extracted frame: {output_path}")
            saved_paths.append(output_path)
            output_index += 1
    finally:
        capture.release()

    summary: dict[str, int | float | str] = {
        "total_frames_read": total_read,
        "sampled_frames": sampled,
        "blurry_frames_skipped": blurry,
        "valid_frames_saved": len(saved_paths),
        "native_fps": native_fps,
        "frame_step": frame_step,
        "blur_threshold": blur_threshold,
        "sharpness_min": min(sharpness_scores, default=0.0),
        "sharpness_median": statistics.median(sharpness_scores) if sharpness_scores else 0.0,
        "sharpness_max": max(sharpness_scores, default=0.0),
        "destination": str(destination.resolve()),
    }
    return saved_paths, summary


def run_fine_tuning(destination: Path, epochs: int) -> None:
    if epochs < 1:
        raise ValueError("--epochs must be positive")
    project_root = Path(__file__).resolve().parent.parent
    destination = destination.resolve()
    model_path = project_root / "models" / "waste_classifier.keras"
    if not model_path.is_file():
        raise FileNotFoundError(f"Existing trained model not found: {model_path}")
    command = [
        sys.executable,
        str(project_root / "src" / "train.py"),
        "--data-dir",
        str(project_root / "data"),
        "--models-dir",
        str(project_root / "models"),
        "--resume-from",
        str(model_path),
        "--include-custom-dir",
        str(destination),
        "--epochs",
        str(epochs),
    ]
    print("\nStarting leakage-aware incremental fine-tuning...")
    subprocess.run(command, cwd=project_root, check=True)


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    label, inferred = resolve_label(args.video, args.label)
    print(f"Category: {label} ({'inferred from filename' if inferred else 'provided by --label'})")
    print(f"Workflow: {'extract and fine-tune' if args.fine_tune else 'extract only'}")
    saved_paths, summary = extract_frames(
        args.video, label, args.fps, args.blur_threshold, output_dir
    )
    print("\nVideo ingestion summary")
    print(f"Native FPS:            {summary['native_fps']:.3f}")
    print(f"Frame sampling step:   {summary['frame_step']}")
    print(f"Total frames read:     {summary['total_frames_read']}")
    print(f"Sampled frames:        {summary['sampled_frames']}")
    print(
        "Sharpness min/median/max: "
        f"{summary['sharpness_min']:.1f} / "
        f"{summary['sharpness_median']:.1f} / "
        f"{summary['sharpness_max']:.1f} "
        f"(threshold {summary['blur_threshold']:.1f})"
    )
    print(f"Blurry frames skipped: {summary['blurry_frames_skipped']}")
    print(f"Valid frames saved:    {summary['valid_frames_saved']}")
    print(f"Destination:           {summary['destination']}")
    if not saved_paths:
        raise RuntimeError("No sharp frames were extracted; lower --blur-threshold or inspect the video")
    if args.fine_tune:
        run_fine_tuning(output_dir / label, args.epochs)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)

