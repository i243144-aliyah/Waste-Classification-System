"""Run waste-class predictions for one image or all images in a directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="An image file or directory (searched recursively)")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    return parser.parse_args()


def image_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            (item for item in path.rglob("*") if item.is_file() and item.suffix.casefold() in IMAGE_EXTENSIONS),
            key=lambda item: str(item).casefold(),
        )
    raise FileNotFoundError(f"Image path does not exist: {path}")


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(array)


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")
    model_path = args.models_dir / "waste_classifier.keras"
    names_path = args.models_dir / "class_names.json"
    if not model_path.exists() or not names_path.exists():
        raise FileNotFoundError(f"Model artifacts are missing from {args.models_dir}. Run train.py first.")
    class_names = json.loads(names_path.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(model_path)
    paths = image_paths(args.image)
    if not paths:
        print("No supported images found.", file=sys.stderr)
        return 1

    failures = 0
    for path in paths:
        try:
            probabilities = model.predict(load_image(path)[None, ...], verbose=0)[0]
            top_index = int(np.argmax(probabilities))
            confidence = float(probabilities[top_index])
            result = {
                "image": str(path),
                "prediction": class_names[top_index] if confidence >= args.threshold else "uncertain / retry",
                "top_class": class_names[top_index],
                "confidence": round(confidence, 6),
                "confidence_percent": f"{confidence * 100:.2f}%",
                "probabilities": {
                    name: round(float(probability), 6) for name, probability in zip(class_names, probabilities)
                },
            }
            print(json.dumps(result))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            failures += 1
            print(json.dumps({"image": str(path), "error": str(exc)}), file=sys.stderr)
    return 1 if failures == len(paths) else 0


if __name__ == "__main__":
    raise SystemExit(main())

