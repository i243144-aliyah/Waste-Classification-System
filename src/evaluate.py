"""Evaluate the saved classifier on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


IMAGE_SIZE = (224, 224)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = args.models_dir / "waste_classifier.keras"
    names_path = args.models_dir / "class_names.json"
    test_dir = args.data_dir / "test"
    for required in (model_path, names_path, test_dir):
        if not required.exists():
            raise FileNotFoundError(f"Missing {required}. Run the preceding pipeline steps first.")
    class_names = json.loads(names_path.read_text(encoding="utf-8"))
    raw_dataset = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        class_names=class_names,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size,
        label_mode="int",
        shuffle=False,
    )
    dataset = raw_dataset.map(
        lambda images, labels: (tf.keras.applications.mobilenet_v2.preprocess_input(images), labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).cache().prefetch(tf.data.AUTOTUNE)
    model = tf.keras.models.load_model(model_path)
    probabilities = model.predict(dataset, verbose=1)
    predicted = np.argmax(probabilities, axis=1)
    actual = np.concatenate([labels.numpy() for _, labels in dataset])
    labels = list(range(len(class_names)))
    report = classification_report(
        actual, predicted, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, labels=labels, average="weighted", zero_division=0)),
        "classification_report": report,
    }
    args.models_dir.mkdir(parents=True, exist_ok=True)
    (args.models_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    matrix = confusion_matrix(actual, predicted, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Waste classifier confusion matrix")
    plt.tight_layout()
    plt.savefig(args.models_dir / "confusion_matrix.png", dpi=180)
    plt.close()

    print(classification_report(actual, predicted, labels=labels, target_names=class_names, zero_division=0))
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

