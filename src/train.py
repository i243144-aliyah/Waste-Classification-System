"""Train and export a two-stage MobileNetV2 waste classifier."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONHASHSEED", "42")

import numpy as np
import tensorflow as tf


SEED = 42
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ("can", "other", "paper_cardboard", "plastic_bottles")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--no-quantize-tflite", action="store_true", help="Export a float TFLite model")
    parser.add_argument("--resume-from", type=Path, help="Existing Keras model for incremental fine-tuning")
    parser.add_argument(
        "--include-custom-dir",
        type=Path,
        help="Custom image root containing class folders, or one class folder",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Incremental fine-tuning epochs")
    parser.add_argument(
        "--promotion-tolerance",
        type=float,
        default=0.01,
        help="Maximum validation-accuracy drop allowed when promoting an incremental model",
    )
    return parser.parse_args()


def set_reproducibility() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def load_datasets(data_dir: Path, batch_size: int):
    for split in ("train", "val"):
        if not (data_dir / split).is_dir():
            raise FileNotFoundError(f"Missing dataset split: {data_dir / split}. Run prepare_data.py first.")
    common = dict(image_size=IMAGE_SIZE, batch_size=batch_size, label_mode="categorical", seed=SEED)
    train = tf.keras.utils.image_dataset_from_directory(data_dir / "train", shuffle=True, **common)
    class_names = train.class_names
    validation = tf.keras.utils.image_dataset_from_directory(
        data_dir / "val", shuffle=False, class_names=class_names, **common
    )
    return train, validation, class_names


def prepare_datasets(train, validation):
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
            tf.keras.layers.RandomRotation(20 / 360, fill_mode="reflect", seed=SEED),
            tf.keras.layers.RandomZoom((-0.15, 0.15), (-0.15, 0.15), fill_mode="reflect", seed=SEED),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255), seed=SEED),
            tf.keras.layers.RandomContrast(0.15, seed=SEED),
        ],
        name="camera_augmentation",
    )

    def augment_and_preprocess(images, labels):
        images = augmentation(images, training=True)
        return tf.keras.applications.mobilenet_v2.preprocess_input(images), labels

    def preprocess(images, labels):
        return tf.keras.applications.mobilenet_v2.preprocess_input(images), labels

    autotune = tf.data.AUTOTUNE
    train = train.cache().shuffle(1000, seed=SEED, reshuffle_each_iteration=True)
    train = train.map(augment_and_preprocess, num_parallel_calls=autotune).prefetch(autotune)
    validation = validation.cache().map(preprocess, num_parallel_calls=autotune).prefetch(autotune)
    return train, validation


def build_model(num_classes: int):
    base = tf.keras.applications.MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3)
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    features = base(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.BatchNormalization()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(features)
    return tf.keras.Model(inputs, outputs), base


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )


def callbacks(models_dir: Path):
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        models_dir / "waste_classifier.keras", monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
    )
    return checkpoint, [
        checkpoint,
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=0.2, patience=2, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(models_dir / "training_log.csv", append=True),
    ]


def export_tflite(model_path: Path, output_path: Path, quantize: bool) -> None:
    best_model = tf.keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    output_path.write_bytes(converter.convert())


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS),
        key=lambda path: str(path).casefold(),
    )


def collect_custom_images(custom_dir: Path) -> dict[str, list[Path]]:
    """Accept either a four-class root or a single directory named as one class."""
    if not custom_dir.is_dir():
        raise FileNotFoundError(f"Custom image directory does not exist: {custom_dir}")
    result = {name: [] for name in CLASS_NAMES}
    if custom_dir.name.casefold() in CLASS_NAMES:
        label = custom_dir.name.casefold()
        result[label] = image_files(custom_dir)
        return result
    folders = {path.name.casefold(): path for path in custom_dir.iterdir() if path.is_dir()}
    for label in CLASS_NAMES:
        if label in folders:
            result[label] = image_files(folders[label])
    return result


def stratified_custom_split(
    custom_images: dict[str, list[Path]],
) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    """Create a deterministic 80/20 split independently inside every represented class."""
    rng = random.Random(SEED)
    train, validation = {name: [] for name in CLASS_NAMES}, {name: [] for name in CLASS_NAMES}
    for label in CLASS_NAMES:
        paths = list(custom_images[label])
        if not paths:
            continue
        if len(paths) < 2:
            raise ValueError(f"At least two custom images are required for class '{label}'")
        rng.shuffle(paths)
        validation_count = max(1, round(len(paths) * 0.20))
        validation_count = min(validation_count, len(paths) - 1)
        validation[label] = paths[:validation_count]
        train[label] = paths[validation_count:]
    if not any(train.values()):
        raise ValueError(f"No supported images were found in {custom_images}")
    return train, validation


def build_replay_training_paths(
    custom_train: dict[str, list[Path]], data_dir: Path
) -> tuple[list[Path], list[int], dict[str, int]]:
    """Balance new examples with deterministic replay from the original training split."""
    rng = random.Random(SEED)
    base = {label: image_files(data_dir / "train" / label) for label in CLASS_NAMES}
    missing_base = [label for label, paths in base.items() if not paths]
    if missing_base:
        raise FileNotFoundError(f"Original training images are missing for: {', '.join(missing_base)}")

    # Use the largest new-class pool as the per-class target, capped by the
    # total material available to the smallest class. This yields exactly
    # balanced batches while retaining as much new data as possible.
    target = max(len(paths) for paths in custom_train.values())
    target = min(target, min(len(base[label]) + len(custom_train[label]) for label in CLASS_NAMES))
    if target < 1:
        raise ValueError("The incremental training set is empty")

    selected: dict[str, list[Path]] = {}
    for label in CLASS_NAMES:
        new_paths = list(custom_train[label])
        rng.shuffle(new_paths)
        if len(new_paths) >= target:
            selected[label] = new_paths[:target]
        else:
            replay_needed = target - len(new_paths)
            selected[label] = new_paths + rng.sample(base[label], replay_needed)
        rng.shuffle(selected[label])

    paths: list[Path] = []
    labels: list[int] = []
    for index, label in enumerate(CLASS_NAMES):
        paths.extend(selected[label])
        labels.extend([index] * len(selected[label]))
    combined = list(zip(paths, labels))
    rng.shuffle(combined)
    paths, labels = map(list, zip(*combined))
    return paths, labels, {label: len(selected[label]) for label in CLASS_NAMES}


def make_incremental_dataset(
    paths: list[Path], labels: list[int], batch_size: int, training: bool
) -> tf.data.Dataset:
    path_values = [str(path) for path in paths]
    dataset = tf.data.Dataset.from_tensor_slices((path_values, labels))

    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, tf.one_hot(label, len(CLASS_NAMES))

    dataset = dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
                tf.keras.layers.RandomRotation(20 / 360, fill_mode="reflect", seed=SEED),
                tf.keras.layers.RandomZoom((-0.15, 0.15), (-0.15, 0.15), fill_mode="reflect", seed=SEED),
                tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255), seed=SEED),
                tf.keras.layers.RandomContrast(0.15, seed=SEED),
            ]
        )
        dataset = dataset.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
        dataset = dataset.map(
            lambda images, targets: (augmentation(images, training=True), targets),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    dataset = dataset.map(
        lambda images, targets: (tf.keras.applications.mobilenet_v2.preprocess_input(images), targets),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def find_backbone(model: tf.keras.Model) -> tf.keras.Model:
    candidates = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.casefold()
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one MobileNetV2 backbone, found {[layer.name for layer in candidates]}")
    return candidates[0]


def configure_incremental_layers(model: tf.keras.Model) -> None:
    backbone = find_backbone(model)
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers[-30:]:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
    for layer in model.layers:
        if layer is backbone:
            continue
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)


def incremental_fine_tune(args: argparse.Namespace) -> int:
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive")
    if not 0.0 <= args.promotion_tolerance <= 1.0:
        raise ValueError("--promotion-tolerance must be between 0 and 1")
    resume_path = args.resume_from.resolve()
    if not resume_path.is_file():
        raise FileNotFoundError(f"Existing model not found: {resume_path}")
    class_names_path = resume_path.parent / "class_names.json"
    if not class_names_path.is_file():
        raise FileNotFoundError(f"Class-index metadata not found: {class_names_path}")
    saved_class_names = json.loads(class_names_path.read_text(encoding="utf-8"))
    if saved_class_names != list(CLASS_NAMES):
        raise ValueError(
            f"Model class order {saved_class_names} does not match expected order {list(CLASS_NAMES)}"
        )
    for split in ("train", "val"):
        if not (args.data_dir / split).is_dir():
            raise FileNotFoundError(f"Missing original data split: {args.data_dir / split}")

    custom = collect_custom_images(args.include_custom_dir)
    custom_train, custom_validation = stratified_custom_split(custom)
    train_paths, train_labels, replay_counts = build_replay_training_paths(custom_train, args.data_dir)

    validation_paths: list[Path] = []
    validation_labels: list[int] = []
    for index, label in enumerate(CLASS_NAMES):
        paths = image_files(args.data_dir / "val" / label) + custom_validation[label]
        validation_paths.extend(paths)
        validation_labels.extend([index] * len(paths))
    if not validation_paths:
        raise ValueError("The combined validation dataset is empty")

    print("Incremental dataset summary")
    print(f"{'class':<22}{'custom train':>14}{'custom val':>12}{'replay mix':>13}")
    for label in CLASS_NAMES:
        print(
            f"{label:<22}{len(custom_train[label]):>14}{len(custom_validation[label]):>12}"
            f"{replay_counts[label]:>13}"
        )
    print("The original data/test split is untouched.")

    train_dataset = make_incremental_dataset(train_paths, train_labels, args.batch_size, training=True)
    validation_dataset = make_incremental_dataset(
        validation_paths, validation_labels, args.batch_size, training=False
    )
    model = tf.keras.models.load_model(resume_path)
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} model outputs, found {model.output_shape[-1]}")

    baseline_accuracy = float(model.evaluate(validation_dataset, verbose=0, return_dict=True)["accuracy"])
    print(f"Baseline combined validation accuracy: {baseline_accuracy:.4f}")
    configure_incremental_layers(model)
    compile_model(model, 1e-5)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = args.models_dir / "incremental_candidate.keras"
    callbacks_list = [
        tf.keras.callbacks.ModelCheckpoint(
            candidate_path, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(args.models_dir / "incremental_training_log.csv"),
    ]
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        callbacks=callbacks_list,
    )
    candidate = tf.keras.models.load_model(candidate_path)
    candidate_accuracy = float(candidate.evaluate(validation_dataset, verbose=0, return_dict=True)["accuracy"])
    minimum_accuracy = baseline_accuracy - args.promotion_tolerance
    promoted = candidate_accuracy >= minimum_accuracy
    final_path = args.models_dir / "waste_classifier.keras"
    backup_path = args.models_dir / "waste_classifier_prev.keras"

    if promoted:
        temporary_tflite = args.models_dir / "waste_classifier.new.tflite"
        # Convert before touching the published artifacts. A conversion error
        # therefore leaves both the previous Keras and TFLite models intact.
        export_tflite(candidate_path, temporary_tflite, quantize=True)
        shutil.copy2(resume_path, backup_path)
        temporary_path = args.models_dir / "waste_classifier.new.keras"
        shutil.copy2(candidate_path, temporary_path)
        temporary_path.replace(final_path)
        temporary_tflite.replace(args.models_dir / "waste_classifier.tflite")
        print(
            f"Promoted incremental model ({candidate_accuracy:.4f}); previous model backed up to {backup_path}."
        )
    else:
        print(
            f"Rejected incremental model: {candidate_accuracy:.4f} is below the allowed "
            f"minimum {minimum_accuracy:.4f}. Existing model was not changed."
        )

    report = {
        "baseline_validation_accuracy": baseline_accuracy,
        "candidate_validation_accuracy": candidate_accuracy,
        "promotion_tolerance": args.promotion_tolerance,
        "promoted": promoted,
        "custom_train_counts": {label: len(custom_train[label]) for label in CLASS_NAMES},
        "custom_validation_counts": {label: len(custom_validation[label]) for label in CLASS_NAMES},
        "balanced_training_counts": replay_counts,
        "test_split_touched": False,
    }
    (args.models_dir / "incremental_finetune_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    candidate_path.unlink(missing_ok=True)
    return 0


def main() -> int:
    args = parse_args()
    incremental_requested = args.resume_from is not None or args.include_custom_dir is not None
    if incremental_requested:
        if args.resume_from is None or args.include_custom_dir is None:
            raise ValueError("Incremental mode requires both --resume-from and --include-custom-dir")
        set_reproducibility()
        return incremental_fine_tune(args)
    if args.batch_size < 1 or args.stage1_epochs < 1 or args.stage2_epochs < 1:
        raise ValueError("Batch size and both epoch counts must be positive integers")
    set_reproducibility()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    train_raw, validation_raw, class_names = load_datasets(args.data_dir, args.batch_size)
    expected_classes = list(CLASS_NAMES)
    if class_names != expected_classes:
        raise ValueError(f"Expected classes {expected_classes}, found {class_names}")
    (args.models_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    log_file = args.models_dir / "training_log.csv"
    if log_file.exists():
        log_file.unlink()
    train, validation = prepare_datasets(train_raw, validation_raw)
    model, base = build_model(len(class_names))
    compile_model(model, 1e-3)
    checkpoint, stage1_callbacks = callbacks(args.models_dir)
    print("\nStage 1: frozen feature extraction")
    model.fit(train, validation_data=validation, epochs=args.stage1_epochs, callbacks=stage1_callbacks)

    print("\nStage 2: fine-tuning the top 40 MobileNetV2 layers")
    # Fine-tuning begins from the best stage-1 epoch, even when early stopping
    # did not fire and therefore did not restore weights automatically.
    best_stage1 = tf.keras.models.load_model(args.models_dir / "waste_classifier.keras")
    model.set_weights(best_stage1.get_weights())
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    _, stage2_callbacks = callbacks(args.models_dir)
    # Preserve the best validation score from stage 1 across the second fit.
    stage2_callbacks[0] = checkpoint
    model.fit(train, validation_data=validation, epochs=args.stage2_epochs, callbacks=stage2_callbacks)

    export_tflite(
        args.models_dir / "waste_classifier.keras",
        args.models_dir / "waste_classifier.tflite",
        quantize=not args.no_quantize_tflite,
    )
    print(f"Artifacts saved in {args.models_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

