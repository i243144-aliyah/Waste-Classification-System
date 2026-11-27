# TrashBox four-class waste classifier

This project provides an automated pipeline that downloads TrashBox, cleans and balances its images, trains a MobileNetV2 classifier, evaluates it, and predicts new camera images. It recognizes:

- `plastic_bottles`
- `can`
- `paper_cardboard`
- `other`

The data-preparation command clones both official TrashBox repositories, maps their original subclasses, removes corrupt and perceptually duplicate images, balances the classes, and creates deterministic 70%/15%/15% train/validation/test splits. No manual download or folder rearrangement is needed.

## Setup

Python 3.10 or 3.11 is recommended. Git must be installed and available on `PATH` so the dataset can be cloned.

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source venv/bin/activate
```

Then install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the complete pipeline

Run every command from the repository root.

### 1. Download and prepare data

```bash
python src/prepare_data.py
```

Repositories are cached under `raw_data/`; subsequent runs do not clone them again. Prepared images are written to `data/train`, `data/val`, and `data/test`. To impose a smaller per-class cap, for example 1,000 images, run:

```bash
python src/prepare_data.py --max-per-class 1000
```

### 2. Train

```bash
python src/train.py
```

Training first learns a new classification head for 10 epochs and then fine-tunes the top 40 MobileNetV2 layers for up to 20 epochs. Early stopping can finish either stage sooner. The best Keras model, dynamically quantized TFLite model, class names, and training log are saved under `models/`.

Useful overrides include `--batch-size 16`, `--stage1-epochs 10`, and `--stage2-epochs 20`. If RAM is limited, lower the batch size. To export a float rather than dynamically quantized TFLite model, add `--no-quantize-tflite`.

### 3. Evaluate

```bash
python src/evaluate.py
```

This prints accuracy, macro/weighted F1, and per-class precision and recall. It also creates `models/test_metrics.json` and `models/confusion_matrix.png`.

### 4. Predict new images

Predict one image:

```bash
python src/predict.py --image path/to/image.jpg
```

Or predict every supported image recursively in a directory:

```bash
python src/predict.py --image path/to/images --threshold 0.70
```

The script emits one JSON object per image containing the selected result, confidence percentage, and all four probabilities. If the best probability is below the threshold, `prediction` is `uncertain / retry`; a hardware sorter should not actuate for that result. `top_class` still reports which class had the largest probability for diagnostics.

## Add ESP32-CAM or other local images

Arrange local images using the same four folder names:

```text
camera_photos/
├── plastic_bottles/
├── can/
├── paper_cardboard/
└── other/
```

Merge them automatically while preparing the dataset, then retrain and reevaluate:

```bash
python src/prepare_data.py --custom-dir camera_photos
python src/train.py
python src/evaluate.py
```

Use representative tray lighting, backgrounds, camera distances, and object orientations. Adding real deployment images—especially examples the current model gets wrong—usually improves real-world accuracy. Keep visually related bursts in mind: perceptual deduplication removes close duplicates within a class before splitting to reduce leakage.

## Generated files

```text
raw_data/                         # cached Git repositories
data/{train,val,test}/<class>/    # prepared balanced splits
models/waste_classifier.keras     # best Keras model
models/waste_classifier.tflite    # lightweight deployment model
models/class_names.json           # output-index mapping
models/training_log.csv           # epoch metrics
models/test_metrics.json          # held-out test metrics
models/confusion_matrix.png        # labeled test confusion matrix
```

Data preparation replaces the generated `data/train`, `data/val`, and `data/test` directories on each run. The downloaded repository cache remains intact.

## Adding New Data via Video & Fine-Tuning

Record one waste category per video and begin its filename with the category. Supported prefixes are `plastic_bottle_` or `plastic_bottles_`, `can_`, `paper_cardboard_`, and `other_`; text after that prefix is a free-form suffix, such as `plastic_bottle_01.mp4` or `can_90.mov`.

The ingestion command infers the canonical class from that prefix, samples the video at 3 FPS, saves full-resolution JPEGs under `data/custom_videos/<class>/`, and then starts incremental fine-tuning automatically:

```bash
python src/ingest_video.py --video videos/plastic_bottle_01.mp4
python src/ingest_video.py --video videos/can_90.mp4 --epochs 8
```

For example, `plastic_bottle_01.mp4` is mapped to `plastic_bottles`, and its frames are named `plastic_bottles_plastic_bottle_01_frame_0001.jpg`, etc. The command prints the inferred category before writing anything. An unrecognized filename fails with the accepted naming patterns, and an explicit conflicting label is rejected to prevent dataset contamination.

Extract frames without fine-tuning, for inspection:

```bash
python src/ingest_video.py --video videos/paper_cardboard_04.mp4 --extract-only
```

If an existing video cannot be renamed, provide the class explicitly. Fine-tuning still runs automatically:

```bash
python src/ingest_video.py --video videos/my_recording.mp4 --label can
```

`--fine-tune` remains accepted for compatibility, but it is now the default. Useful overrides include `--fps 2.0`, `--blur-threshold 60`, `--output-dir data/custom_videos`, and `--epochs 8`. Higher blur thresholds keep only sharper images. Re-ingesting a video continues its frame numbering rather than overwriting existing files.

Blur detection uses resolution-normalized Laplacian variance on an aspect-ratio-preserving 640-pixel analysis copy, so its threshold behaves consistently for ordinary and 4K phone videos. The saved frame itself remains at the video's original resolution.

Incremental training deterministically reserves 20% of the custom frames for adaptation validation and uses the other 80% for training. It mixes those frames with equal-size replay samples from the original classes so a single new label does not dominate. The original `data/test` split is never modified or used for model promotion; frames from the new video therefore cannot leak into the held-out test set.

The existing model is evaluated on the combined original/custom validation set before training. MobileNetV2's top 30 layers are fine-tuned at `1e-5`, while all BatchNormalization layers stay frozen. A candidate replaces `models/waste_classifier.keras` only when its validation accuracy improves or remains within one percentage point of that baseline. On promotion, the prior model is preserved as `models/waste_classifier_prev.keras`, the TFLite model is regenerated, and details are written to `models/incremental_finetune_report.json`.

You can also invoke incremental mode directly:

```bash
python src/train.py --resume-from models/waste_classifier.keras --include-custom-dir data/custom_videos/can --epochs 8
```
