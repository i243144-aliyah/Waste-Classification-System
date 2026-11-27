"""Download, clean, balance, and split the TrashBox image dataset."""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageOps, UnidentifiedImageError


SEED = 42
CLASSES = ("plastic_bottles", "can", "paper_cardboard", "other")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
REPOSITORIES = {
    "TrashBox": (
        "https://github.com/nikhilvenkatkumsetty/TrashBox.git",
        "TrashBox_train_dataset_subfolders",
    ),
    "TrashBox-testandvalid": (
        "https://github.com/nikhilvenkatkumsetty/TrashBox-testandvalid.git",
        "TrashBox_testandvalid_dataset_subfolders",
    ),
}


class HashBKTree:
    """Small metric tree for fast Hamming-distance duplicate lookup."""

    def __init__(self) -> None:
        self.root: tuple[int, dict[int, tuple]] | None = None

    @staticmethod
    def distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = (value, {})
            return
        node = self.root
        while True:
            current, children = node
            distance = self.distance(value, current)
            child = children.get(distance)
            if child is None:
                children[distance] = (value, {})
                return
            node = child

    def has_within(self, value: int, maximum_distance: int) -> bool:
        if self.root is None:
            return False
        pending = [self.root]
        while pending:
            current, children = pending.pop()
            distance = self.distance(value, current)
            if distance <= maximum_distance:
                return True
            lower, upper = distance - maximum_distance, distance + maximum_distance
            pending.extend(child for edge, child in children.items() if lower <= edge <= upper)
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("raw_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--custom-dir", type=Path, help="Folder containing the four target class folders")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional upper limit per class")
    parser.add_argument(
        "--hash-distance",
        type=int,
        default=4,
        help="Maximum perceptual-hash Hamming distance treated as a duplicate (default: 4)",
    )
    return parser.parse_args()


def clone_repositories(raw_dir: Path) -> list[Path]:
    if shutil.which("git") is None:
        raise RuntimeError("Git was not found. Install Git and ensure it is available on PATH.")
    raw_dir.mkdir(parents=True, exist_ok=True)
    roots: list[Path] = []
    for repo_name, (url, dataset_folder) in REPOSITORIES.items():
        repo_dir = raw_dir / repo_name
        if not repo_dir.exists():
            print(f"Cloning {repo_name}...")
            try:
                subprocess.run(
                    ["git", "clone", "--depth", "1", url, str(repo_dir)],
                    check=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"Could not clone {url}") from exc
        dataset_root = find_named_directory(repo_dir, dataset_folder)
        if dataset_root is None:
            raise FileNotFoundError(f"Expected folder '{dataset_folder}' was not found in {repo_dir}")
        roots.append(dataset_root)
    return roots


def find_named_directory(root: Path, expected_name: str) -> Path | None:
    expected = expected_name.casefold()
    if root.name.casefold() == expected:
        return root
    return next((path for path in root.rglob("*") if path.is_dir() and path.name.casefold() == expected), None)


def normalized_parts(path: Path, root: Path) -> list[str]:
    return [part.casefold().replace("_", " ").replace("-", " ").strip() for part in path.relative_to(root).parts[:-1]]


def classify_trashbox_path(path: Path, root: Path) -> str | None:
    """Map a TrashBox source path by inspecting its case-insensitive ancestry."""
    parts = normalized_parts(path, root)
    joined = " / ".join(parts)
    under_plastic = any("plastic" in part for part in parts)
    under_metal = any("metal" in part for part in parts)

    if under_plastic and any("bottle" in part for part in parts):
        return "plastic_bottles"
    can_names = ("beverage cans", "beverage can", "food grade cans", "food grade can", "spray cans", "spray can")
    if under_metal and any(name in joined for name in can_names):
        return "can"
    if any("cardboard" in part or part == "paper" or part.startswith("paper ") for part in parts):
        return "paper_cardboard"
    other_roots = ("glass", "e waste", "ewaste", "medical waste")
    if any(any(name in part for name in other_roots) for part in parts) or under_plastic or under_metal:
        return "other"
    return None


def collect_sources(dataset_roots: list[Path], custom_dir: Path | None) -> dict[str, list[Path]]:
    sources: dict[str, list[Path]] = defaultdict(list)
    for root in dataset_roots:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS:
                target = classify_trashbox_path(path, root)
                if target:
                    sources[target].append(path)

    if custom_dir:
        if not custom_dir.is_dir():
            raise FileNotFoundError(f"Custom dataset directory does not exist: {custom_dir}")
        existing = {p.name.casefold(): p for p in custom_dir.iterdir() if p.is_dir()}
        for class_name in CLASSES:
            folder = existing.get(class_name.casefold())
            if folder:
                sources[class_name].extend(
                    p for p in folder.rglob("*") if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS
                )
            else:
                print(f"Warning: custom class folder not found: {custom_dir / class_name}")
    return sources


def clean_and_deduplicate(
    sources: dict[str, list[Path]], staging_dir: Path, hash_distance: int
) -> tuple[dict[str, list[Path]], Counter]:
    """Validate, RGB-convert, and perceptually deduplicate images within each class."""
    if hash_distance < 0:
        raise ValueError("--hash-distance must be zero or greater")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)
    cleaned: dict[str, list[Path]] = defaultdict(list)
    stats: Counter = Counter()

    for class_name in CLASSES:
        class_dir = staging_dir / class_name
        class_dir.mkdir()
        accepted_hashes = HashBKTree()
        for source in sorted(sources.get(class_name, []), key=lambda p: str(p).casefold()):
            try:
                with Image.open(source) as probe:
                    probe.verify()
                with Image.open(source) as opened:
                    rgb = ImageOps.exif_transpose(opened).convert("RGB")
                    perceptual_hash = int(str(imagehash.phash(rgb)), 16)
                    if accepted_hashes.has_within(perceptual_hash, hash_distance):
                        stats["duplicates"] += 1
                        continue
                    digest = hashlib.sha256(rgb.tobytes()).hexdigest()[:20]
                    destination = class_dir / f"{digest}.jpg"
                    # A digest collision here means identical normalized pixels.
                    if destination.exists():
                        stats["duplicates"] += 1
                        continue
                    rgb.save(destination, "JPEG", quality=95, optimize=True)
                    accepted_hashes.add(perceptual_hash)
                    cleaned[class_name].append(destination)
                    stats["valid"] += 1
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
                stats["corrupt"] += 1
    return cleaned, stats


def balanced_selection(cleaned: dict[str, list[Path]], max_per_class: int | None) -> dict[str, list[Path]]:
    counts = {name: len(cleaned.get(name, [])) for name in CLASSES}
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise RuntimeError(f"No usable images found for: {', '.join(missing)}. Check the downloaded folder layout.")
    if max_per_class is not None and max_per_class < 3:
        raise ValueError("--max-per-class must be at least 3 so every split receives an image")
    target = min(counts.values())
    if max_per_class is not None:
        target = min(target, max_per_class)
    if target < 3:
        raise RuntimeError("At least three unique images are required in every class")
    rng = random.Random(SEED)
    return {name: rng.sample(cleaned[name], target) for name in CLASSES}


def split_counts(total: int) -> tuple[int, int, int]:
    # Per-class allocation is stratified and guarantees non-empty validation/test splits.
    train = max(1, int(total * 0.70))
    validation = max(1, int(total * 0.15))
    test = total - train - validation
    if test < 1:
        train -= 1 - test
        test = 1
    return train, validation, test


def write_splits(selected: dict[str, list[Path]], output_dir: Path) -> dict[str, Counter]:
    for split in ("train", "val", "test"):
        split_dir = output_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True)

    summary = {split: Counter() for split in ("train", "val", "test")}
    rng = random.Random(SEED)
    for class_name in CLASSES:
        images = list(selected[class_name])
        rng.shuffle(images)
        train_count, val_count, _ = split_counts(len(images))
        groups = {
            "train": images[:train_count],
            "val": images[train_count : train_count + val_count],
            "test": images[train_count + val_count :],
        }
        for split, paths in groups.items():
            destination_dir = output_dir / split / class_name
            destination_dir.mkdir()
            for path in paths:
                shutil.copy2(path, destination_dir / path.name)
            summary[split][class_name] = len(paths)
    return summary


def print_summary(summary: dict[str, Counter]) -> None:
    print("\nPrepared dataset image counts")
    print(f"{'class':<22}{'train':>8}{'val':>8}{'test':>8}{'total':>8}")
    print("-" * 54)
    for class_name in CLASSES:
        values = [summary[split][class_name] for split in ("train", "val", "test")]
        print(f"{class_name:<22}{values[0]:>8}{values[1]:>8}{values[2]:>8}{sum(values):>8}")


def main() -> int:
    args = parse_args()
    try:
        roots = clone_repositories(args.raw_dir)
        sources = collect_sources(roots, args.custom_dir)
        staging = args.output_dir / ".cleaned"
        cleaned, stats = clean_and_deduplicate(sources, staging, args.hash_distance)
        selected = balanced_selection(cleaned, args.max_per_class)
        summary = write_splits(selected, args.output_dir)
        print_summary(summary)
        print(f"\nCleaned: {stats['valid']} valid, {stats['duplicates']} duplicates, {stats['corrupt']} corrupt")
        shutil.rmtree(staging)
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

