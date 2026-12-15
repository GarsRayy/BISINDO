"""Convert raw BISINDO image folders into a clean landmark CSV + extraction audit."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from src.config import (
    DEFAULT_AUDIT_JSON,
    DEFAULT_DATASET_CSV,
    FEATURE_COLUMNS,
    IMAGE_EXTENSIONS,
    KAGGLE_DATASET_ID,
    LABELS,
    RAW_DATA_DIR,
)
from src.landmark_extractor import HandLandmarkExtractor

_PARTICIPANT_PATTERN = re.compile(r"(p\d+|participant[_-]?\d+|subject[_-]?\d+)", re.IGNORECASE)
_WORKER_EXTRACTOR: HandLandmarkExtractor | None = None


def _init_worker() -> None:
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = HandLandmarkExtractor(static_image_mode=True)
    atexit.register(_WORKER_EXTRACTOR.close)


def _process_single_image(task: tuple[str, str]) -> tuple[str, dict | None, str | None]:
    img_str, root_str = task
    img_path = Path(img_str)
    root_dir = Path(root_str)
    participant, label = infer_metadata(img_path, root_dir)
    if label not in set(LABELS):
        return ("fail", None, f"{img_path} (invalid label: {label})")

    image = cv2.imread(img_str)
    if image is None:
        return ("fail", None, f"{img_path} (unreadable)")

    assert _WORKER_EXTRACTOR is not None
    features, _, num_hands = _WORKER_EXTRACTOR.extract_from_bgr(image, draw=False)
    if features is None:
        return ("fail", None, str(img_path.relative_to(root_dir)))

    row = {
        "participant": participant,
        "label": label,
        "source_kind": infer_source_kind(img_path),
        "filename": str(img_path.relative_to(root_dir)),
        "num_hands": num_hands,
    }
    for col, val in zip(FEATURE_COLUMNS, features.tolist()):
        row[col] = val
    return ("ok", row, None)


def infer_source_kind(image_path: Path) -> str:
    """Distinguish original captures from offline-augmented copies by filename prefix."""
    stem_lower = image_path.stem.lower()
    if stem_lower.startswith(("augmented_", "flip_", "rotate_")):
        return "augmented"
    return "original"


def infer_metadata(image_path: Path, root_dir: Path) -> tuple[str, str]:
    """Infer (participant/split, label) from Kaggle, participant, or Mendeley directory layouts."""
    rel_parts = image_path.relative_to(root_dir).parts
    if len(rel_parts) >= 3:
        maybe_split = rel_parts[-3].lower()
        if maybe_split in {"train", "val", "test"}:
            participant, label = maybe_split, rel_parts[-2].upper()
        else:
            participant, label = rel_parts[0], rel_parts[1].upper()
    elif len(rel_parts) == 2:
        label = rel_parts[0].upper()
        stem_parts = image_path.stem.split("_")
        if len(stem_parts) >= 3:
            participant = f"group_{'_'.join(stem_parts[2:]).lower()}"
        elif len(stem_parts) == 2 and stem_parts[1].isdigit():
            participant = "group_base"
        else:
            match = _PARTICIPANT_PATTERN.search(image_path.stem)
            participant = match.group(1).lower() if match else "unknown"
    else:
        raise ValueError(f"Cannot infer class label from path: {image_path}")
    return participant, label


def resolve_input_dir(input_dir: Path, use_kaggle: bool = False) -> Path:
    """Return local image root or download the Kaggle BISINDO dataset via kagglehub."""
    if not use_kaggle and input_dir.exists():
        has_images = any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in input_dir.rglob("*")
        )
        if has_images:
            return input_dir

    if not use_kaggle and input_dir != RAW_DATA_DIR:
        raise FileNotFoundError(f"Input directory does not exist or contains no images: {input_dir}")

    import kagglehub

    downloaded = Path(kagglehub.dataset_download(KAGGLE_DATASET_ID))
    for candidate in (
        downloaded / "bisindo" / "images",
        downloaded / "images",
        downloaded / "bisindo",
        downloaded,
    ):
        if candidate.exists():
            return candidate
    return downloaded


def build_landmark_dataset(
    input_dir: Path,
    output_csv: Path,
    audit_json: Path,
    workers: int | None = None,
) -> dict:
    """Extract normalized 129-D hand landmarks from all images under input_dir."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    image_paths = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No image files found in {input_dir}")

    num_workers = workers if workers is not None else min(6, max(1, os.cpu_count() or 1))
    tasks = [(str(p), str(input_dir)) for p in image_paths]

    rows: list[dict] = []
    failed_files: list[str] = []
    label_counts: Counter[str] = Counter()
    participant_counts: Counter[str] = Counter()
    source_kind_counts: Counter[str] = Counter()

    with ProcessPoolExecutor(max_workers=num_workers, initializer=_init_worker) as pool:
        for idx, (status, row, err) in enumerate(pool.map(_process_single_image, tasks, chunksize=32), 1):
            if idx % 1000 == 0 or idx == len(tasks):
                print(f"Processed {idx}/{len(tasks)} images...", flush=True)
            if status == "ok" and row is not None:
                rows.append(row)
                label_counts[row["label"]] += 1
                participant_counts[row["participant"]] += 1
                source_kind_counts[row["source_kind"]] += 1
            elif err is not None:
                failed_files.append(err)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    audit_json.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)

    total = len(image_paths)
    detected = len(rows)
    audit = {
        "input_dir": str(input_dir),
        "total_images": total,
        "detected_images": detected,
        "failed_images": len(failed_files),
        "detection_rate": round(detected / total, 4) if total else 0.0,
        "num_classes": len(label_counts),
        "num_participants": len(participant_counts),
        "per_label_counts": dict(sorted(label_counts.items())),
        "per_participant_counts": dict(sorted(participant_counts.items())),
        "per_source_kind_counts": dict(sorted(source_kind_counts.items())),
        "failed_files_sample": failed_files[:50],
    }
    audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BISINDO hand-landmark CSV dataset.")
    parser.add_argument("--input-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_DATASET_CSV)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--kaggle",
        action="store_true",
        help="Download/load the Kaggle BISINDO dataset via kagglehub.",
    )
    args = parser.parse_args()

    resolved_dir = resolve_input_dir(args.input_dir, use_kaggle=args.kaggle)
    audit = build_landmark_dataset(resolved_dir, args.output_csv, args.audit_json, args.workers)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
