"""Integrity checks for committed processed BISINDO landmark artifacts."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter

from src.config import DEFAULT_AUDIT_JSON, DEFAULT_DATASET_CSV, FEATURE_COLUMNS, LABELS


def test_processed_dataset_matches_extraction_audit() -> None:
    assert DEFAULT_DATASET_CSV.exists(), f"Missing dataset CSV: {DEFAULT_DATASET_CSV}"
    assert DEFAULT_AUDIT_JSON.exists(), f"Missing audit JSON: {DEFAULT_AUDIT_JSON}"

    audit = json.loads(DEFAULT_AUDIT_JSON.read_text(encoding="utf-8"))
    expected_columns = ["participant", "label", "source_kind", "filename", "num_hands", *FEATURE_COLUMNS]

    label_counts: Counter[str] = Counter()
    participant_counts: Counter[str] = Counter()
    source_kind_counts: Counter[str] = Counter()
    row_count = 0

    with DEFAULT_DATASET_CSV.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == expected_columns

        for row in reader:
            row_count += 1
            label_counts[row["label"]] += 1
            participant_counts[row["participant"]] += 1
            source_kind_counts[row["source_kind"]] += 1
            assert row["num_hands"] in {"1", "2"}
            for col in FEATURE_COLUMNS:
                val = float(row[col])
                assert math.isfinite(val)

    assert row_count == audit["detected_images"]
    assert audit["num_classes"] == len(LABELS)
    assert set(label_counts.keys()) == set(LABELS)
    assert dict(sorted(label_counts.items())) == audit["per_label_counts"]
    assert dict(sorted(participant_counts.items())) == audit["per_participant_counts"]
    assert dict(sorted(source_kind_counts.items())) == audit["per_source_kind_counts"]
