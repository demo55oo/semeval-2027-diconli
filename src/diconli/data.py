"""Load the public DiCo-NLI CSV files.

Training is allowed to see labels only for the official train split.
Development labels are for scoring and error analysis after predictions exist.
Test labels are refused.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, EXPECTED_ROWS, LABELS, OFFICIAL_COMMIT, ROOT

ALLOWED_SPLITS = ("train", "dev")
TEXT_COLUMNS = ("instance_id", "pair_id", "text1_lang", "text2_lang", "text1", "text2")


def participant_path(split: str, track: int) -> Path:
    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Refusing split {split!r}. Use train to fit and dev to score. "
            "Test labels must not be read."
        )
    return DATA_DIR / split / f"dico_nli_{split}_track{track}_participant_labeled.csv"


def reference_path(split: str, track: int) -> Path:
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Refusing split {split!r}.")
    return DATA_DIR / split / f"dico_nli_{split}_track{track}_reference.csv"


def load_split(split: str, track: int) -> pd.DataFrame:
    """Return one official split with string columns and a stable row order."""

    path = participant_path(split, track)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    _reject_test_labels(path, frame)
    missing = [column for column in (*TEXT_COLUMNS, "label") if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    frame = frame.copy()
    frame["label"] = frame["label"].str.strip()
    unknown = sorted(set(frame["label"]) - set(LABELS))
    if unknown:
        raise ValueError(f"{path} has labels outside the official set: {unknown}")
    expected = EXPECTED_ROWS[(track, split)]
    if len(frame) != expected:
        raise ValueError(f"{path} has {len(frame)} rows; the task release has {expected}.")
    return frame.reset_index(drop=True)


def assert_no_pair_leakage(train: pd.DataFrame, dev: pd.DataFrame) -> None:
    overlap = set(train["pair_id"]) & set(dev["pair_id"])
    if overlap:
        sample = ", ".join(sorted(overlap)[:5])
        raise RuntimeError(f"Train and dev share source pair ids ({sample}). Aborting.")


def reverse_index(frame: pd.DataFrame) -> np.ndarray:
    """Row of the swapped phrase pair inside the same source pair, or -1."""

    buckets: dict[tuple[str, str, str], list[int]] = {}
    pair_ids = frame["pair_id"].tolist()
    text1 = frame["text1"].tolist()
    text2 = frame["text2"].tolist()
    for index, (pair_id, left, right) in enumerate(zip(pair_ids, text1, text2)):
        buckets.setdefault((pair_id, left, right), []).append(index)

    partner = np.full(len(frame), -1, dtype=np.int64)
    used: set[int] = set()
    for index, (pair_id, left, right) in enumerate(zip(pair_ids, text1, text2)):
        if index in used:
            continue
        for candidate in buckets.get((pair_id, right, left), []):
            if candidate == index or candidate in used:
                continue
            partner[index] = candidate
            partner[candidate] = index
            used.add(index)
            used.add(candidate)
            break
    return partner


def verify_checkout() -> None:
    pin_path = ROOT / "third_party" / "PINNED_COMMIT.txt"
    if not pin_path.exists():
        raise FileNotFoundError(f"Missing {pin_path}")
    pin = pin_path.read_text(encoding="utf-8").strip()
    if pin != OFFICIAL_COMMIT:
        raise RuntimeError(f"Pinned commit is {pin}, expected {OFFICIAL_COMMIT}")
    scorer = DATA_DIR.parent / "evaluation_functions" / "__main__.py"
    if not scorer.exists():
        raise FileNotFoundError(f"Official scorer is missing at {scorer}")
    for track in (1, 2, 3, 4):
        for split in ALLOWED_SPLITS:
            if not participant_path(split, track).exists():
                raise FileNotFoundError(participant_path(split, track))
            if not reference_path(split, track).exists():
                raise FileNotFoundError(reference_path(split, track))


def limit_source_pairs(frame: pd.DataFrame, n_pairs: int, seed: int) -> pd.DataFrame:
    """Keep both directions of a random subset of source pairs."""

    pair_ids = frame["pair_id"].drop_duplicates().tolist()
    if n_pairs >= len(pair_ids):
        return frame.reset_index(drop=True)
    generator = np.random.default_rng(seed)
    chosen = set(generator.choice(pair_ids, size=n_pairs, replace=False).tolist())
    subset = frame[frame["pair_id"].isin(chosen)]
    return subset.reset_index(drop=True)


def _reject_test_labels(path: Path, frame: pd.DataFrame) -> None:
    name = path.as_posix().lower()
    if "/test" in f"/{name}" or name.endswith("_test.csv"):
        if "label" in frame.columns:
            raise RuntimeError(f"Refusing to read labels from a test file: {path}")
