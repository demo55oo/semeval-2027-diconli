"""Call the organizers' scorer without modifying it."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .config import OFFICIAL_DIR
from .data import reference_path


def write_predictions(path: Path, instance_ids: list[str], labels: list[str]) -> None:
    if len(instance_ids) != len(labels):
        raise ValueError("instance ids and labels have different lengths")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["instance_id", "label"],
            lineterminator="\n",
        )
        writer.writeheader()
        for instance_id, label in zip(instance_ids, labels):
            writer.writerow({"instance_id": instance_id, "label": label})


def score_prediction_file(track: int, split: str, predictions: Path, output_dir: Path) -> dict:
    """Run ``python -m evaluation_functions`` and return the official JSON report."""

    gold = reference_path(split, track)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(OFFICIAL_DIR) if not previous else str(OFFICIAL_DIR) + os.pathsep + previous
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation_functions",
            "--gold",
            str(gold),
            "--predictions",
            str(predictions),
            "--output-dir",
            str(output_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Official scorer failed.\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    report = json.loads((output_dir / "scores.json").read_text(encoding="utf-8"))
    compact = {
        "weighted_f1": report["weighted_f1"],
        "soft_cons": report["soft_cons"],
        "hard_cons": report["hard_cons"],
        "accuracy": report["classification"]["accuracy"],
        "macro_f1": report["classification"]["macro_f1"],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(compact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def score_labels(
    track: int,
    split: str,
    instance_ids: list[str],
    labels: list[str],
    output_dir: Path,
) -> dict:
    prediction_name = "dev_predictions.csv" if split == "dev" else f"{split}_predictions.csv"
    prediction_path = output_dir / prediction_name
    write_predictions(prediction_path, instance_ids, labels)
    return score_prediction_file(track, split, prediction_path, output_dir)


def rescore_tree(results_dir: Path) -> list[str]:
    """Recompute official scores for every saved prediction file.

    Returns human-readable mismatches. An empty list means every committed
    score file matches a fresh scorer run.
    """

    mismatches: list[str] = []
    prediction_files = sorted(results_dir.rglob("*_predictions.csv"))
    if not prediction_files:
        raise FileNotFoundError(f"No prediction CSV files under {results_dir}")
    for predictions in prediction_files:
        track = _track_from_path(predictions)
        split = "dev" if predictions.name.startswith("dev_") else predictions.name.split("_", 1)[0]
        with tempfile.TemporaryDirectory() as temp_dir:
            report = score_prediction_file(track, split, predictions, Path(temp_dir))
        committed = predictions.parent / "scores.json"
        if not committed.exists():
            mismatches.append(f"{predictions}: missing scores.json")
            continue
        old = json.loads(committed.read_text(encoding="utf-8"))
        for key in ("weighted_f1", "soft_cons", "hard_cons"):
            if abs(float(old[key]) - float(report[key])) > 1e-12:
                mismatches.append(
                    f"{predictions}: {key} committed {old[key]} vs rescored {report[key]}"
                )
    return mismatches


def _track_from_path(path: Path) -> int:
    for part in path.parts:
        if part.startswith("track") and part[5:].isdigit():
            return int(part[5:])
    raise ValueError(f"Cannot find trackN in {path}")
