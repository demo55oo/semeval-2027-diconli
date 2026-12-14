"""Development-set error analysis for one saved prediction file.

Gold labels are used only here, after predictions have been written, and only
on the public development split.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import LABELS, REVERSE_LABEL, REVERSIBLE_LABELS
from .data import load_split, reference_path


def write_error_analysis(track: int, predictions: Path, scores_path: Path, output_path: Path) -> dict:
    dev = load_split("dev", track)
    predicted = pd.read_csv(predictions, dtype=str, keep_default_na=False)
    if list(predicted.columns) != ["instance_id", "label"]:
        raise ValueError(f"{predictions} must contain only instance_id and label")
    merged = dev.merge(predicted, on="instance_id", suffixes=("_gold", "_pred"))
    if len(merged) != len(dev):
        raise RuntimeError("Predictions do not cover the development split.")
    reference = pd.read_csv(reference_path("dev", track), dtype=str, keep_default_na=False)
    by_id = merged.set_index("instance_id", drop=False)
    pairs = _reversible_pairs(reference)
    buckets = _classify_pairs(pairs, by_id)
    counted = sum(len(rows) for rows in buckets.values())
    if counted != len(pairs):
        raise RuntimeError(f"Classified {counted} pairs but found {len(pairs)}.")
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    diagnostics = _length_diagnostics(dev)
    examples = {name: _pick_examples(rows, by_id) for name, rows in buckets.items()}
    payload = {
        "track": track,
        "predictions": str(predictions.as_posix()),
        "counts": {name: len(rows) for name, rows in buckets.items()},
        "reversible_pairs": len(pairs),
        "per_label": scores["classification"]["per_label"],
        "confusion_matrix": scores["classification"]["confusion_matrix"],
        "length_diagnostics": diagnostics,
        "examples": examples,
    }
    output_path.write_text(_render(payload), encoding="utf-8")
    output_path.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def _reversible_pairs(reference: pd.DataFrame) -> list[tuple[str, str]]:
    seen: set[frozenset[str]] = set()
    pairs: list[tuple[str, str]] = []
    for row in reference.itertuples(index=False):
        partner = getattr(row, "reverse_pair_id")
        if not partner:
            continue
        key = frozenset((row.instance_id, partner))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((row.instance_id, partner))
    return pairs


def _classify_pairs(pairs: list[tuple[str, str]], by_id: pd.DataFrame) -> dict[str, list[dict]]:
    buckets = {
        "hard_correct": [],
        "consistent_wrong": [],
        "swapped_direction": [],
        "same_direction_both_ways": [],
        "false_other": [],
        "other_inconsistent": [],
    }
    for left_id, right_id in pairs:
        left = by_id.loc[left_id]
        right = by_id.loc[right_id]
        gold_left = left["label_gold"]
        gold_right = right["label_gold"]
        pred_left = left["label_pred"]
        pred_right = right["label_pred"]
        record = {
            "left_id": left_id,
            "right_id": right_id,
            "gold_left": gold_left,
            "gold_right": gold_right,
            "pred_left": pred_left,
            "pred_right": pred_right,
        }
        hard = pred_left == gold_left and pred_right == gold_right
        soft = pred_left in REVERSIBLE_LABELS and pred_right == REVERSE_LABEL[pred_left]
        swapped = pred_left == REVERSE_LABEL.get(gold_left) and pred_right == REVERSE_LABEL.get(gold_right)
        same_direction = pred_left == pred_right and pred_left in {
            "FORWARD_ENTAILMENT",
            "BACKWARD_ENTAILMENT",
        }
        if hard:
            buckets["hard_correct"].append(record)
        elif pred_left == "NEGATIVE_OTHER" or pred_right == "NEGATIVE_OTHER":
            buckets["false_other"].append(record)
        elif soft and swapped and gold_left != "EQUIVALENCE":
            buckets["swapped_direction"].append(record)
        elif soft:
            buckets["consistent_wrong"].append(record)
        elif same_direction:
            buckets["same_direction_both_ways"].append(record)
        else:
            buckets["other_inconsistent"].append(record)
    return buckets


def _pick_examples(rows: list[dict], by_id: pd.DataFrame, limit: int = 3) -> list[dict]:
    decorated = []
    for row in rows:
        left = by_id.loc[row["left_id"]]
        right = by_id.loc[row["right_id"]]
        item = {
            **row,
            "text1": left["text1"],
            "text2": left["text2"],
            "partner_text1": right["text1"],
            "partner_text2": right["text2"],
        }
        decorated.append(item)
    decorated.sort(key=lambda item: (len(item["text1"]) + len(item["text2"]), item["left_id"]))
    return decorated[:limit]


def _length_diagnostics(dev: pd.DataFrame) -> dict:
    grouped: dict[str, list[int]] = {label: [] for label in LABELS}
    for row in dev.itertuples(index=False):
        grouped[row.label].append(len(row.text1) - len(row.text2))
    summary = {}
    for label, deltas in grouped.items():
        if not deltas:
            continue
        positive = sum(delta > 0 for delta in deltas)
        summary[label] = {
            "n": len(deltas),
            "mean_len_text1_minus_text2": sum(deltas) / len(deltas),
            "fraction_text1_longer": positive / len(deltas),
        }
    return summary


def _render(payload: dict) -> str:
    lines = [
        f"# Track {payload['track']} development error analysis",
        "",
        f"Predictions: `{payload['predictions']}`",
        "",
        "## Pair outcomes",
        "",
        f"Reversible development pairs: {payload['reversible_pairs']}",
        "",
        "| Outcome | Pairs |",
        "| --- | ---: |",
    ]
    for name, count in payload["counts"].items():
        lines.append(f"| {name} | {count} |")
    lines.extend(["", "## Per-label F1", "", "| Label | Precision | Recall | F1 | Support |", "| --- | ---: | ---: | ---: | ---: |"])
    for label in LABELS:
        stats = payload["per_label"][label]
        lines.append(
            f"| {label} | {stats['precision']:.4f} | {stats['recall']:.4f} | "
            f"{stats['f1']:.4f} | {stats['support']} |"
        )
    lines.extend(["", "## Confusion matrix", "", "Rows are gold labels and columns are predictions.", ""])
    header = "| gold \\\\ pred | " + " | ".join(LABELS) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join(["---:"] * len(LABELS)) + " |")
    for gold in LABELS:
        cells = " | ".join(str(payload["confusion_matrix"][gold][pred]) for pred in LABELS)
        lines.append(f"| {gold} | {cells} |")
    lines.extend(["", "## Length cue on the development split", ""])
    lines.append("| Label | n | Mean len(text1)-len(text2) | Fraction text1 longer |")
    lines.append("| --- | ---: | ---: | ---: |")
    for label, stats in payload["length_diagnostics"].items():
        lines.append(
            f"| {label} | {stats['n']} | {stats['mean_len_text1_minus_text2']:.2f} | "
            f"{stats['fraction_text1_longer']:.3f} |"
        )
    lines.extend(["", "## Examples", ""])
    for name, examples in payload["examples"].items():
        if name == "hard_correct" or not examples:
            continue
        lines.append(f"### {name}")
        lines.append("")
        for example in examples:
            lines.append(
                f"- `{example['text1']}` → `{example['text2']}`: "
                f"gold {example['gold_left']}, predicted {example['pred_left']}; "
                f"reverse gold {example['gold_right']}, predicted {example['pred_right']}."
            )
        lines.append("")
    lines.append(
        "Hard-correct pairs are counted above and omitted from the example list so the "
        "discussion stays on failures."
    )
    lines.append("")
    return "\n".join(lines)
