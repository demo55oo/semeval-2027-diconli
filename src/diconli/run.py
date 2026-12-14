"""Train, score, and write the Track 1 experiment report."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .analysis import write_error_analysis
from .baselines import (
    ConcatTfidfClassifier,
    DirectionalTfidfClassifier,
    majority_label,
    predict_length_direction,
    predict_majority,
)
from .config import (
    BATCH_SIZE,
    CONSISTENCY_LAMBDA,
    EPOCHS,
    HF_MODEL_ID,
    LEARNING_RATE,
    LEXICAL_TRACKS,
    MAX_LENGTH,
    NEURAL_SEEDS,
    PRIMARY_SYSTEM,
    PRIMARY_TRACK,
    RESULTS_DIR,
    SYSTEM_NOTES,
    WEIGHT_DECAY,
)
from .data import assert_no_pair_leakage, limit_source_pairs, load_split, verify_checkout
from .decode import decode_frame
from .modeling import class_index_labels, predict_logits, snapshot_pretrained, train_encoder
from .scoring import rescore_tree, score_labels

METRIC_KEYS = ("weighted_f1", "soft_cons", "hard_cons", "accuracy", "macro_f1")
LEXICAL_SYSTEMS = ("majority", "length_direction", "tfidf_concat", "tfidf_directional")
NEURAL_SYSTEMS = (
    "encoder_ce",
    "encoder_consistency",
    "encoder_consistency_decode",
    "encoder_consistency_decode_forced",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DiCo-NLI Track 1 experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download", help="Check that the pinned official files are present")
    subparsers.add_parser("verify", help="Check data, unit tests, and rescore saved predictions")
    subparsers.add_parser("rescore", help="Re-run the official scorer on saved predictions")
    subparsers.add_parser("demo", help="Print a few development predictions for the main system")
    run_parser = subparsers.add_parser("run", help="Fit baselines and the consistency encoder")
    run_parser.add_argument("--smoke", action="store_true", help="Tiny train subset, one epoch, one seed")
    run_parser.add_argument("--force", action="store_true", help="Retrain even if score files already exist")
    run_parser.add_argument("--skip-neural", action="store_true")
    run_parser.add_argument("--epochs", type=int, default=None)
    run_parser.add_argument("--seeds", default=None, help="Comma-separated seeds, for example 42,43,44")
    args = parser.parse_args(argv)

    if args.command == "download":
        verify_checkout()
        print(f"Official DiCo-NLI files are present at commit {config.OFFICIAL_COMMIT}.")
        return 0
    if args.command == "verify":
        return verify()
    if args.command == "rescore":
        return _print_rescore(RESULTS_DIR)
    if args.command == "demo":
        return demo()
    return run_experiment(args)


def verify() -> int:
    verify_checkout()
    print("Official data files and pinned commit: ok")
    suite = unittest.defaultTestLoader.discover(str(config.ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    prediction_files = list(RESULTS_DIR.rglob("*_predictions.csv"))
    if not prediction_files:
        print("No saved predictions yet. Run `python reproduce.py run` to create them.")
        return 0
    return _print_rescore(RESULTS_DIR)


def run_experiment(args) -> int:
    verify_checkout()
    results_root = RESULTS_DIR / "smoke" if args.smoke else RESULTS_DIR
    epochs = 1 if args.smoke else (args.epochs or EPOCHS)
    seeds = (42,) if args.smoke else _parse_seeds(args.seeds)
    min_df = 1 if args.smoke else 2
    tracks = (PRIMARY_TRACK,) if args.smoke else LEXICAL_TRACKS

    lexical_reports: dict[int, dict] = {}
    for track in tracks:
        train = load_split("train", track)
        dev = load_split("dev", track)
        assert_no_pair_leakage(train, dev)
        if args.smoke:
            train = limit_source_pairs(train, n_pairs=40, seed=42)
        lexical_reports[track] = _run_lexical(
            track, train, dev, results_root / f"track{track}", min_df=min_df, force=args.force or args.smoke
        )

    neural_report = None
    if not args.skip_neural:
        train = load_split("train", PRIMARY_TRACK)
        dev = load_split("dev", PRIMARY_TRACK)
        assert_no_pair_leakage(train, dev)
        if args.smoke:
            train = limit_source_pairs(train, n_pairs=40, seed=42)
        else:
            snapshot_pretrained()
        neural_report = _run_neural(
            train,
            dev,
            results_root / f"track{PRIMARY_TRACK}",
            seeds=seeds,
            epochs=epochs,
            force=args.force or args.smoke,
        )

    if args.smoke:
        print(f"Smoke run wrote {results_root}. These numbers are not the project result.")
        return 0

    summary = _build_summary(lexical_reports, neural_report, epochs, seeds)
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (results_root / "summary.md").write_text(_render_summary(summary), encoding="utf-8")
    if summary["primary_system"] in summary["systems"]:
        _write_primary_analysis(summary, results_root)
    print(_render_summary(summary))
    return 0


def _run_lexical(track: int, train, dev, track_dir: Path, *, min_df: int, force: bool) -> dict:
    systems = {}
    majority, counts = majority_label(train["label"].tolist())
    jobs = {
        "majority": lambda: predict_majority(majority, len(dev)),
        "length_direction": lambda: predict_length_direction(dev),
        "tfidf_concat": lambda: ConcatTfidfClassifier(min_df=min_df).fit(train).predict(dev),
        "tfidf_directional": lambda: DirectionalTfidfClassifier(min_df=min_df).fit(train).predict(dev),
    }
    for name in LEXICAL_SYSTEMS:
        output_dir = track_dir / name
        existing = output_dir / "metrics.json"
        if existing.exists() and not force:
            systems[name] = {"runs": [json.loads(existing.read_text(encoding="utf-8"))]}
            continue
        print(f"track {track}: fitting {name}", flush=True)
        labels = jobs[name]()
        report = score_labels(track, "dev", dev["instance_id"].tolist(), labels, output_dir)
        metrics = _compact(report)
        if name == "majority":
            (output_dir / "majority_counts.json").write_text(
                json.dumps({"label": majority, "counts": counts}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        systems[name] = {"runs": [metrics]}
        print(
            f"  weighted_f1={metrics['weighted_f1']:.4f} "
            f"soft_cons={metrics['soft_cons']:.4f} hard_cons={metrics['hard_cons']:.4f}",
            flush=True,
        )
    return systems


def _run_neural(train, dev, track_dir: Path, *, seeds: tuple[int, ...], epochs: int, force: bool) -> dict:
    systems = {name: {"runs": []} for name in NEURAL_SYSTEMS}
    for seed in seeds:
        ce_dir = track_dir / "encoder_ce" / f"seed{seed}"
        cons_dir = track_dir / "encoder_consistency" / f"seed{seed}"
        decode_dir = track_dir / "encoder_consistency_decode" / f"seed{seed}"
        forced_dir = track_dir / "encoder_consistency_decode_forced" / f"seed{seed}"
        if not (ce_dir / "metrics.json").exists() or force:
            print(f"training encoder_ce seed {seed}", flush=True)
            bundle = train_encoder(
                train,
                seed=seed,
                consistency=False,
                epochs=epochs,
                checkpoint_path=config.CHECKPOINT_DIR / f"encoder_ce_seed{seed}.pt",
            )
            _score_argmax(bundle, dev, ce_dir, seed)
            _write_history(ce_dir, bundle["history"], seed, consistency=False)
            del bundle
        if not (cons_dir / "dev_logits.npy").exists() or force:
            print(f"training encoder_consistency seed {seed}", flush=True)
            bundle = train_encoder(
                train,
                seed=seed,
                consistency=True,
                epochs=epochs,
                checkpoint_path=config.CHECKPOINT_DIR / f"encoder_consistency_seed{seed}.pt",
            )
            logits = predict_logits(bundle, dev)
            cons_dir.mkdir(parents=True, exist_ok=True)
            np.save(cons_dir / "dev_logits.npy", logits)
            _write_history(cons_dir, bundle["history"], seed, consistency=True)
            del bundle
        logits = np.load(cons_dir / "dev_logits.npy")
        if not (cons_dir / "metrics.json").exists() or force:
            _score_label_list(dev, class_index_labels(logits.argmax(axis=-1)), cons_dir, seed)
        if not (decode_dir / "metrics.json").exists() or force:
            decoded = decode_frame(logits, dev, allow_other=True)
            _score_label_list(dev, decoded, decode_dir, seed)
        if not (forced_dir / "metrics.json").exists() or force:
            forced = decode_frame(logits, dev, allow_other=False)
            _score_label_list(dev, forced, forced_dir, seed)
        for name, directory in (
            ("encoder_ce", ce_dir),
            ("encoder_consistency", cons_dir),
            ("encoder_consistency_decode", decode_dir),
            ("encoder_consistency_decode_forced", forced_dir),
        ):
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            metrics["seed"] = seed
            systems[name]["runs"].append(metrics)
            print(
                f"  {name} seed {seed}: weighted_f1={metrics['weighted_f1']:.4f} "
                f"soft_cons={metrics['soft_cons']:.4f} hard_cons={metrics['hard_cons']:.4f}",
                flush=True,
            )
    return systems


def _score_argmax(bundle, dev, output_dir: Path, seed: int) -> None:
    logits = predict_logits(bundle, dev)
    _score_label_list(dev, class_index_labels(logits.argmax(axis=-1)), output_dir, seed)


def _score_label_list(dev, labels: list[str], output_dir: Path, seed: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = score_labels(PRIMARY_TRACK, "dev", dev["instance_id"].tolist(), labels, output_dir)
    metrics = _compact(report)
    metrics["seed"] = seed
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_history(output_dir: Path, history: list[dict], seed: int, *, consistency: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "consistency": consistency, "history": history}
    (output_dir / "train_log.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_summary(lexical_reports: dict[int, dict], neural_report: dict | None, epochs: int, seeds: tuple[int, ...]) -> dict:
    track1 = {name: _aggregate(payload["runs"]) for name, payload in lexical_reports[PRIMARY_TRACK].items()}
    if neural_report is not None:
        for name, payload in neural_report.items():
            track1[name] = _aggregate(payload["runs"])
    other_tracks = {
        str(track): {name: _aggregate(payload["runs"]) for name, payload in systems.items()}
        for track, systems in lexical_reports.items()
        if track != PRIMARY_TRACK
    }
    ranked = sorted(track1.items(), key=lambda item: item[1]["mean"]["weighted_f1"], reverse=True)
    return {
        "task": "SemEval-2027 Task 2 DiCo-NLI",
        "track": PRIMARY_TRACK,
        "official_data_commit": config.OFFICIAL_COMMIT,
        "primary_system": PRIMARY_SYSTEM,
        "best_on_dev_weighted_f1": ranked[0][0],
        "recipe": {
            "model": HF_MODEL_ID,
            "epochs": epochs,
            "seeds": list(seeds),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_length": MAX_LENGTH,
            "consistency_lambda": CONSISTENCY_LAMBDA,
            "tfidf_seed": config.TFIDF_SEED,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scikit-learn": _package_version("scikit-learn"),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
        },
        "systems": track1,
        "lexical_other_tracks": other_tracks,
        "notes": SYSTEM_NOTES,
    }


def _aggregate(runs: list[dict]) -> dict:
    means = {}
    stds = {}
    for key in METRIC_KEYS:
        values = np.asarray([float(run[key]) for run in runs], dtype=np.float64)
        means[key] = float(values.mean())
        stds[key] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {"runs": runs, "mean": means, "std": stds}


def _render_summary(summary: dict) -> str:
    lines = [
        "# DiCo-NLI development results",
        "",
        f"Track {summary['track']}. Primary system: `{summary['primary_system']}`.",
        f"Best weighted F1 on this development run: `{summary['best_on_dev_weighted_f1']}`.",
        "That label is descriptive. Hyperparameters were fixed before these scores were read.",
        "",
        "| System | Weighted F1 | SoftCons | HardCons | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in list(LEXICAL_SYSTEMS) + list(NEURAL_SYSTEMS):
        if name not in summary["systems"]:
            continue
        mean = summary["systems"][name]["mean"]
        std = summary["systems"][name]["std"]
        lines.append(
            "| {name} | {f1} | {soft} | {hard} | {acc} |".format(
                name=name,
                f1=_fmt(mean["weighted_f1"], std["weighted_f1"]),
                soft=_fmt(mean["soft_cons"], std["soft_cons"]),
                hard=_fmt(mean["hard_cons"], std["hard_cons"]),
                acc=_fmt(mean["accuracy"], std["accuracy"]),
            )
        )
    if summary["lexical_other_tracks"]:
        lines.extend(["", "## Lexical systems on the other tracks", ""])
        lines.append("| Track | System | Weighted F1 | SoftCons | HardCons |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for track, systems in summary["lexical_other_tracks"].items():
            for name in LEXICAL_SYSTEMS:
                mean = systems[name]["mean"]
                lines.append(
                    f"| {track} | {name} | {mean['weighted_f1']:.4f} | "
                    f"{mean['soft_cons']:.4f} | {mean['hard_cons']:.4f} |"
                )
    lines.extend(["", "## What each system changes", ""])
    for name, note in SYSTEM_NOTES.items():
        if name in summary["systems"]:
            lines.append(f"- `{name}`: {note}")
    lines.append("")
    return "\n".join(lines)


def _write_primary_analysis(summary: dict, results_root: Path) -> None:
    seed = summary["recipe"]["seeds"][0]
    system = summary["primary_system"]
    if system in LEXICAL_SYSTEMS:
        directory = results_root / f"track{PRIMARY_TRACK}" / system
    else:
        directory = results_root / f"track{PRIMARY_TRACK}" / system / f"seed{seed}"
    write_error_analysis(
        PRIMARY_TRACK,
        directory / "dev_predictions.csv",
        directory / "scores.json",
        results_root / f"track{PRIMARY_TRACK}" / "error_analysis.md",
    )


def demo() -> int:
    summary_path = RESULTS_DIR / "summary.json"
    if not summary_path.exists():
        print("No results yet. Run `python reproduce.py run` first.")
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    seed = summary["recipe"]["seeds"][0]
    system = summary["primary_system"]
    directory = RESULTS_DIR / f"track{PRIMARY_TRACK}" / system / f"seed{seed}"
    predictions = pd.read_csv(directory / "dev_predictions.csv", dtype=str, keep_default_na=False)
    dev = load_split("dev", PRIMARY_TRACK)
    merged = dev.merge(predictions, on="instance_id", suffixes=("_gold", "_pred"))
    print(f"Primary system {system}, seed {seed}")
    mean = summary["systems"][system]["mean"]
    print(
        f"Development mean over seeds: weighted F1 {mean['weighted_f1']:.4f}, "
        f"SoftCons {mean['soft_cons']:.4f}, HardCons {mean['hard_cons']:.4f}"
    )
    shown = 0
    for row in merged.itertuples(index=False):
        mark = "ok" if row.label_gold == row.label_pred else "miss"
        if mark == "ok" and shown % 2 == 0:
            continue
        print(f"[{mark}] {row.text1!r} => {row.text2!r}")
        print(f"      gold {row.label_gold}  pred {row.label_pred}")
        shown += 1
        if shown >= 8:
            break
    return 0


def _print_rescore(results_dir: Path) -> int:
    mismatches = rescore_tree(results_dir)
    if mismatches:
        print("Rescore mismatches:")
        for line in mismatches:
            print(line)
        return 1
    print("Rescore matched every committed scores.json.")
    return 0


def _compact(report: dict) -> dict:
    return {
        "weighted_f1": report["weighted_f1"],
        "soft_cons": report["soft_cons"],
        "hard_cons": report["hard_cons"],
        "accuracy": report["classification"]["accuracy"],
        "macro_f1": report["classification"]["macro_f1"],
    }


def _fmt(mean: float, std: float) -> str:
    if std == 0:
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def _package_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def _parse_seeds(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return NEURAL_SEEDS
    return tuple(int(part) for part in raw.split(",") if part.strip())


if __name__ == "__main__":
    raise SystemExit(main())
