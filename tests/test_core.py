"""Checks that do not train the encoder."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diconli.baselines import majority_label, predict_length_direction
from diconli.config import LABELS, REVERSE_LABEL
from diconli.data import assert_no_pair_leakage, load_split, participant_path, reverse_index
from diconli.decode import agreement_decode
from diconli.scoring import score_labels


class LabelTests(unittest.TestCase):
    def test_reverse_is_an_involution(self) -> None:
        for label in LABELS:
            self.assertEqual(REVERSE_LABEL[REVERSE_LABEL[label]], label)

    def test_majority_tie_follows_label_order(self) -> None:
        label, _counts = majority_label(["BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT"])
        self.assertEqual(label, "FORWARD_ENTAILMENT")

    def test_length_rule_flips_with_the_pair(self) -> None:
        frame = pd.DataFrame(
            {
                "text1": ["aa", "b"],
                "text2": ["b", "aa"],
            }
        )
        self.assertEqual(
            predict_length_direction(frame),
            ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"],
        )


class DecodeTests(unittest.TestCase):
    def test_agreement_repairs_two_forward_predictions(self) -> None:
        logits = np.array(
            [
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 5.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        labels = agreement_decode(logits, np.array([1, 0]), allow_other=True)
        self.assertEqual(labels[1], REVERSE_LABEL[labels[0]])
        self.assertIn(labels[0], {"FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"})

    def test_forced_decode_never_emits_other_on_a_linked_pair(self) -> None:
        logits = np.array(
            [
                [0.0, 0.0, 0.0, 5.0],
                [0.0, 0.0, 0.0, 5.0],
            ],
            dtype=np.float64,
        )
        labels = agreement_decode(logits, np.array([1, 0]), allow_other=False)
        self.assertNotIn("NEGATIVE_OTHER", labels)
        self.assertEqual(labels[1], REVERSE_LABEL[labels[0]])


class DataTests(unittest.TestCase):
    def test_public_split_sizes_and_no_leakage(self) -> None:
        train = load_split("train", 1)
        dev = load_split("dev", 1)
        self.assertEqual(len(train), 3042)
        self.assertEqual(len(dev), 660)
        assert_no_pair_leakage(train, dev)
        self.assertEqual(train["label"].value_counts().loc["FORWARD_ENTAILMENT"], 881)
        partners = reverse_index(dev)
        self.assertGreater(int(np.sum(partners >= 0)), 500)

    def test_test_split_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            participant_path("test", 1)

    def test_majority_dev_file_scores(self) -> None:
        train = load_split("train", 1)
        dev = load_split("dev", 1)
        label, _counts = majority_label(train["label"].tolist())
        labels = [label] * len(dev)
        with tempfile.TemporaryDirectory() as temp_dir:
            report = score_labels(1, "dev", dev["instance_id"].tolist(), labels, Path(temp_dir))
            header = (Path(temp_dir) / "dev_predictions.csv").read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(header, "instance_id,label")
        self.assertEqual(
            set(report),
            {"weighted_f1", "soft_cons", "hard_cons", "classification", "consistency"},
        )
        self.assertGreaterEqual(report["weighted_f1"], 0.0)
        self.assertLessEqual(report["weighted_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
