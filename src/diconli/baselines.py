"""Simple baselines for DiCo-NLI.

The concat TF-IDF model is the standard linear baseline. The directional model
changes one thing: each phrase keeps its own vector, and explicit overlap and
length features are added. The length rule uses no training labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .config import LABELS, TFIDF_SEED


def majority_label(train_labels: list[str]) -> tuple[str, dict[str, int]]:
    counts = {label: 0 for label in LABELS}
    for label in train_labels:
        if label not in counts:
            raise ValueError(f"Unexpected training label {label!r}")
        counts[label] += 1
    # Higher count wins. An exact tie keeps the label earlier in LABELS.
    chosen = max(LABELS, key=lambda label: (counts[label], -LABELS.index(label)))
    return chosen, counts


def predict_majority(label: str, n_rows: int) -> list[str]:
    return [label] * n_rows


def predict_length_direction(frame: pd.DataFrame) -> list[str]:
    labels: list[str] = []
    for left, right in zip(frame["text1"].tolist(), frame["text2"].tolist()):
        if len(left) > len(right):
            labels.append("FORWARD_ENTAILMENT")
        elif len(left) < len(right):
            labels.append("BACKWARD_ENTAILMENT")
        else:
            labels.append("EQUIVALENCE")
    return labels


class ConcatTfidfClassifier:
    """Bag-of-ngrams over the joined pair. Word order across the join is weak."""

    def __init__(self, seed: int = TFIDF_SEED, min_df: int = 2) -> None:
        self.seed = seed
        self.word = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=min_df,
            max_features=40000,
            sublinear_tf=True,
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            ngram_range=(3, 5),
            min_df=min_df,
            max_features=20000,
            sublinear_tf=True,
        )
        self.classifier = _logistic(seed)

    def fit(self, frame: pd.DataFrame) -> "ConcatTfidfClassifier":
        text = _join(frame)
        features = hstack(
            [self.word.fit_transform(text), self.char.fit_transform(text)]
        ).tocsr()
        self.classifier.fit(features, frame["label"].tolist())
        return self

    def predict(self, frame: pd.DataFrame) -> list[str]:
        text = _join(frame)
        features = hstack(
            [self.word.transform(text), self.char.transform(text)]
        ).tocsr()
        return self.classifier.predict(features).tolist()


class DirectionalTfidfClassifier:
    """Separate phrase vectors plus overlap and length features."""

    def __init__(self, seed: int = TFIDF_SEED, min_df: int = 2) -> None:
        self.seed = seed
        self.word = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=min_df,
            max_features=40000,
            sublinear_tf=True,
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            ngram_range=(3, 5),
            min_df=min_df,
            max_features=20000,
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()
        self.classifier = _logistic(seed)

    def fit(self, frame: pd.DataFrame) -> "DirectionalTfidfClassifier":
        corpus = frame["text1"].tolist() + frame["text2"].tolist()
        self.word.fit(corpus)
        self.char.fit(corpus)
        features = self._features(frame, fit_scaler=True)
        self.classifier.fit(features, frame["label"].tolist())
        return self

    def predict(self, frame: pd.DataFrame) -> list[str]:
        return self.classifier.predict(self._features(frame, fit_scaler=False)).tolist()

    def _features(self, frame: pd.DataFrame, *, fit_scaler: bool) -> csr_matrix:
        left = frame["text1"].tolist()
        right = frame["text2"].tolist()
        dense = _overlap_features(left, right)
        scaled = self.scaler.fit_transform(dense) if fit_scaler else self.scaler.transform(dense)
        return hstack(
            [
                self.word.transform(left),
                self.word.transform(right),
                self.char.transform(left),
                self.char.transform(right),
                csr_matrix(scaled),
            ]
        ).tocsr()


def _logistic(seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=seed,
    )


def _join(frame: pd.DataFrame) -> list[str]:
    return [f"{left} {right}" for left, right in zip(frame["text1"], frame["text2"])]


def _tokens(text: str) -> set[str]:
    return {token for token in text.lower().split() if token}


def _overlap_features(left_texts: list[str], right_texts: list[str]) -> np.ndarray:
    rows: list[list[float]] = []
    for left, right in zip(left_texts, right_texts):
        left_tokens = _tokens(left)
        right_tokens = _tokens(right)
        intersection = len(left_tokens & right_tokens)
        union = len(left_tokens | right_tokens)
        left_count = len(left_tokens)
        right_count = len(right_tokens)
        rows.append(
            [
                float(left_count),
                float(right_count),
                float(left_count - right_count),
                float(len(left)),
                float(len(right)),
                float(len(left) - len(right)),
                intersection / union if union else 0.0,
                intersection / left_count if left_count else 0.0,
                intersection / right_count if right_count else 0.0,
            ]
        )
    return np.asarray(rows, dtype=np.float64)
