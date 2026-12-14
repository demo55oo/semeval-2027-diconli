"""Fixed experiment settings.

These values are the training recipe. They are not selected by scanning the
official development scores. Development numbers are reported after training.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_COMMIT = "2c3e909bfa263a583976d30e2f3fcfc43fedff20"
OFFICIAL_DIR = ROOT / "third_party" / "SemEval-2027-Task-2-DiCo-NLI"
DATA_DIR = OFFICIAL_DIR / "final_data"
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = Path(os.environ.get("DICONLI_CHECKPOINT_DIR", RESULTS_DIR / "checkpoints"))
LOCAL_MODEL_DIR = ROOT / "pretrained" / "bert_uncased_L-4_H-256_A-4"
HF_MODEL_ID = "google/bert_uncased_L-4_H-256_A-4"

LABELS: tuple[str, ...] = (
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
)
REVERSIBLE_LABELS: tuple[str, ...] = LABELS[:3]
REVERSE_LABEL = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}
# Position k in the forward label space reads the reverse-example logit at this index.
REVERSE_INDEX: tuple[int, ...] = (0, 2, 1, 3)

EXPECTED_ROWS = {
    (1, "train"): 3042,
    (1, "dev"): 660,
    (2, "train"): 3042,
    (2, "dev"): 660,
    (3, "train"): 3042,
    (3, "dev"): 660,
    (4, "train"): 18252,
    (4, "dev"): 3960,
}

PRIMARY_TRACK = 1
LEXICAL_TRACKS = (1, 2, 3, 4)
NEURAL_SEEDS = (42, 43, 44)
EPOCHS = 8
BATCH_SIZE = 32
PREDICT_BATCH_SIZE = 64
MAX_LENGTH = 64
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
CONSISTENCY_LAMBDA = 0.5
GRAD_CLIP = 1.0
TFIDF_SEED = 42

# Precommitted main system. Ablations are reported beside it and do not replace it.
PRIMARY_SYSTEM = "encoder_consistency_decode"

SYSTEM_NOTES = {
    "majority": "Most frequent training label. Exact ties break toward the earlier official label.",
    "length_direction": "Longer text1 is FORWARD_ENTAILMENT, shorter text1 is BACKWARD_ENTAILMENT, equal character length is EQUIVALENCE. Uses no training labels.",
    "tfidf_concat": "Word and character TF-IDF of the two phrases joined into one string, then logistic regression.",
    "tfidf_directional": "Separate TF-IDF vectors for each phrase, plus overlap and length features, then logistic regression.",
    "encoder_ce": "Fine-tuned 4-layer uncased BERT cross-encoder with cross-entropy only.",
    "encoder_consistency": "Same cross-encoder recipe as encoder_ce, plus a symmetric KL penalty that ties a pair to its reversed order.",
    "encoder_consistency_decode": "encoder_consistency logits after agreement decoding. The two directions are averaged in one label space, then the partner receives the reversed label.",
    "encoder_consistency_decode_forced": "Same agreement decoding, with NEGATIVE_OTHER masked out so every linked pair receives a reversible label.",
}
