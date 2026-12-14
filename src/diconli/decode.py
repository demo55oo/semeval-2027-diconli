"""Label reversal and agreement decoding.

Decoding uses phrase text and source pair ids, both of which are model inputs.
It does not read gold labels or reverse_pair_id.
"""

from __future__ import annotations

import numpy as np

from .config import LABELS, REVERSE_INDEX, REVERSE_LABEL
from .data import reverse_index


def align_reverse_logits(logits: np.ndarray) -> np.ndarray:
    """Express P(label | swapped pair) in the original pair's label order."""

    return np.take(logits, REVERSE_INDEX, axis=-1)


def agreement_decode(
    logits: np.ndarray,
    partners: np.ndarray,
    *,
    allow_other: bool,
) -> list[str]:
    """Average each linked pair with its reverse, then write reversed labels.

    Unlinked rows keep an independent argmax. When ``allow_other`` is false,
    NEGATIVE_OTHER is masked so a linked pair must receive a reversible label.
    """

    if logits.ndim != 2 or logits.shape[1] != len(LABELS):
        raise ValueError(f"Expected logits with shape [n, {len(LABELS)}], got {logits.shape}")
    chosen = logits.argmax(axis=-1)
    labels = [LABELS[int(index)] for index in chosen]
    seen: set[int] = set()
    other_index = LABELS.index("NEGATIVE_OTHER")
    for left, right in enumerate(partners.tolist()):
        if right < 0 or left in seen or right in seen or right == left:
            continue
        averaged = 0.5 * (logits[left] + align_reverse_logits(logits[right]))
        if not allow_other:
            averaged = averaged.copy()
            averaged[other_index] = -1e9
        label_index = int(np.argmax(averaged))
        forward = LABELS[label_index]
        labels[left] = forward
        labels[right] = REVERSE_LABEL[forward]
        seen.add(left)
        seen.add(right)
    return labels


def decode_frame(logits: np.ndarray, frame, *, allow_other: bool) -> list[str]:
    return agreement_decode(logits, reverse_index(frame), allow_other=allow_other)
