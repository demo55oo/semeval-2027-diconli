"""Cross-encoder fine-tuning with an optional directional consistency penalty.

The encoder is a 4-layer uncased BERT (Turc et al., Well-Read Students Learn
Better). Each ordered phrase pair is one sequence-pair input, so token-type
ids keep the two phrases distinct.

The consistency term is a symmetric KL between the predicted distribution of
(text1, text2) and the label-reversed distribution of (text2, text1). It does
not use development labels. Both directions are already separate training rows;
the penalty couples those two views inside one update.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    BATCH_SIZE,
    CONSISTENCY_LAMBDA,
    EPOCHS,
    GRAD_CLIP,
    HF_MODEL_ID,
    LABELS,
    LEARNING_RATE,
    LOCAL_MODEL_DIR,
    MAX_LENGTH,
    PREDICT_BATCH_SIZE,
    REVERSE_INDEX,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")


def resolve_model_source() -> str:
    if (LOCAL_MODEL_DIR / "config.json").exists():
        return str(LOCAL_MODEL_DIR)
    return HF_MODEL_ID


def snapshot_pretrained() -> Path:
    """Download the public BERT-mini checkpoint into the repository."""

    if (LOCAL_MODEL_DIR / "config.json").exists() and _has_weights(LOCAL_MODEL_DIR):
        return LOCAL_MODEL_DIR
    from huggingface_hub import snapshot_download

    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=HF_MODEL_ID,
        local_dir=str(LOCAL_MODEL_DIR),
        allow_patterns=[
            "config.json",
            "vocab.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "pytorch_model.bin",
            "model.safetensors",
        ],
    )
    if not _has_weights(LOCAL_MODEL_DIR):
        raise FileNotFoundError(f"No weights downloaded into {LOCAL_MODEL_DIR}")
    return LOCAL_MODEL_DIR


def train_encoder(
    train: pd.DataFrame,
    *,
    seed: int,
    consistency: bool,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    checkpoint_path: Path | None = None,
) -> dict:
    """Fine-tune on the official training split and return the in-memory model."""

    torch = _torch()
    tokenizer, model = _load_model(torch)
    _set_seed(torch, seed)
    device = torch.device("cpu")
    model.to(device)
    model.train()

    labels = np.asarray([LABELS.index(label) for label in train["label"].tolist()], dtype=np.int64)
    class_weights = _balanced_weights(labels)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(_param_groups(model), lr=LEARNING_RATE)
    texts1 = train["text1"].tolist()
    texts2 = train["text2"].tolist()
    steps_per_epoch = math.ceil(len(train) / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(WARMUP_RATIO * total_steps))

    history: list[dict] = []
    global_step = 0
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch * 1009).permutation(len(train))
        ce_total = 0.0
        kl_total = 0.0
        loss_total = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            left = [texts1[int(index)] for index in batch]
            right = [texts2[int(index)] for index in batch]
            target = torch.tensor(labels[batch], dtype=torch.long, device=device)
            learning_rate = _learning_rate(global_step, total_steps, warmup_steps)
            _set_learning_rate(optimizer, learning_rate)
            if consistency:
                logits, logits_swap = _forward_pair_and_swap(
                    model, tokenizer, left, right, device, torch
                )
                ce_loss = criterion(logits, target)
                kl_loss = _symmetric_kl(torch, logits, _align_torch(torch, logits_swap))
                loss = ce_loss + CONSISTENCY_LAMBDA * kl_loss
                kl_value = float(kl_loss.item())
            else:
                logits = _forward_logits(model, tokenizer, left, right, device, torch)
                ce_loss = criterion(logits, target)
                loss = ce_loss
                kl_value = 0.0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            batch_n = len(batch)
            ce_total += float(ce_loss.item()) * batch_n
            kl_total += kl_value * batch_n
            loss_total += float(loss.item()) * batch_n
            seen += batch_n
            global_step += 1
        row = {
            "epoch": epoch + 1,
            "train_loss": loss_total / seen,
            "train_ce": ce_total / seen,
            "train_kl": kl_total / seen,
        }
        history.append(row)
        print(
            f"seed={seed} consistency={consistency} epoch={row['epoch']}/{epochs} "
            f"loss={row['train_loss']:.4f} ce={row['train_ce']:.4f} kl={row['train_kl']:.4f}",
            flush=True,
        )

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_source": resolve_model_source(),
                "seed": seed,
                "consistency": consistency,
                "labels": list(LABELS),
                "max_length": MAX_LENGTH,
                "history": history,
            },
            checkpoint_path,
        )
    model.eval()
    return {"model": model, "tokenizer": tokenizer, "torch": torch, "history": history}


def predict_logits(bundle: dict, frame: pd.DataFrame, batch_size: int = PREDICT_BATCH_SIZE) -> np.ndarray:
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    torch = bundle["torch"]
    device = torch.device("cpu")
    model.eval()
    texts1 = frame["text1"].tolist()
    texts2 = frame["text2"].tolist()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            end = start + batch_size
            logits = _forward_logits(
                model, tokenizer, texts1[start:end], texts2[start:end], device, torch
            )
            chunks.append(logits.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def class_index_labels(indices: np.ndarray) -> list[str]:
    return [LABELS[int(index)] for index in indices.tolist()]


def _load_model(torch):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = resolve_model_source()
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id={label: index for index, label in enumerate(LABELS)},
        ignore_mismatched_sizes=True,
    )
    return tokenizer, model


def _forward_logits(model, tokenizer, left, right, device, torch):
    encoded = tokenizer(
        left,
        right,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    return model(**encoded).logits


def _forward_pair_and_swap(model, tokenizer, left, right, device, torch):
    logits = _forward_logits(model, tokenizer, left + right, right + left, device, torch)
    half = len(left)
    return logits[:half], logits[half:]


def _align_torch(torch, logits):
    index = torch.tensor(REVERSE_INDEX, device=logits.device)
    return logits.index_select(dim=-1, index=index)


def _symmetric_kl(torch, logits_forward, logits_reverse_aligned):
    log_p = torch.log_softmax(logits_forward, dim=-1)
    log_q = torch.log_softmax(logits_reverse_aligned, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    kl_pq = torch.sum(p * (log_p - log_q), dim=-1)
    kl_qp = torch.sum(q * (log_q - log_p), dim=-1)
    return torch.mean(0.5 * (kl_pq + kl_qp))


def _balanced_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=len(LABELS)).astype(np.float64)
    return counts.sum() / (len(LABELS) * np.maximum(counts, 1.0))


def _param_groups(model):
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("bias") or "LayerNorm.weight" in name or "layer_norm.weight" in name:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _learning_rate(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return LEARNING_RATE * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return LEARNING_RATE
    progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
    return LEARNING_RATE * max(0.0, 1.0 - progress)


def _set_learning_rate(optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def _set_seed(torch, seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _torch():
    import torch

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    return torch


def _has_weights(path: Path) -> bool:
    return (path / "pytorch_model.bin").exists() or (path / "model.safetensors").exists()
