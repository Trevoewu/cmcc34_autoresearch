"""
Baseline experiment file for Kaggle intent classification.

Agents are expected to modify this file only. The fixed data loading,
tokenization, validation, and submission rules live in prepare.py.

Baseline paper source:
  - BERT, NAACL 2019
  - MacBERT, Findings of EMNLP 2020
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from prepare import (
    BASE_MODEL,
    MAX_SEQ_LEN,
    OUTPUT_DIR,
    TEXT_COL,
    build_label_maps,
    evaluate_accuracy,
    get_device,
    load_tokenizer,
    make_dataloader,
    save_label_maps,
    set_seed,
    validate_data,
    write_submission,
)

# ---------------------------------------------------------------------------
# Experiment knobs. Agents can edit these.
# ---------------------------------------------------------------------------

MODEL_NAME = BASE_MODEL
RUN_NAME = "macbert_baseline"
TEXT_COLUMN = "word_mf2"
MAX_LENGTH = MAX_SEQ_LEN
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
LABEL_SMOOTHING = 0.05
PATIENCE = 5
SEED = 42


def train_one_epoch(model, dataloader, optimizer, scheduler, loss_fn, device) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    progress = tqdm(dataloader, desc="train", leave=False)
    for batch in progress:
        labels = batch.pop("labels").to(device)
        batch.pop("ids", None)
        model_inputs = {k: v.to(device) for k, v in batch.items()}
        logits = model(**model_inputs).logits
        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * labels.size(0)
        total_examples += labels.size(0)
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(total_examples, 1)


def main() -> None:
    t0 = time.time()
    set_seed(SEED)
    validate_data()

    run_dir = OUTPUT_DIR / RUN_NAME
    best_dir = run_dir / "best_model"
    run_dir.mkdir(parents=True, exist_ok=True)

    label_maps = build_label_maps()
    tokenizer = load_tokenizer(MODEL_NAME)
    train_loader = make_dataloader(
        "train",
        tokenizer,
        BATCH_SIZE,
        label_maps,
        text_col=TEXT_COLUMN,
        max_length=MAX_LENGTH,
        shuffle=True,
    )
    dev_loader = make_dataloader(
        "dev",
        tokenizer,
        BATCH_SIZE,
        label_maps,
        text_col=TEXT_COLUMN,
        max_length=MAX_LENGTH,
        shuffle=False,
    )

    device = get_device()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_maps.label_ids),
        ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, len(train_loader) * EPOCHS)
    warmup_steps = math.ceil(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_accuracy = -1.0
    best_epoch = 0
    bad_epochs = 0
    print(f"device={device} model={MODEL_NAME} labels={len(label_maps.label_ids)}")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        dev_accuracy = evaluate_accuracy(model, dev_loader, device)
        print(f"epoch={epoch:02d} train_loss={train_loss:.6f} dev_accuracy={dev_accuracy:.6f}")

        if dev_accuracy > best_accuracy:
            best_accuracy = dev_accuracy
            best_epoch = epoch
            bad_epochs = 0
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            save_label_maps(label_maps, best_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"early_stopping epoch={epoch} best_epoch={best_epoch}")
                break

    # Leave a ready-to-submit CSV for the best checkpoint.
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    submission_path = write_submission(
        model,
        tokenizer,
        output_path=run_dir / "submission.csv",
        label_maps=label_maps,
        batch_size=BATCH_SIZE,
        text_col=TEXT_COLUMN,
        max_length=MAX_LENGTH,
        device=device,
    )

    elapsed = time.time() - t0
    print("---")
    print(f"dev_accuracy:     {best_accuracy:.6f}")
    print(f"best_epoch:       {best_epoch}")
    print(f"training_seconds: {elapsed:.1f}")
    print(f"checkpoint:       {best_dir}")
    print(f"submission:       {submission_path}")


if __name__ == "__main__":
    main()
