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
    move_batch_to_device,
    save_label_maps,
    set_seed,
    validate_data,
    write_submission,
)

# ---------------------------------------------------------------------------
# Experiment knobs. Agents can edit these.
# ---------------------------------------------------------------------------

MODEL_NAME = BASE_MODEL
RUN_NAME = "ensemble5_bs4_wmf2"
TEXT_COLUMN = "word_mf2"
MAX_LENGTH = MAX_SEQ_LEN
BATCH_SIZE = 4
EPOCHS = 30
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
LABEL_SMOOTHING = 0.05
PATIENCE = 5
SEEDS = [13, 21, 42, 88, 100]
SEED = SEEDS[0]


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


def train_seed(seed: int, label_maps, tokenizer, device) -> tuple[float, Path]:
    set_seed(seed)

    train_loader = make_dataloader(
        "train", tokenizer, BATCH_SIZE, label_maps,
        text_col=TEXT_COLUMN, max_length=MAX_LENGTH, shuffle=True,
    )
    dev_loader = make_dataloader(
        "dev", tokenizer, BATCH_SIZE, label_maps,
        text_col=TEXT_COLUMN, max_length=MAX_LENGTH, shuffle=False,
    )

    seed_dir = OUTPUT_DIR / RUN_NAME / f"seed{seed}"
    best_dir = seed_dir / "best_model"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label_maps.label_ids), ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, len(train_loader) * EPOCHS)
    warmup_steps = math.ceil(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_accuracy = -1.0
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        dev_accuracy = evaluate_accuracy(model, dev_loader, device)
        print(f"seed={seed} epoch={epoch:02d} train_loss={train_loss:.6f} dev_accuracy={dev_accuracy:.6f}")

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
                print(f"seed={seed} early_stopping epoch={epoch} best_epoch={best_epoch}")
                break

    return best_accuracy, best_dir


def ensemble_submission(model_dirs: list[Path], tokenizer, label_maps, device, output_path: Path) -> Path:
    from prepare import make_dataloader, predict_indices
    from contextlib import nullcontext

    test_loader = make_dataloader(
        "test", tokenizer, BATCH_SIZE, label_maps,
        text_col=TEXT_COLUMN, max_length=MAX_LENGTH, shuffle=False,
    )

    all_logits = []
    all_ids = []

    with torch.no_grad():
        for batch in test_loader:
            model_inputs, _, ids = move_batch_to_device(batch, device)
            all_ids.extend(ids)
            summed_logits = None
            for d in model_dirs:
                m = AutoModelForSequenceClassification.from_pretrained(str(d), ignore_mismatched_sizes=True).to(device)
                m.eval()
                logits = m(**model_inputs).logits
                if summed_logits is None:
                    summed_logits = logits
                else:
                    summed_logits += logits
                del m
                torch.cuda.empty_cache()
            avg_logits = summed_logits / len(model_dirs)
            all_logits.append(avg_logits.cpu())

    logits = torch.cat(all_logits)
    pred_indices = logits.argmax(dim=-1).tolist()

    import pandas as pd
    rows = []
    for sample_id, pred_index in zip(all_ids, pred_indices):
        label_id = label_maps.index_to_id[pred_index]
        rows.append({"ID": sample_id, "num_cnum": label_id})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def main() -> None:
    t0 = time.time()
    validate_data()

    run_dir = OUTPUT_DIR / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)

    label_maps = build_label_maps()
    tokenizer = load_tokenizer(MODEL_NAME)
    device = get_device()

    results = []
    for seed in SEEDS:
        acc, ckpt = train_seed(seed, label_maps, tokenizer, device)
        results.append((seed, acc, ckpt))
        print(f"seed={seed} best_dev_accuracy={acc:.6f} checkpoint={ckpt}")

    best_idx = max(range(len(results)), key=lambda i: results[i][1])
    best_seed, best_accuracy, best_dir = results[best_idx]

    if len(SEEDS) > 1:
        model_dirs = [r[2] for r in results]
        submission_path = ensemble_submission(
            model_dirs, tokenizer, label_maps, device,
            output_path=run_dir / "submission.csv",
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
        submission_path = write_submission(
            model, tokenizer,
            output_path=run_dir / "submission.csv",
            label_maps=label_maps, batch_size=BATCH_SIZE,
            text_col=TEXT_COLUMN, max_length=MAX_LENGTH, device=device,
        )

    elapsed = time.time() - t0
    print("---")
    print(f"dev_accuracy:     {best_accuracy:.6f} (seed={best_seed})")
    print(f"seeds:            {SEEDS}")
    print(f"training_seconds: {elapsed:.1f}")
    print(f"checkpoint:       {best_dir}")
    print(f"submission:       {submission_path}")


if __name__ == "__main__":
    main()
