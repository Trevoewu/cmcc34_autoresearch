"""
Fixed Kaggle intent-classification harness.

This file owns data download/discovery, preprocessing, tokenizer loading,
dataloaders, validation accuracy, and submission writing. Experiment agents
should treat it as read-only and make research changes in train.py.

Usage:
    uv run prepare.py
    KAGGLE_COMPETITION=<competition-slug> uv run prepare.py --download
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# Fixed constants. Do not modify during experiments.
# ---------------------------------------------------------------------------

SEED = 42
BASE_MODEL = "hfl/chinese-macbert-base"
MAX_SEQ_LEN = 384
TEXT_COL = "sentence_sep"
ALT_TEXT_COL = "word_mf2"
LABEL_COL = "c_numerical"
CATEGORY_COL = "label_raw"
TEST_ID_COL = "ID"
SUBMISSION_LABEL_COL = "num_cnum"

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
TRAIN_FILE = "train.csv"
DEV_FILE = "dev.csv"
TEST_FILE_CANDIDATES = ("kaggle_test.csv", "test.csv")
SAMPLE_SUBMISSION_CANDIDATES = ("submission_sample.csv", "sample_submission.csv", "sample_submissio.csv")
SUBMISSION_FILE = "submission.csv"
LABEL_MAP_FILE = "label_map.json"


# ---------------------------------------------------------------------------
# Setup and data discovery
# ---------------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def required_paths(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    train_path = data_dir / TRAIN_FILE
    dev_path = data_dir / DEV_FILE
    test_path = next((data_dir / name for name in TEST_FILE_CANDIDATES if (data_dir / name).exists()), data_dir / TEST_FILE_CANDIDATES[-1])
    return {"train": train_path, "dev": dev_path, "test": test_path}


def sample_submission_path(data_dir: Path = DATA_DIR) -> Path | None:
    return next((data_dir / name for name in SAMPLE_SUBMISSION_CANDIDATES if (data_dir / name).exists()), None)


def data_ready(data_dir: Path = DATA_DIR) -> bool:
    paths = required_paths(data_dir)
    return all(path.exists() for path in paths.values())


def download_kaggle_data(competition: str | None = None, data_dir: Path = DATA_DIR) -> None:
    """Download competition files with the Kaggle CLI if local data is missing."""
    if data_ready(data_dir):
        print(f"Data: found train/dev/test files in {data_dir}")
        return

    competition = competition or os.environ.get("KAGGLE_COMPETITION")
    if not competition:
        raise RuntimeError(
            "Data files are missing and no competition slug was provided. "
            "Put CSV files under data/ or run with KAGGLE_COMPETITION=<slug> uv run prepare.py --download."
        )
    if shutil.which("kaggle") is None:
        raise RuntimeError("Kaggle CLI is not installed or not on PATH. Install/configure it, or place CSV files under data/.")

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{competition}.zip"
    cmd = ["kaggle", "competitions", "download", "-c", competition, "-p", str(data_dir)]
    print("Data: running", " ".join(cmd))
    subprocess.run(cmd, check=True)

    if zip_path.exists():
        print(f"Data: extracting {zip_path}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(data_dir)

    if not data_ready(data_dir):
        paths = required_paths(data_dir)
        missing = [str(path) for path in paths.values() if not path.exists()]
        raise FileNotFoundError(f"Kaggle download finished, but required files are still missing: {missing}")
    print(f"Data: ready at {data_dir}")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def load_split(split: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    paths = required_paths(data_dir)
    if split not in paths:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(paths)}")
    path = paths[split]
    if not path.exists():
        raise FileNotFoundError(f"Missing {split} file: {path}. Run uv run prepare.py first.")
    return read_csv(path)


def validate_data(data_dir: Path = DATA_DIR) -> None:
    train = load_split("train", data_dir)
    dev = load_split("dev", data_dir)
    test = load_split("test", data_dir)
    for name, df in (("train", train), ("dev", dev), ("test", test)):
        if TEXT_COL not in df.columns and ALT_TEXT_COL not in df.columns:
            raise ValueError(f"{name} split needs {TEXT_COL!r} or {ALT_TEXT_COL!r}; got {list(df.columns)}")
    for name, df in (("train", train), ("dev", dev)):
        for col in (LABEL_COL, CATEGORY_COL):
            if col not in df.columns:
                raise ValueError(f"{name} split is missing required column {col!r}")
    if TEST_ID_COL not in test.columns:
        raise ValueError(f"test split is missing required id column {TEST_ID_COL!r}")
    sample_path = sample_submission_path(data_dir)
    if sample_path is not None:
        sample = read_csv(sample_path)
        if list(sample.columns) != [TEST_ID_COL, SUBMISSION_LABEL_COL]:
            raise ValueError(
                f"sample submission must have columns [{TEST_ID_COL!r}, {SUBMISSION_LABEL_COL!r}], "
                f"got {list(sample.columns)} from {sample_path}"
            )
    labels = build_label_maps(train)
    missing_dev_labels = sorted(set(dev[LABEL_COL].astype(int)) - set(labels.label_ids))
    if missing_dev_labels:
        raise ValueError(f"dev contains labels absent from train: {missing_dev_labels}")
    print(f"Data: train={len(train)} dev={len(dev)} test={len(test)} labels={len(labels.label_ids)}")


# ---------------------------------------------------------------------------
# Label mapping and tokenization
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LabelMaps:
    label_ids: list[int]
    id_to_index: dict[int, int]
    index_to_id: dict[int, int]
    id_to_category: dict[int, str]

    def to_dict(self) -> dict:
        return {
            "label_ids": self.label_ids,
            "id_to_category": {str(k): v for k, v in self.id_to_category.items()},
        }

    @classmethod
    def from_dict(cls, obj: dict) -> "LabelMaps":
        label_ids = [int(x) for x in obj["label_ids"]]
        id_to_category = {int(k): v for k, v in obj["id_to_category"].items()}
        return cls(
            label_ids=label_ids,
            id_to_index={label_id: i for i, label_id in enumerate(label_ids)},
            index_to_id={i: label_id for i, label_id in enumerate(label_ids)},
            id_to_category=id_to_category,
        )


def build_label_maps(train_df: pd.DataFrame | None = None) -> LabelMaps:
    if train_df is None:
        train_df = load_split("train")
    label_rows = (
        train_df[[LABEL_COL, CATEGORY_COL]]
        .drop_duplicates()
        .sort_values(LABEL_COL)
        .itertuples(index=False)
    )
    id_to_category = {int(label_id): str(category) for label_id, category in label_rows}
    label_ids = sorted(id_to_category)
    return LabelMaps(
        label_ids=label_ids,
        id_to_index={label_id: i for i, label_id in enumerate(label_ids)},
        index_to_id={i: label_id for i, label_id in enumerate(label_ids)},
        id_to_category=id_to_category,
    )


def save_label_maps(label_maps: LabelMaps, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / LABEL_MAP_FILE).open("w", encoding="utf-8") as f:
        json.dump(label_maps.to_dict(), f, ensure_ascii=False, indent=2)


def load_label_maps(output_dir: Path) -> LabelMaps:
    with (output_dir / LABEL_MAP_FILE).open("r", encoding="utf-8") as f:
        return LabelMaps.from_dict(json.load(f))


def load_tokenizer(model_name: str = BASE_MODEL):
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def normalize_text(text, tokenizer, keep_dialog_sep: bool = True) -> str:
    text = "" if pd.isna(text) else str(text)
    if keep_dialog_sep and getattr(tokenizer, "sep_token", None):
        return text.replace("[SEP]", f" {tokenizer.sep_token} ")
    return text.replace("[SEP]", " ")


# ---------------------------------------------------------------------------
# Dataset and dataloaders
# ---------------------------------------------------------------------------

class IntentDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        split: str,
        label_maps: LabelMaps,
        text_col: str = TEXT_COL,
        max_length: int = MAX_SEQ_LEN,
        keep_dialog_sep: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.split = split
        self.label_maps = label_maps
        self.text_col = text_col if text_col in df.columns else ALT_TEXT_COL
        self.max_length = max_length
        self.keep_dialog_sep = keep_dialog_sep

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        text = normalize_text(row[self.text_col], self.tokenizer, self.keep_dialog_sep)
        item = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in item.items()}
        if self.split in {"train", "dev"}:
            label_id = int(row[LABEL_COL])
            item["labels"] = torch.tensor(self.label_maps.id_to_index[label_id], dtype=torch.long)
        else:
            item["ids"] = str(row[TEST_ID_COL])
        return item


def collate_batch(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    batch = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        batch[key] = values if key == "ids" else torch.stack(values)
    return batch


def make_dataloader(
    split: str,
    tokenizer,
    batch_size: int,
    label_maps: LabelMaps | None = None,
    text_col: str = TEXT_COL,
    max_length: int = MAX_SEQ_LEN,
    shuffle: bool | None = None,
    num_workers: int = 0,
) -> DataLoader:
    df = load_split(split)
    label_maps = label_maps or build_label_maps()
    if shuffle is None:
        shuffle = split == "train"
    dataset = IntentDataset(df, tokenizer, split, label_maps, text_col=text_col, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate_batch)


def move_batch_to_device(batch: dict, device: torch.device) -> tuple[dict, torch.Tensor | None, list[str] | None]:
    ids = batch.pop("ids", None)
    labels = batch.pop("labels", None)
    model_inputs = {k: v.to(device) for k, v in batch.items()}
    if labels is not None:
        labels = labels.to(device)
    return model_inputs, labels, ids


# ---------------------------------------------------------------------------
# Evaluation and submission
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_accuracy(model, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
    for batch in dataloader:
        model_inputs, labels, _ = move_batch_to_device(batch, device)
        logits = model(**model_inputs).logits
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)


@torch.no_grad()
def predict_indices(model, dataloader: DataLoader, device: torch.device) -> list[tuple[str, int]]:
    model.eval()
    predictions: list[tuple[str, int]] = []
    for batch in dataloader:
        model_inputs, _, ids = move_batch_to_device(batch, device)
        logits = model(**model_inputs).logits
        pred_indices = logits.argmax(dim=-1).cpu().tolist()
        predictions.extend((sample_id, int(pred_index)) for sample_id, pred_index in zip(ids, pred_indices))
    return predictions


def write_submission(
    model,
    tokenizer,
    output_path: Path = OUTPUT_DIR / SUBMISSION_FILE,
    label_maps: LabelMaps | None = None,
    batch_size: int = 16,
    text_col: str = TEXT_COL,
    max_length: int = MAX_SEQ_LEN,
    device: torch.device | None = None,
) -> Path:
    label_maps = label_maps or build_label_maps()
    device = device or get_device()
    test_loader = make_dataloader("test", tokenizer, batch_size, label_maps, text_col=text_col, max_length=max_length, shuffle=False)
    rows = []
    for sample_id, pred_index in predict_indices(model, test_loader, device):
        label_id = label_maps.index_to_id[pred_index]
        rows.append({TEST_ID_COL: sample_id, SUBMISSION_LABEL_COL: label_id})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate Kaggle intent-classification data.")
    parser.add_argument("--download", action="store_true", help="Download data with the Kaggle CLI if files are missing.")
    parser.add_argument("--competition", default=None, help="Kaggle competition slug. Can also be set with KAGGLE_COMPETITION.")
    args = parser.parse_args()
    if args.download:
        download_kaggle_data(args.competition)
    validate_data()
    label_maps = build_label_maps()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_label_maps(label_maps, OUTPUT_DIR)
    print(f"Labels: wrote {OUTPUT_DIR / LABEL_MAP_FILE}")


if __name__ == "__main__":
    main()
