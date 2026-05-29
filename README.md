# autoresearch-kaggle-intent

This repository keeps the original autoresearch idea, but repackages it for a Kaggle NLP competition: an AI agent repeatedly edits one experiment file, trains a model, checks a fixed validation metric, keeps useful changes in git, and discards bad ones.

The task is Chinese customer-service intent detection. Given a spoken-dialogue transcript, predict the user's intent category. The competition metric is Accuracy.

## Repository Context

The repo is intentionally small. The important files are:

- **`prepare.py`**: fixed competition harness. It owns Kaggle data download/discovery, data validation, label mapping, tokenizer loading, dataloaders, validation accuracy, and submission writing. Agents should not modify it.
- **`train.py`**: the only Python file the research agent should edit. It contains the baseline model, optimizer, training loop, and experiment knobs.
- **`program.md`**: the human-editable research program. Point your agent here and let it go. Update this file when you want to change the research strategy.
- **`README.md`**: repository context for humans and agents.
- **`pyproject.toml`**: minimal dependencies for the fixed harness and baseline.

The design mirrors the original autoresearch framework: keep the evaluation harness fixed, make the experimental surface small, and use git as memory for the agent's research trajectory.

## Data

Expected files:

```text
data/train.csv
data/dev.csv
data/test.csv        # or data/kaggle_test.csv
data/sample_submissio.csv
```

Required columns:

- train/dev: `word_mf2`, `sentence_sep`, `label_raw`, `c_numerical`
- test: `ID`, `word_mf2`, `sentence_sep`
- sample submission: `ID`, `num_cnum`

The rule is strict:

- `train.csv` is the only split used for training model parameters.
- `dev.csv` is used only for validation, tuning, and model selection.
- `test.csv` is used only for final prediction.

## Quick Start

Install dependencies:

```bash
uv sync
```

Prepare and validate data:

```bash
uv run prepare.py
```

If the files are not already under `data/`, configure the Kaggle CLI and pass the competition slug:

```bash
KAGGLE_COMPETITION=<competition-slug> uv run prepare.py --download
```

Run the baseline experiment:

```bash
uv run train.py
```

The baseline writes:

```text
outputs/macbert_baseline/best_model/
outputs/macbert_baseline/submission.csv
```

The submission format is fixed by `prepare.py`:

```csv
ID,num_cnum
test_00000,2
```

## Baseline Method

The default baseline in `train.py` fine-tunes `hfl/chinese-macbert-base` with a sequence-classification head.

Paper sources:

- BERT: *Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- MacBERT: *Revisiting Pre-trained Models for Chinese Natural Language Processing*, Findings of EMNLP 2020.

This satisfies the competition requirement to use a deep learning text-classification method from 2015-2025 with a clear paper source.

## Running Autoresearch

Start a fresh branch for an agent run, then tell the agent:

```text
Read README.md and program.md. Follow program.md. Do not modify prepare.py.
```

The agent should:

1. Read `program.md`.
2. Run the baseline.
3. Modify only `train.py` for experiments.
4. Record every run in `results.tsv`.
5. Use `dev_accuracy` from the fixed harness as the decision metric.
6. Keep or discard changes with git.
7. Produce the best `submission.csv` under `outputs/`.

Model checkpoints, submissions, logs, and `results.tsv` are experiment artifacts and should not be treated as source code.
