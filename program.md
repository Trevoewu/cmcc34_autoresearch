# Kaggle NLP Intent Detection Program

This file is the human-editable research program for one autonomous agent. The agent should read this file first, then run experiments by editing `train.py` only.

## Competition

NLP 2026 course experiment: spoken-dialogue intent detection.

Given a user/customer-service dialogue, predict the user's intent category. Example:

```text
Sentence: 您好请帮我查询一下我这个流量还是上个月赠那个剩余那这月有没有了
Category: 咨询（含查询）业务规定
```

Data:

- `data/train.csv`: 162 labeled examples. This is the only training split.
- `data/dev.csv`: 3200 labeled examples. Use only for validation, tuning, and model selection.
- `data/test.csv` or `data/kaggle_test.csv`: 4000 unlabeled examples. Use only for final prediction.
- Sample submission: `data/sample_submissio.csv`.

The only evaluation metric is Accuracy.

Final submission must be CSV with exactly:

```csv
ID,num_cnum
test_00000,2
```

## Hard Rules

- Do not modify `prepare.py`.
- Do not train on `dev.csv`.
- Do not use `test.csv` for anything except final prediction.
- Do not change the fixed evaluation function in `prepare.py`.
- Do not change the submission format written by `prepare.py`; it must match `data/sample_submissio.csv`.
- Prefer modifying only `train.py`.
- Add dependencies only when the experiment genuinely needs them.

## Method Requirement

Use a deep learning text-classification method from 2015-2025 with a clear paper source.

The baseline method is Transformer fine-tuning:

- BERT: *Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- MacBERT: *Revisiting Pre-trained Models for Chinese Natural Language Processing*, Findings of EMNLP 2020.
- Default model: `hfl/chinese-macbert-base`.

Other allowed directions include TextCNN, BiLSTM/BiGRU, attention models, Transformer encoders, prompt-free pretrained language model fine-tuning, and ensembles, as long as the paper source is clear.

## Setup

1. Read `README.md`.
2. Read `prepare.py` only to understand the fixed harness. Do not edit it.
3. Read `train.py`.
4. Verify data and labels:

```bash
uv run prepare.py
```

5. Initialize `results.tsv` if it does not exist:

```text
commit	run	dev_accuracy	status	description
```

## Baseline Run

The first experiment is always the current baseline:

```bash
uv run train.py > run.log 2>&1
```

Extract the key result:

```bash
grep "^dev_accuracy:" run.log
grep "^checkpoint:" run.log
grep "^submission:" run.log
```

Record the result in `results.tsv`.

## Experiment Loop

Repeat:

1. Inspect current git state.
2. Choose one focused experiment.
3. Modify `train.py`.
4. Commit the change.
5. Run:

```bash
uv run train.py > run.log 2>&1
```

6. Read `dev_accuracy` from the final summary.
7. Record the result in `results.tsv`.
8. If `dev_accuracy` improves, keep the commit.
9. If it gets worse or crashes, reset to the previous best commit unless the failure teaches something important.

The goal is maximum validation accuracy. Simplicity matters: prefer changes that improve accuracy without bloating the framework.

## Suggested Experiments

Start with low-risk controlled changes:

- Input column: `sentence_sep` vs `word_mf2`.
- Max length: 256 vs 384 vs 512.
- Learning rate: `2e-5`, `3e-5`, `5e-5`.
- Batch size: 4, 8, 16.
- Label smoothing: 0.0 vs 0.05.
- Seeds: 13, 21, 42, 88, 100.
- Early stopping patience.

Then consider stronger changes:

- Multi-seed ensemble.
- Class-balanced loss or sampling.
- R-Drop / adversarial training if implemented cleanly.
- Alternative Chinese pretrained models.
- Freezing lower layers for a few epochs.

Because the training split has only 162 examples, avoid over-complex ideas unless validation accuracy justifies them.

## Output

The best run should leave:

```text
outputs/<run_name>/best_model/
outputs/<run_name>/submission.csv
```

Before finishing, report:

- best commit
- best run name
- best `dev_accuracy`
- path to the chosen `submission.csv`
- short description of the method and paper source
