"""
Generate an autoresearch experiment progress chart from results.tsv.

Usage:
    uv run plot_experiments.py
"""

from __future__ import annotations

import csv
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


RESULTS_PATH = Path("results.tsv")
OUTPUT_PATH = Path("progress.png")


@dataclass
class Experiment:
    number: int
    commit: str
    accuracy: float
    status: str
    description: str


def read_experiments(path: Path) -> list[Experiment]:
    experiments: list[Experiment] = []
    with path.open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t"), start=1):
            try:
                acc = float(row["dev_accuracy"])
            except ValueError:
                continue
            experiments.append(
                Experiment(
                    number=i,
                    commit=row["commit"],
                    accuracy=acc,
                    status=row["status"].strip().lower(),
                    description=row["description"].strip(),
                )
            )
    return experiments


def short_label(description: str) -> str:
    if description.lower().startswith("baseline"):
        return "baseline"
    label = description
    for phrase in (" — new best", " (new best, simpler)", " (new best)"):
        label = label.replace(phrase, "")
    return textwrap.shorten(label, width=46, placeholder="...")


def main() -> None:
    experiments = read_experiments(RESULTS_PATH)
    if not experiments:
        raise SystemExit(f"No experiment rows found in {RESULTS_PATH}")

    x = np.array([e.number for e in experiments])
    accuracy = np.array([e.accuracy for e in experiments]) * 100
    statuses = np.array([e.status for e in experiments])
    running_best = np.maximum.accumulate(accuracy)

    kept = [e for e in experiments if e.status in ("keep", "baseline")]
    kept_x = np.array([e.number for e in kept])
    kept_y = np.array([e.accuracy for e in kept]) * 100

    fig, ax = plt.subplots(figsize=(18, 8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    baseline = experiments[0].accuracy * 100
    best = accuracy.max()
    visible_bottom = max(0, baseline - max((best - baseline) * 0.35, 1.0))
    visible_top = min(100, best + max((best - baseline) * 0.25, 1.0))

    in_view = (accuracy >= visible_bottom) & (accuracy <= visible_top)
    discard_mask = (statuses != "keep") & in_view
    ax.scatter(
        x[discard_mask],
        accuracy[discard_mask],
        s=18,
        color="#cfcfcf",
        alpha=0.55,
        label="Discarded",
        zorder=1,
    )

    ax.scatter(
        kept_x,
        kept_y,
        s=58,
        color="#2ecc71",
        edgecolor="black",
        linewidth=0.55,
        label="Kept",
        zorder=4,
    )

    ax.step(
        x,
        running_best,
        where="post",
        color="#5fc383",
        linewidth=2.0,
        label="Running best",
        zorder=3,
    )

    for rank, exp in enumerate(kept):
        y = exp.accuracy * 100
        dy = 0.55 + (rank % 3) * 0.18
        if rank >= len(kept) - 3:
            dy *= -1
        ax.annotate(
            short_label(exp.description),
            xy=(exp.number, y),
            xytext=(exp.number + 0.35, y + dy),
            fontsize=9,
            color="#208344",
            rotation=28,
            ha="left",
            va="bottom" if dy >= 0 else "top",
            zorder=5,
        )

    total = len(experiments)
    n_kept = len(kept)

    ax.set_title(
        f"Autoresearch Progress: {total} Experiments, {n_kept} Kept Improvements",
        fontsize=17,
        pad=8,
    )
    ax.set_xlabel("Experiment #", fontsize=12)
    ax.set_ylabel("Dev Accuracy (higher is better)", fontsize=12)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}%"))

    ax.set_xlim(0, total + 3)
    ax.set_ylim(visible_bottom, visible_top)

    ax.grid(True, color="#d8d8d8", linewidth=0.8, alpha=0.45)
    ax.tick_params(labelsize=10)
    ax.set_axisbelow(True)

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#cfcfcf",
            markersize=6,
            alpha=0.55,
            label="Discarded",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#2ecc71",
            markeredgecolor="black",
            markeredgewidth=0.55,
            markersize=8,
            label="Kept",
        ),
        Line2D([0], [0], color="#5fc383", linewidth=2.0, label="Running best"),
    ]
    ax.legend(handles=legend, loc="upper left", frameon=True, fontsize=10)

    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
