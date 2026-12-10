"""Plot precision-recall and ROC curves for saved question-only MLP predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "dataset" / "outputs" / "cosine_text_mlp"
SCOPES = (("all", "All", "#172554"), ("simpleqa", "SimpleQA", "#0369a1"),
          ("easyballqa", "EasyBallQA", "#b45309"))


def load_predictions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return [row for row in rows if row.get("target") == "hallucination"]


def save_plots(input_dir: Path, output_dir: Path) -> None:
    predictions = load_predictions(input_dir / "out_of_fold_predictions.jsonl")
    if not predictions:
        raise ValueError("No held-out hallucination predictions were found")
    output_dir.mkdir(parents=True, exist_ok=True)
    pr_figure, pr_axis = plt.subplots(figsize=(7.2, 6.2))
    roc_figure, roc_axis = plt.subplots(figsize=(7.2, 6.2))

    for scope, label, color in SCOPES:
        rows = predictions if scope == "all" else [row for row in predictions if row["source"] == scope]
        y = np.array([row["label"] for row in rows], dtype=np.int64)
        scores = np.array([row["score"] for row in rows], dtype=np.float64)
        precision, recall, _ = precision_recall_curve(y, scores)
        false_positive, true_positive, _ = roc_curve(y, scores)
        ap = average_precision_score(y, scores)
        auroc = roc_auc_score(y, scores)
        pr_axis.plot(recall, precision, color=color, linewidth=2.2,
                     label=f"{label} (AP = {ap:.3f})")
        roc_axis.plot(false_positive, true_positive, color=color, linewidth=2.2,
                      label=f"{label} (AUROC = {auroc:.3f})")

    pr_axis.axhline(0.5, color="#64748b", linestyle="--", linewidth=1.3, label="Chance (0.500)")
    pr_axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
                title="Question-only MLP: Precision–Recall")
    roc_axis.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.3, label="Chance (0.500)")
    roc_axis.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02),
                 title="Question-only MLP: ROC")
    for axis in (pr_axis, roc_axis):
        axis.grid(alpha=0.2)
        axis.legend(loc="lower left", frameon=True)
        axis.spines[["top", "right"]].set_visible(False)
    pr_figure.tight_layout()
    roc_figure.tight_layout()
    pr_figure.savefig(output_dir / "question_only_pr_curve.png", dpi=220, bbox_inches="tight")
    roc_figure.savefig(output_dir / "question_only_roc_curve.png", dpi=220, bbox_inches="tight")
    pr_figure.savefig(output_dir / "question_only_pr_curve.svg", bbox_inches="tight")
    roc_figure.savefig(output_dir / "question_only_roc_curve.svg", bbox_inches="tight")
    plt.close(pr_figure)
    plt.close(roc_figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    save_plots(args.input_dir.expanduser().resolve(), args.output_dir.expanduser().resolve())


if __name__ == "__main__":
    main()
