"""Sanity check for prefix-mode labeling: is the large AUROC jump over position-invariant
labeling genuine, or an artifact of comparing 1 positive row against ALL of a negative
example's rows (unmatched row counts)?

CLASSIFIER_DESIGN.md's original design calls for position-matched negatives: "For examples
that are no hallucination, sample comparable positions as negative." This script does
exactly that -- for every hallucinated example's onset row at absolute index r, it draws
ONE negative example with at least r+1 rows and takes its row r as the sole matched
negative. That yields a perfectly balanced 1:1 dataset where row count can't explain an
AUROC gap, at the cost of being much smaller and noisier.

    python -m probe.position_matched_check --run-dir /path/to/export_or.zip
"""

from __future__ import annotations

import argparse
import random

import torch

from hallucinot.evaluation.metrics import auroc
from probe.losses import per_answer_bce_loss
from probe.model import MLPProbe
from probe.real_data import FEATURE_DIM, load_run

HIDDEN_DIMS = (256, 128, 64)


def _position_matched(run_dir: str, strategy: str, split: str, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Returns (features, labels, prompt_ids, n_skipped_for_no_long_enough_negative)."""
    data = load_run(run_dir, strategy, split=split)  # label_mode="prefix" default

    rows_by_example: dict[int, torch.Tensor] = {}
    labels_by_example: dict[int, torch.Tensor] = {}
    for i in range(len(data.example_ids)):
        mask = data.prompt_ids == i
        rows_by_example[i] = data.features[mask]
        labels_by_example[i] = data.labels[mask]

    positive_ids = [i for i, labels in labels_by_example.items() if labels[-1].item() == 1.0]
    negative_ids = [i for i, labels in labels_by_example.items() if labels[-1].item() == 0.0]
    rng = random.Random(seed)

    matched_features = []
    matched_labels = []
    matched_prompt_ids = []
    n_skipped = 0
    for new_id, pos_id in enumerate(positive_ids):
        onset_row = rows_by_example[pos_id].shape[0] - 1
        candidates = [n for n in negative_ids if rows_by_example[n].shape[0] > onset_row]
        if not candidates:
            n_skipped += 1
            continue
        neg_id = rng.choice(candidates)

        matched_features.append(rows_by_example[pos_id][onset_row : onset_row + 1])
        matched_labels.append(torch.tensor([1.0]))
        matched_prompt_ids.append(torch.tensor([2 * new_id]))

        matched_features.append(rows_by_example[neg_id][onset_row : onset_row + 1])
        matched_labels.append(torch.tensor([0.0]))
        matched_prompt_ids.append(torch.tensor([2 * new_id + 1]))

    return (
        torch.cat(matched_features, dim=0),
        torch.cat(matched_labels, dim=0),
        torch.cat(matched_prompt_ids, dim=0),
        n_skipped,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Position-matched 1:1 check for prefix-mode labeling")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--strategy", default="intermediate_late")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    args = parser.parse_args()

    train_x, train_y, train_ids, train_skipped = _position_matched(args.run_dir, args.strategy, "train", args.seed)
    test_x, test_y, test_ids, test_skipped = _position_matched(args.run_dir, args.strategy, "test", args.seed)
    print(f"train: {train_x.shape[0]} rows ({train_x.shape[0] // 2} matched pairs, {train_skipped} positives skipped)")
    print(f"test:  {test_x.shape[0]} rows ({test_x.shape[0] // 2} matched pairs, {test_skipped} positives skipped)")

    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std

    torch.manual_seed(0)
    n_layers = train_x.shape[-1]
    model = MLPProbe(FEATURE_DIM, n_layers, fusion="concat", hidden_dims=HIDDEN_DIMS)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for _ in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        loss = per_answer_bce_loss(model(train_x), train_y, train_ids)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_scores = model.predict_proba(test_x).numpy()
    print(f"final train_loss: {loss.item():.4f}")
    print(f"position-matched test AUROC: {auroc(test_y.numpy(), test_scores):.3f}")


if __name__ == "__main__":
    main()
