"""The cleanest ablation of the day: holding architecture fixed (concat fusion,
256-128-64, the winner of probe/sweep_architecture.py) and layer SELECTION fixed
(random, per Experiment A), sweep only how many layers are fed in. Every other
ablation this session (random-3 vs random-5, early-only vs early+late vs
intermediate+late, single-layer probes) is consistent with one story: count matters,
identity barely does. This sweep tests that story directly and systematically.

    python -m probe.layer_count_sweep --run-dir /path/to/export_or.zip --ks 1 2 3 5 8 12 16 24 32 46
"""

from __future__ import annotations

import argparse
import statistics

import torch

from hallucinot.evaluation.metrics import auroc
from probe.losses import per_answer_bce_loss
from probe.model import MLPProbe
from probe.real_data import FEATURE_DIM, load_run

HIDDEN_DIMS = (256, 128, 64)


def _run_once(run_dir: str, k: int, seed: int, epochs: int, lr: float, weight_decay: float) -> float:
    train_data = load_run(run_dir, "random", split="train", seed=seed, k=k)
    val_data = load_run(run_dir, "random", split="val", seed=seed, k=k)
    test_data = load_run(run_dir, "random", split="test", seed=seed, k=k)
    assert train_data.layers == val_data.layers == test_data.layers

    feature_mean = train_data.features.mean(dim=0, keepdim=True)
    feature_std = train_data.features.std(dim=0, keepdim=True).clamp_min(1e-6)
    train_x = (train_data.features - feature_mean) / feature_std
    test_x = (test_data.features - feature_mean) / feature_std

    torch.manual_seed(0)
    model = MLPProbe(FEATURE_DIM, k, fusion="concat", hidden_dims=HIDDEN_DIMS)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = per_answer_bce_loss(model(train_x), train_data.labels, train_data.prompt_ids)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        return auroc(test_data.labels.numpy(), model.predict_proba(test_x).numpy())


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep layer COUNT with layer selection held random")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 8, 12, 16, 24, 32, 46])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="averaged per k")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    args = parser.parse_args()

    print(f"{'k':>4}  {'mean AUROC':>10}  {'std':>6}  per-seed")
    for k in args.ks:
        scores = [
            _run_once(args.run_dir, k, seed, args.epochs, args.lr, args.weight_decay) for seed in args.seeds
        ]
        mean, std = statistics.mean(scores), statistics.pstdev(scores) if len(scores) > 1 else 0.0
        print(f"{k:>4}  {mean:>10.3f}  {std:>6.3f}  {['%.3f' % s for s in scores]}")


if __name__ == "__main__":
    main()
