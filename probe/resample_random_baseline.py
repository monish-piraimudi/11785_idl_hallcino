"""Resamples Monish's random-layer baseline (Experiment A) across several seeds, so a single
draw's test AUROC isn't mistaken for "the" random-baseline result. Fixed architecture
(256-128-64, concat fusion -- the winner of probe/sweep_architecture.py) and a fixed `k`
(layer count), so only the specific layer identities vary between draws.

    python -m probe.resample_random_baseline --run-dir /path/to/export_or.zip --k 5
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Resample the random-layer baseline across seeds")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--k", type=int, default=5, help="layer count, matched to the strategy being compared against")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    args = parser.parse_args()

    results = []
    for seed in args.seeds:
        train_data = load_run(args.run_dir, "random", split="train", seed=seed, k=args.k)
        val_data = load_run(args.run_dir, "random", split="val", seed=seed, k=args.k)
        test_data = load_run(args.run_dir, "random", split="test", seed=seed, k=args.k)
        assert train_data.layers == val_data.layers == test_data.layers

        feature_mean = train_data.features.mean(dim=0, keepdim=True)
        feature_std = train_data.features.std(dim=0, keepdim=True).clamp_min(1e-6)
        train_x = (train_data.features - feature_mean) / feature_std
        val_x = (val_data.features - feature_mean) / feature_std
        test_x = (test_data.features - feature_mean) / feature_std

        torch.manual_seed(0)  # keep model init fixed; only the layer draw varies across seeds
        model = MLPProbe(FEATURE_DIM, len(train_data.layers), fusion="concat", hidden_dims=HIDDEN_DIMS)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for _ in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            loss = per_answer_bce_loss(model(train_x), train_data.labels, train_data.prompt_ids)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_auroc = auroc(val_data.labels.numpy(), model.predict_proba(val_x).numpy())
            test_auroc = auroc(test_data.labels.numpy(), model.predict_proba(test_x).numpy())
        results.append({"seed": seed, "layers": train_data.layers, "val_auroc": val_auroc, "test_auroc": test_auroc})
        print(f"seed={seed}  layers={train_data.layers}  val_auroc={val_auroc:.3f}  test_auroc={test_auroc:.3f}")

    test_aurocs = [r["test_auroc"] for r in results]
    print(
        f"\nrandom-{args.k}-layer baseline across {len(args.seeds)} draws: "
        f"test AUROC mean={statistics.mean(test_aurocs):.3f}  "
        f"std={statistics.pstdev(test_aurocs):.3f}  "
        f"min={min(test_aurocs):.3f}  max={max(test_aurocs):.3f}"
    )


if __name__ == "__main__":
    main()
