"""Architecture ablation on top of a fixed layer-selection strategy: holds the data and
layer choice constant (default: Ablation 3 / intermediate_late) and sweeps MLP hidden-layer
width/depth and fusion mode, to check whether the baseline 256->128->64 architecture (from
"The Internal State of an LLM Knows When It's Lying") is actually well-suited to this
dataset's size, or whether a narrower probe generalizes better (as the probe-architecture
literature review in the planning doc suggests for small data).

    python -m probe.sweep_architecture --run-dir /path/to/export_or.zip
"""

from __future__ import annotations

import argparse

import torch

from hallucinot.evaluation.metrics import auroc, classification_report
from probe.losses import per_answer_bce_loss
from probe.model import MLPProbe
from probe.real_data import FEATURE_DIM, load_run

ARCHITECTURES: list[tuple[str, tuple[int, ...], str]] = [
    # scalar_mix: the ELMo-style fusion originally assumed as the default. Collapses all
    # selected layers to one learned weighted average before the MLP sees anything.
    ("baseline 256-128-64 / scalar_mix", (256, 128, 64), "scalar_mix"),
    ("128-64 / scalar_mix", (128, 64), "scalar_mix"),
    ("64-32 / scalar_mix", (64, 32), "scalar_mix"),
    ("32 / scalar_mix", (32,), "scalar_mix"),
    ("16 / scalar_mix", (16,), "scalar_mix"),
    # concat: every selected layer's features passed through untouched, side by side -- the
    # sweep above found this clearly beats scalar_mix, so sweep depth/width within it too.
    ("baseline 256-128-64 / concat", (256, 128, 64), "concat"),
    ("512-256-128 / concat", (512, 256, 128), "concat"),
    ("256-128 / concat", (256, 128), "concat"),
    ("128-64 / concat", (128, 64), "concat"),
    ("256 / concat", (256,), "concat"),
    ("512-128-32 / concat", (512, 128, 32), "concat"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep MLP architecture for a fixed layer strategy")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--strategy", default="intermediate_late")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train_data = load_run(args.run_dir, args.strategy, split="train")
    val_data = load_run(args.run_dir, args.strategy, split="val")
    test_data = load_run(args.run_dir, args.strategy, split="test")
    assert train_data.layers == val_data.layers == test_data.layers
    print(f"strategy={args.strategy}  layers={train_data.layers}")
    print(
        f"train: {len(train_data.example_ids)} examples / {train_data.features.shape[0]} rows  "
        f"val: {len(val_data.example_ids)} / {val_data.features.shape[0]}  "
        f"test: {len(test_data.example_ids)} / {test_data.features.shape[0]}"
    )

    feature_mean = train_data.features.mean(dim=0, keepdim=True)
    feature_std = train_data.features.std(dim=0, keepdim=True).clamp_min(1e-6)
    train_x = (train_data.features - feature_mean) / feature_std
    val_x = (val_data.features - feature_mean) / feature_std
    test_x = (test_data.features - feature_mean) / feature_std

    results = []
    for name, hidden_dims, fusion in ARCHITECTURES:
        torch.manual_seed(args.seed)
        model = MLPProbe(FEATURE_DIM, len(train_data.layers), fusion=fusion, hidden_dims=hidden_dims)
        n_params = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        for _ in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            loss = per_answer_bce_loss(model(train_x), train_data.labels, train_data.prompt_ids)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_scores = model.predict_proba(val_x).numpy()
            test_scores = model.predict_proba(test_x).numpy()
        val_labels = val_data.labels.numpy()
        test_labels = test_data.labels.numpy()

        val_auroc = auroc(val_labels, val_scores)
        test_auroc = auroc(test_labels, test_scores)
        report = classification_report(
            test_labels, test_scores, tau=_best_threshold(val_labels, val_scores)
        )
        results.append(
            {
                "name": name,
                "n_params": n_params,
                "final_train_loss": loss.item(),
                "val_auroc": val_auroc,
                "test_auroc": test_auroc,
                "test_macro_f1": report["macro_f1"],
            }
        )
        print(
            f"{name:34s}  params={n_params:7d}  train_loss={loss.item():.4f}  "
            f"val_auroc={val_auroc:.3f}  test_auroc={test_auroc:.3f}  test_macro_f1={report['macro_f1']:.3f}"
        )

    best = max(results, key=lambda r: r["val_auroc"])
    print(f"\nbest by val AUROC: {best['name']} (val_auroc={best['val_auroc']:.3f}, test_auroc={best['test_auroc']:.3f})")


def _best_threshold(labels, scores) -> float:
    """Pick tau in (0, 1) maximizing val macro-F1 -- same rule as hallucinot.evaluation's
    default `classifier` threshold-selection, done by hand here to avoid an extra file round-trip."""
    import numpy as np

    candidates = np.unique(scores)
    best_tau, best_f1 = 0.5, -1.0
    for tau in candidates:
        f1 = classification_report(labels, scores, tau=float(tau))["macro_f1"]
        if f1 > best_f1:
            best_tau, best_f1 = float(tau), f1
    return best_tau


if __name__ == "__main__":
    main()
