"""Trains the MLP probe on a real Hallucinot collection export (see `probe/real_data.py`),
for a chosen layer-selection ablation (see `probe/layers.py`).

    python -m probe.train_real --run-dir /path/to/export_or.zip --strategy intermediate_late

Writes a predictions table in `hallucinot.evaluation`'s schema
(split, label, score, config, question_id) so results can be scored with the existing
eval harness, e.g.:

    python -m hallucinot.evaluation classifier --predictions results/probe_real_<ts>/predictions.csv \\
        --output results/probe_real_<ts>/eval
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch

from probe.layers import LAYER_STRATEGIES
from probe.losses import per_answer_bce_loss
from probe.model import FUSION_MODES, MLPProbe
from probe.real_data import FEATURE_DIM, RealDataset, _open_run, load_run
from probe.report import report_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MLP probe on a real collection export")
    parser.add_argument("--run-dir", required=True, help="extracted run directory or its .zip export")
    parser.add_argument("--strategy", choices=sorted(LAYER_STRATEGIES), default="intermediate_late")
    parser.add_argument("--n-layers", type=int, default=48, help="Gemma 4 12B text decoder blocks")
    parser.add_argument("--layer-seed", type=int, default=0, help="only used by the 'random' strategy")
    parser.add_argument(
        "--k", type=int, default=None, help="layer count override, only used by the 'random' strategy"
    )
    parser.add_argument("--fusion", choices=FUSION_MODES, default="scalar_mix")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--label-source", choices=("judge", "binary_clean", "claude_onset"), default="claude_onset",
        help="see probe.real_data.load_run docstring",
    )
    parser.add_argument(
        "--label-mode", choices=("prefix", "position_invariant"), default="prefix",
        help="see probe.real_data.load_run docstring",
    )
    parser.add_argument(
        "--source-filter", choices=("simpleqa", "easyballqa"), default=None,
        help="restrict to one source; default trains on SimpleQA+EasyballQA combined",
    )
    parser.add_argument("--output", default=None, help="results dir; default results/probe_real_<timestamp>")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    load_kwargs = dict(
        label_source=args.label_source, label_mode=args.label_mode, source_filter=args.source_filter,
    )
    train_data = load_run(
        args.run_dir, args.strategy, split="train", n_layers=args.n_layers, seed=args.layer_seed, k=args.k,
        **load_kwargs,
    )
    val_data = load_run(
        args.run_dir, args.strategy, split="val", n_layers=args.n_layers, seed=args.layer_seed, k=args.k,
        **load_kwargs,
    )
    test_data = load_run(
        args.run_dir, args.strategy, split="test", n_layers=args.n_layers, seed=args.layer_seed, k=args.k,
        **load_kwargs,
    )
    assert train_data.layers == val_data.layers == test_data.layers
    source_lookup = {
        eid: e.get("source") for eid, e in _open_run(args.run_dir).read_json("index.json")["examples"].items()
    }
    print(f"strategy={args.strategy}  layers={train_data.layers}")
    print(
        f"train: {len(train_data.example_ids)} examples ({train_data.n_skipped_unlabeled} skipped), "
        f"{train_data.features.shape[0]} token rows"
    )
    print(
        f"val:   {len(val_data.example_ids)} examples ({val_data.n_skipped_unlabeled} skipped), "
        f"{val_data.features.shape[0]} token rows"
    )
    print(
        f"test:  {len(test_data.example_ids)} examples ({test_data.n_skipped_unlabeled} skipped), "
        f"{test_data.features.shape[0]} token rows"
    )
    _report_class_balance("train", train_data)
    _report_class_balance("val", val_data)
    _report_class_balance("test", test_data)

    # Raw features are unnormalized logit-like scores (e.g. top_scores ~ O(1-30), entropy ~
    # O(0-11)): z-score per (feature, layer) coordinate using train-set statistics only.
    feature_mean = train_data.features.mean(dim=0, keepdim=True)
    feature_std = train_data.features.std(dim=0, keepdim=True).clamp_min(1e-6)
    train_data.features = (train_data.features - feature_mean) / feature_std
    val_data.features = (val_data.features - feature_mean) / feature_std
    test_data.features = (test_data.features - feature_mean) / feature_std

    model = MLPProbe(FEATURE_DIM, len(train_data.layers), fusion=args.fusion)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    epoch_history = []
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        loss = per_answer_bce_loss(model(train_data.features), train_data.labels, train_data.prompt_ids)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = model.predict_proba(val_data.features)
            val_acc = ((val_probs > 0.5).float() == val_data.labels).float().mean()
        epoch_history.append({"epoch": epoch, "train_loss": loss.item(), "val_acc": val_acc.item()})
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:03d}  train_loss={loss.item():.4f}  val_acc={val_acc.item():.3f}")

    layer_weights = model.fusion.layer_weights().tolist() if args.fusion == "scalar_mix" else None
    if layer_weights is not None:
        print("layer weights (one per selected layer, in order):", dict(zip(train_data.layers, layer_weights)))

    model.eval()
    with torch.no_grad():
        train_scores = model.predict_proba(train_data.features)
        val_scores = model.predict_proba(val_data.features)
        test_scores = model.predict_proba(test_data.features)
    print()
    eval_report = {
        "train": report_split("train", train_data, train_scores, source_lookup),
        "val": report_split("val", val_data, val_scores, source_lookup),
        "test": report_split("test", test_data, test_scores, source_lookup),
    }

    output_dir = Path(args.output or os.path.join("results", f"probe_real_{_timestamp()}"))
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_predictions(output_dir / "predictions.csv", model, args.strategy, train_data, "train")
    _write_predictions(output_dir / "predictions.csv", model, args.strategy, val_data, "val", append=True)
    _write_predictions(output_dir / "predictions.csv", model, args.strategy, test_data, "test", append=True)
    _save_model(output_dir, model, args, train_data.layers, feature_mean, feature_std)
    _save_metrics(output_dir, args, train_data, val_data, test_data, epoch_history, layer_weights, eval_report)
    print(f"\nwrote results to {output_dir}")


def _report_class_balance(name: str, data: RealDataset) -> None:
    n_pos = int(data.labels.sum().item())
    n = data.labels.numel()
    print(f"{name} token-row class balance: {n_pos}/{n} hallucination ({n_pos / n:.1%})")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_predictions(
    path: Path, model: MLPProbe, strategy: str, data: RealDataset, split: str, *, append: bool = False
) -> None:
    import csv

    model.eval()
    with torch.no_grad():
        scores = model.predict_proba(data.features)
    mode = "a" if append and path.exists() else "w"
    with path.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if mode == "w":
            writer.writerow(["split", "label", "score", "config", "question_id"])
        for i in range(data.features.shape[0]):
            example_index = int(data.prompt_ids[i])
            writer.writerow(
                [split, int(data.labels[i].item()), float(scores[i].item()), strategy, data.example_ids[example_index]]
            )


def _save_model(
    output_dir: Path,
    model: MLPProbe,
    args: argparse.Namespace,
    layers: tuple[int, ...],
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "config": {
                "feature_dim": FEATURE_DIM,
                "num_layers": len(layers),
                "layers": list(layers),
                "strategy": args.strategy,
                "fusion": args.fusion,
            },
        },
        output_dir / "model.pt",
    )


def _save_metrics(
    output_dir: Path,
    args: argparse.Namespace,
    train_data: RealDataset,
    val_data: RealDataset,
    test_data: RealDataset,
    epoch_history: list[dict],
    layer_weights: list[float] | None,
    eval_report: dict,
) -> None:
    metrics = {
        "args": vars(args),
        "layers": list(train_data.layers),
        "n_train_examples": len(train_data.example_ids),
        "n_val_examples": len(val_data.example_ids),
        "n_test_examples": len(test_data.example_ids),
        "n_train_skipped_unlabeled": train_data.n_skipped_unlabeled,
        "n_val_skipped_unlabeled": val_data.n_skipped_unlabeled,
        "n_test_skipped_unlabeled": test_data.n_skipped_unlabeled,
        "epoch_history": epoch_history,
        "final_val_acc": epoch_history[-1]["val_acc"] if epoch_history else None,
        "layer_weights": dict(zip(train_data.layers, layer_weights)) if layer_weights else None,
        "eval": eval_report,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
