"""Trains the dual-encoder probe (probe/dual_encoder.py) -- J-Space over all fitted layers,
concatenated with a frozen ModernBERT question/answer embedding -- matching case_05's
design on a combined SimpleQA+EasyballQA run, position_invariant labeling (matching
case_01-05 and the GRU script's default convention).

    python -m probe.text_embeddings --run-dir <run> --out results/_cache/text_embeddings.pt
    python -m probe.train_dual_encoder --run-dir <run> --text-cache results/_cache/text_embeddings.pt
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from evaluation.metrics import auroc
from probe.dual_encoder import DualEncoderProbe
from probe.losses import per_answer_bce_loss
from probe.real_data import FEATURE_DIM, RealDataset, _open_run, load_run
from probe.report import report_split


def _text_tensor_for(data: RealDataset, text_embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
    per_example = torch.stack([text_embeddings[eid] for eid in data.example_ids])
    return per_example[data.prompt_ids]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--text-cache", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    text_embeddings = torch.load(args.text_cache, map_location="cpu", weights_only=True)
    source = _open_run(args.run_dir)
    index = source.read_json("index.json")
    n_layers = int(index["layers"]["final_output_baseline"]) + 1

    load_kwargs = dict(
        strategy="all_layers", n_layers=n_layers, layer_indices=tuple(index["layers"]["jspace"]),
        label_source="binary_clean", label_mode="position_invariant", source_filter=None,
    )
    train_data = load_run(args.run_dir, split="train", **load_kwargs)
    val_data = load_run(args.run_dir, split="val", **load_kwargs)
    test_data = load_run(args.run_dir, split="test", **load_kwargs)
    print(f"layers={train_data.layers}")
    print(
        f"train: {len(train_data.example_ids)} examples, {train_data.features.shape[0]} rows | "
        f"val: {len(val_data.example_ids)} examples, {val_data.features.shape[0]} rows | "
        f"test: {len(test_data.example_ids)} examples, {test_data.features.shape[0]} rows"
    )

    source_lookup = {eid: e.get("source") for eid, e in index["examples"].items()}

    feature_mean = train_data.features.mean(dim=0, keepdim=True)
    feature_std = train_data.features.std(dim=0, keepdim=True).clamp_min(1e-6)
    for d in (train_data, val_data, test_data):
        d.features = (d.features - feature_mean) / feature_std

    train_text = _text_tensor_for(train_data, text_embeddings)
    val_text = _text_tensor_for(val_data, text_embeddings)
    test_text = _text_tensor_for(test_data, text_embeddings)

    model = DualEncoderProbe(FEATURE_DIM, len(train_data.layers))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_auroc = -1.0
    best_state = None
    history = []
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(train_data.features, train_text)
        loss = per_answer_bce_loss(logits, train_data.labels, train_data.prompt_ids)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_scores = model.predict_proba(val_data.features, val_text)
        val_auroc = auroc(val_data.labels.numpy(), val_scores.numpy())
        history.append({"epoch": epoch, "train_loss": loss.item(), "val_auroc": val_auroc})
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:03d}  train_loss={loss.item():.4f}  val_token_AUROC={val_auroc:.3f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_scores = model.predict_proba(train_data.features, train_text)
        val_scores = model.predict_proba(val_data.features, val_text)
        test_scores = model.predict_proba(test_data.features, test_text)

    print(f"\nbest val token AUROC: {best_val_auroc:.3f}\n")
    eval_report = {
        "train": report_split("train", train_data, train_scores, source_lookup),
        "val": report_split("val", val_data, val_scores, source_lookup),
        "test": report_split("test", test_data, test_scores, source_lookup),
    }

    output_dir = Path(args.output or f"results/dual_encoder_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "args": vars(args), "layers": list(train_data.layers), "best_val_token_auroc": best_val_auroc,
        "history": history, "eval": eval_report, "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    torch.save(model.state_dict(), output_dir / "model.pt")
    print(f"\nwrote results to {output_dir}")


if __name__ == "__main__":
    main()
