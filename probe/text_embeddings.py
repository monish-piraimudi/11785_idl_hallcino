"""Caches frozen ModernBERT embeddings of "Question + Answer" for every example in a run,
keyed by example id. Used by the dual-encoder probe (probe/dual_encoder.py).

    python -m probe.text_embeddings --run-dir /path/to/export_or.zip --out cache.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from probe.real_data import _open_run

MODEL_ID = os.environ.get("MODERNBERT_MODEL", "answerdotai/ModernBERT-base")


def compute_text_embeddings(
    run_dir: str, *, model_id: str = MODEL_ID, batch_size: int = 16, max_length: int = 512
) -> dict[str, torch.Tensor]:
    source = _open_run(run_dir)
    index = source.read_json("index.json")
    examples = index["examples"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()

    ids = list(examples)
    texts = [f"Question: {examples[eid]['Question']}\nAnswer: {examples[eid]['Answer']['text']}" for eid in ids]

    embeddings: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start : start + batch_size]
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            )
            out = model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
            for eid, vec in zip(batch_ids, pooled):
                embeddings[eid] = vec
            if start % (batch_size * 20) == 0:
                print(f"encoded {start + len(batch_ids)}/{len(ids)}")
    return embeddings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model id or local checkpoint directory")
    args = parser.parse_args()

    embeddings = compute_text_embeddings(args.run_dir, model_id=args.model, batch_size=args.batch_size)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, output)
    print(f"wrote {len(embeddings)} embeddings to {args.out}")


if __name__ == "__main__":
    main()
