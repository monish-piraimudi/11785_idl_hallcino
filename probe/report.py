"""Shared token-level + answer-level reporting, used by every training script in the full
pipeline (MLP, dual encoder) so the three models' printed/saved metrics are directly
comparable. Answer level max-pools a row score over all of that answer's token rows --
the deployment rule ("did any row fire") used throughout Ablation 3."""

from __future__ import annotations

import torch

from hallucinot.evaluation.metrics import auroc, average_precision
from probe.real_data import RealDataset


def answer_level_scores(data: RealDataset, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(data.example_ids)
    labels = torch.zeros(n)
    max_score = torch.full((n,), float("-inf"))
    for i in range(data.features.shape[0]):
        p = int(data.prompt_ids[i])
        labels[p] = data.labels[i]
        max_score[p] = max(max_score[p].item(), scores[i].item())
    return labels, max_score


def report_split(
    name: str, data: RealDataset, scores: torch.Tensor, source_lookup: dict[str, str] | None = None
) -> dict:
    y, p = data.labels.numpy(), scores.detach().numpy()
    result = {
        "token": {"n": len(y), "auroc": auroc(y, p), "ap": average_precision(y, p)},
    }
    print(f"{name} token-level: n={len(y)}  AUROC={result['token']['auroc']:.3f}  AP={result['token']['ap']:.3f}")

    ans_labels, ans_scores = answer_level_scores(data, scores)
    yA, pA = ans_labels.numpy(), ans_scores.numpy()
    result["answer"] = {"n": len(yA), "auroc": auroc(yA, pA), "ap": average_precision(yA, pA)}
    print(
        f"{name} answer-level (max-pool): n={len(yA)}  "
        f"AUROC={result['answer']['auroc']:.3f}  AP={result['answer']['ap']:.3f}"
    )

    if source_lookup is not None:
        result["answer_by_source"] = {}
        for src in ("simpleqa", "easyballqa"):
            mask = [source_lookup[eid] == src for eid in data.example_ids]
            if sum(mask) == 0 or len(set(yA[mask].tolist())) < 2:
                continue
            result["answer_by_source"][src] = {
                "n": int(sum(mask)), "auroc": auroc(yA[mask], pA[mask]), "ap": average_precision(yA[mask], pA[mask])
            }
            print(
                f"{name} answer-level [{src}]: n={sum(mask)}  "
                f"AUROC={result['answer_by_source'][src]['auroc']:.3f}  "
                f"AP={result['answer_by_source'][src]['ap']:.3f}"
            )
    return result
