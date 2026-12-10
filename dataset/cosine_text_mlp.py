"""Evaluate question-only MLP probes on a cosine-matched, source-label-balanced subset.

This script consumes only local eligibility, ModernBERT embedding, and cosine-pairing
artifacts. It never reads LLM difficulty judgments or sends network requests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "dataset" / "outputs" / "modernbert_difficulty_matched"
OUTPUT_DIR = ROOT / "dataset" / "outputs" / "cosine_text_mlp"
SOURCES = ("simpleqa", "easyballqa")
LABELS = ("correct", "hallucinated")
PAIR_TYPES = ("correct_correct", "hallucinated_hallucinated", "correct_hallucinated", "hallucinated_correct")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def stable_id(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def source_label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter((row["source"], row["label"]) for row in rows)
    return {f"{source}:{label}": counts[source, label] for source in SOURCES for label in LABELS}


def select_cosine_subset(input_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared = read_jsonl(input_dir / "examples.jsonl")
    eligible = {row["id"]: row for row in prepared if row["eligible"]}
    pairs = read_jsonl(input_dir / "matched_pairs.jsonl")
    groups = {kind: [] for kind in PAIR_TYPES}
    used_ids = set()
    for pair in pairs:
        simple = eligible.get(pair["simpleqa_id"])
        easy = eligible.get(pair["easyballqa_id"])
        if simple is None or easy is None:
            raise ValueError(f"Pair {pair['pair_id']} contains an ineligible example")
        expected = f"{simple['label']}_{easy['label']}"
        if pair["pair_type"] != expected:
            raise ValueError(f"Pair {pair['pair_id']} does not match the cleaned binary labels")
        if simple["id"] in used_ids or easy["id"] in used_ids:
            raise ValueError("Cosine matching must be one-to-one before bundle assignment")
        used_ids.update((simple["id"], easy["id"]))
        groups[expected].append(pair)
    for kind in PAIR_TYPES:
        groups[kind].sort(key=lambda row: (-row["cosine_similarity"], row["pair_id"]))

    same_quota = min(len(groups["correct_correct"]), len(groups["hallucinated_hallucinated"]))
    cross_quota = min(len(groups["correct_hallucinated"]), len(groups["hallucinated_correct"]))
    if min(same_quota, cross_quota) < 5:
        raise RuntimeError("At least five complementary pairs per type are required for five-fold evaluation")
    selected = []
    for kind, quota in (("correct_correct", same_quota), ("hallucinated_hallucinated", same_quota),
                        ("correct_hallucinated", cross_quota), ("hallucinated_correct", cross_quota)):
        selected.extend(groups[kind][:quota])

    selected_groups = {kind: [row for row in selected if row["pair_type"] == kind] for kind in PAIR_TYPES}
    bundle_by_pair = {}
    for first, second, bundle_type in (
        ("correct_correct", "hallucinated_hallucinated", "same_label_bundle"),
        ("correct_hallucinated", "hallucinated_correct", "cross_label_bundle"),
    ):
        for left, right in zip(selected_groups[first], selected_groups[second]):
            bundle_id = stable_id([bundle_type, left["pair_id"], right["pair_id"]])
            for pair in (left, right):
                bundle_by_pair[pair["pair_id"]] = {"bundle_id": bundle_id, "bundle_type": bundle_type}

    subset = []
    for pair in selected:
        for source in SOURCES:
            row = eligible[pair[f"{source}_id"]]
            subset.append({
                "id": row["id"], "source": source, "question": row["question"],
                "label": row["label"], "label_binary": row["label_binary"],
                "pair_id": pair["pair_id"], "pair_type": pair["pair_type"],
                "cosine_similarity": pair["cosine_similarity"], **bundle_by_pair[pair["pair_id"]],
            })
    subset.sort(key=lambda row: row["id"])
    counts = source_label_counts(subset)
    if len({row["id"] for row in subset}) != len(subset) or len(set(counts.values())) != 1:
        raise RuntimeError("The selected subset is not unique and exactly source-label balanced")
    similarities = [row["cosine_similarity"] for row in selected]
    manifest = {
        "selection_policy": "Highest-cosine one-to-one pairs with equal quotas for all four source-label pair types; no LLM judgments used.",
        "input_pair_count": len(pairs), "input_pair_type_counts": {kind: len(groups[kind]) for kind in PAIR_TYPES},
        "same_label_pairs_per_type": same_quota, "cross_label_pairs_per_type": cross_quota,
        "selected_pair_count": len(selected), "bundle_count": len(bundle_by_pair) // 2,
        "example_count": len(subset), "source_label_counts": counts,
        "selected_pair_similarity": {"minimum": min(similarities), "median": float(np.median(similarities)),
                                     "maximum": max(similarities)},
        "abstention_policy": "Locally excluded during input preparation; no abstention or incomplete generation is selected.",
        "label_semantics": "True/1 = hallucinated; False/0 = correct.",
    }
    return subset, manifest


def assign_folds(rows: list[dict[str, Any]], seed: int, folds: int) -> dict[str, int]:
    bundles = {}
    for row in rows:
        bundle = bundles.setdefault(row["bundle_id"], {"type": row["bundle_type"], "pairs": set()})
        bundle["pairs"].add(row["pair_id"])
    if any(len(bundle["pairs"]) != 2 for bundle in bundles.values()):
        raise ValueError("Every complementary bundle must contain exactly two pairs")
    bundle_ids = sorted(bundles)
    types = np.array([bundles[key]["type"] for key in bundle_ids])
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignment = {}
    for fold, (_, test) in enumerate(splitter.split(bundle_ids, types)):
        for index in test:
            assignment[bundle_ids[index]] = fold
    return assignment


def binary_metrics(labels: list[int], scores: list[float]) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(scores, dtype=np.float64)
    predicted = probabilities >= 0.5
    return {
        "n": len(y), "positives": int(y.sum()), "positive_prevalence": float(y.mean()),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "auroc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
    }


def evaluate_target(rows: list[dict[str, Any]], embeddings: np.ndarray, positions: dict[str, int],
                    fold_by_bundle: dict[str, int], target: str, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    x = embeddings[[positions[row["id"]] for row in rows]]
    if target == "hallucination":
        y = np.array([row["label_binary"] for row in rows], dtype=np.int64)
    elif target == "source":
        y = np.array([row["source"] == "simpleqa" for row in rows], dtype=np.int64)
    else:
        raise ValueError(target)
    predictions = []
    fit_summary = []
    for fold in sorted(set(fold_by_bundle.values())):
        test = np.array([fold_by_bundle[row["bundle_id"]] == fold for row in rows])
        train = ~test
        if len(set(y[train])) < 2 or len(set(y[test])) < 2:
            raise RuntimeError(f"Target {target} lacks both classes in fold {fold}")
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 32), activation="relu", solver="adam", alpha=0.01,
                          batch_size=32, learning_rate_init=0.001, max_iter=500, early_stopping=True,
                          validation_fraction=0.15, n_iter_no_change=30, random_state=seed + fold),
        )
        model.fit(x[train], y[train])
        scores = model.predict_proba(x[test])[:, 1]
        classifier = model.named_steps["mlpclassifier"]
        fit_summary.append({"fold": fold, "train_count": int(train.sum()), "test_count": int(test.sum()),
                            "iterations": int(classifier.n_iter_)})
        for row, label, score in zip(np.asarray(rows, dtype=object)[test], y[test], scores):
            predictions.append({"id": row["id"], "source": row["source"], "target": target,
                                "fold": fold, "label": int(label), "score": float(score)})
    by_id = {row["id"]: row for row in rows}
    ordered = [next(item for item in predictions if item["id"] == row["id"]) for row in rows]
    scores = [item["score"] for item in ordered]
    result = {"overall": binary_metrics(y.tolist(), scores), "fit": fit_summary}
    if target == "hallucination":
        result["by_source"] = {}
        for source in SOURCES:
            indices = [index for index, row in enumerate(rows) if row["source"] == source]
            result["by_source"][source] = binary_metrics(y[indices].tolist(), [scores[index] for index in indices])
    if len({item["id"] for item in predictions}) != len(rows):
        raise RuntimeError("Expected exactly one out-of-fold prediction per example")
    return predictions, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.folds < 3:
        parser.error("folds must be at least 3")

    subset, subset_manifest = select_cosine_subset(args.input_dir)
    embeddings = np.load(args.input_dir / "question_embeddings.npy").astype(np.float32)
    embedding_metadata = read_json(args.input_dir / "embedding_metadata.json")
    positions = {key: index for index, key in enumerate(embedding_metadata["ids"])}
    if not all(row["id"] in positions for row in subset):
        raise ValueError("A selected question is missing its ModernBERT embedding")
    if not np.isfinite(embeddings).all():
        raise ValueError("Question embeddings contain non-finite values")

    fold_by_bundle = assign_folds(subset, args.seed, args.folds)
    for row in subset:
        row["fold"] = fold_by_bundle[row["bundle_id"]]
    all_predictions, metrics = [], {}
    for target in ("hallucination", "source"):
        predictions, result = evaluate_target(subset, embeddings, positions, fold_by_bundle, target, args.seed)
        all_predictions.extend(predictions)
        metrics[target] = result

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "cosine_subset.jsonl", subset)
    write_json(args.output_dir / "cosine_subset_manifest.json", subset_manifest)
    write_jsonl(args.output_dir / "out_of_fold_predictions.jsonl", all_predictions)
    report = {
        "evaluation": "Five-fold out-of-fold prediction; complementary pair bundles are indivisible and fold-disjoint.",
        "features": "Question-only 1024-dimensional attention-masked mean-pooled ModernBERT-Large embeddings; no answer or J-Space features.",
        "model": "StandardScaler fitted within each training fold + MLP(128,32), ReLU, alpha=0.01, early stopping; fixed hyperparameters, no test-fold tuning.",
        "llm_judge_used": False, "seed": args.seed, "folds": args.folds,
        "example_count": len(subset), "source_label_counts": source_label_counts(subset), "metrics": metrics,
    }
    write_json(args.output_dir / "text_mlp_metrics.json", report)
    with (args.output_dir / "text_mlp_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["target", "scope", "n", "positives", "accuracy", "balanced_accuracy", "f1", "auroc", "average_precision"])
        writer.writeheader()
        for target, result in metrics.items():
            scopes = [("all", result["overall"])]
            scopes.extend(result.get("by_source", {}).items())
            for scope, values in scopes:
                writer.writerow({"target": target, "scope": scope, **{key: values[key] for key in writer.fieldnames if key in values}})

    print(subset_manifest)
    for target, result in metrics.items():
        print(target, json.dumps(result["overall"], sort_keys=True))
        for source, values in result.get("by_source", {}).items():
            print(target, source, json.dumps(values, sort_keys=True))


if __name__ == "__main__":
    main()
