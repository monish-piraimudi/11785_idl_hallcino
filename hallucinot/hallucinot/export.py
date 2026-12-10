"""Convert a judged local collection into the ``remote-jspace-1`` trainer schema."""

from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from .storage import load_saved_example, read_records

GRADE_MAP = {
    "CORRECT": "correct",
    "INCORRECT": "hallucinated",
    "NOT_ATTEMPTED": "abstain",
    "UNCERTAIN": "uncertain",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run the judge before exporting")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _digest_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_json(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _stem(example_id: str) -> str:
    return hashlib.sha256(example_id.encode("utf-8")).hexdigest()[:24]


def _question_splits(records: list[dict[str, Any]], seed: int) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for record in records:
        question = " ".join(record["question"].casefold().split())
        groups.setdefault(question, []).append(record["id"])
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError("training export needs at least three distinct questions for train/validation/test splits")
    random.Random(seed).shuffle(keys)
    n_val = max(1, round(len(keys) * 0.1))
    n_test = max(1, round(len(keys) * 0.1))
    split_keys = {
        "val": keys[:n_val],
        "test": keys[n_val:n_val + n_test],
        "train": keys[n_val + n_test:],
    }
    return {
        split: sorted(example_id for key in split_keys[split] for example_id in groups[key])
        for split in ("train", "val", "test")
    }


def _source(record: dict[str, Any]) -> str:
    raw = str(record.get("source_metadata", {}).get("source", "custom"))
    lowered = raw.casefold()
    if "simpleqa" in lowered:
        return "simpleqa"
    if "easyballqa" in lowered:
        return "easyballqa"
    return lowered.replace(" ", "_") or "custom"


def _tokens(record: dict[str, Any], arrays: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    answer = record.get("answer_text") or record.get("generated_text", "")
    special = (
        arrays["is_special_token"] | arrays["is_control_token"] |
        arrays["is_eos_token"] | arrays["is_end_of_turn_token"]
    ).tolist()
    tokens = []
    cursor = 0
    for row, (token_id, piece, is_special) in enumerate(
        zip(record["generated_token_ids"], record["token_pieces"], special, strict=True)
    ):
        start = end = None
        if not is_special and piece:
            found = answer.find(piece, cursor)
            if found >= 0:
                start, end = found, found + len(piece)
                cursor = end
        tokens.append({
            "token_id": int(token_id), "answer_token_index": row, "decoded_token": piece,
            "is_special": bool(is_special), "predictor_row": row,
            "actual_token_summary_row": row, "char_start": start, "char_end": end,
        })
    return tokens


def _trajectory_arrays(
    record: dict[str, Any], arrays: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    required = {
        "readout_top_logits", "readout_softmax_entropy", "readout_top_score_margin",
        "output_baseline_top_logits", "output_baseline_softmax_entropy", "output_baseline_top_score_margin",
    }
    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(
            f"{record['id']}: collection lacks {missing}; recollect with the current collector"
        )
    top_scores = arrays["readout_top_logits"]
    if top_scores.shape[-1] != 20:
        raise ValueError(f"{record['id']}: expected top_k=20, found {top_scores.shape[-1]}; recollect with --top-k 20")
    generated = torch.tensor(record["generated_token_ids"], dtype=torch.int64)
    rows = torch.arange(len(generated), dtype=torch.int64)
    return {
        "generated_token_ids": generated,
        "actual_next_token_ids": generated.clone(),
        "actual_next_rows": rows,
        "jspace.layer_indices": torch.tensor(record["layer_indices"], dtype=torch.int64),
        "jspace.top_scores": top_scores.permute(1, 0, 2).float().contiguous(),
        "jspace.softmax_entropy": arrays["readout_softmax_entropy"].permute(1, 0).float().contiguous(),
        "jspace.top_score_margin": arrays["readout_top_score_margin"].permute(1, 0).float().contiguous(),
        "output_baseline.top_scores": arrays["output_baseline_top_logits"].float().contiguous(),
        "output_baseline.softmax_entropy": arrays["output_baseline_softmax_entropy"].float().contiguous(),
        "output_baseline.top_score_margin": arrays["output_baseline_top_score_margin"].float().contiguous(),
    }


def export_training_run(
    run_dir: str | Path, output_dir: str | Path, *, seed: int = 2026
) -> dict[str, Any]:
    """Export every judged complete example without fabricating token-level onsets."""
    source_root = Path(run_dir).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()
    records = [record for record in read_records(source_root) if record.get("status") == "complete"]
    judgments = {row["id"]: row for row in _read_jsonl(source_root / "judgments.jsonl")}
    if not records:
        raise ValueError(f"{source_root} has no completed collection records")
    missing = [record["id"] for record in records if record["id"] not in judgments]
    if missing:
        raise ValueError(f"missing judgments for {missing[:5]}; finish the judge stage before export")
    splits = _question_splits(records, seed)
    split_by_id = {example_id: split for split, ids in splits.items() for example_id in ids}
    examples: dict[str, Any] = {}
    binary_rows = []
    for record in records:
        example_id = record["id"]
        judgment = judgments[example_id]
        if judgment.get("grade") not in GRADE_MAP:
            raise ValueError(f"{example_id}: unsupported judge grade {judgment.get('grade')!r}")
        label = GRADE_MAP[judgment["grade"]]
        _source_record, source_arrays = load_saved_example(source_root, example_id)
        tokens = _tokens(record, source_arrays)
        generation = {
            "id": example_id, "status": "completed", "answer": record.get("answer_text") or record.get("generated_text", ""),
            "answer_budget_exhausted": record.get("finish_reason") == "token_budget",
            "generated_token_ids": record["generated_token_ids"], "tokens": tokens,
        }
        generation["generation_sha256"] = _digest_json(generation)
        generation_file = f"generations/{_stem(example_id)}.json"
        trajectory_file = f"trajectories/{_stem(example_id)}.safetensors"
        token_file = f"records/{_stem(example_id)}.json"
        judge_file = f"judges/{_stem(example_id)}.json"
        trajectory_path = output_root / trajectory_file
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = trajectory_path.with_name(f".{trajectory_path.name}.tmp")
        save_file(
            _trajectory_arrays(record, source_arrays), str(temporary),
            metadata={"generation_sha256": generation["generation_sha256"], "alignment": "prediction_step"},
        )
        os.replace(temporary, trajectory_path)
        trajectory_sha = _digest_bytes(trajectory_path)
        _atomic_json(output_root / generation_file, generation)
        _atomic_json(output_root / token_file, {
            "id": example_id, "generation_sha256": generation["generation_sha256"],
            "trajectory_sha256": trajectory_sha, "tokens": tokens,
        })
        judge_payload = {
            "id": example_id, "generation_sha256": generation["generation_sha256"],
            "status": "completed", "model": judgment.get("judge_model"),
            "timestamp": judgment.get("judged_at_utc"), "annotation_origin": "openrouter_sequence_judge",
            "result": {"classification": label, "confidence": None, "rationale": judgment.get("reason"), "claims": []},
        }
        _atomic_json(output_root / judge_file, judge_payload)
        answer = {
            "text": generation["answer"], "judge": label, "judge_status": "completed",
            "judge_error_kind": None, "trajectory_status": "completed", "token_directory": token_file,
            "hallucinated_tokens": None,
        }
        examples[example_id] = {
            "id": example_id, "source": _source(record), "source_id": example_id,
            "split": split_by_id[example_id], "Question": record["question"],
            "reference": record["reference_answer"], "Answer": answer,
            "generation_file": generation_file, "trajectory_file": trajectory_file,
            "trajectory_sha256": trajectory_sha, "judge_file": judge_file,
        }
        if label != "uncertain":
            binary_label = "hallucinated" if label == "hallucinated" else "correct"
            binary_rows.append({
                "id": example_id, "classification": binary_label,
                "rationale": judgment.get("reason"), "source_grade": judgment["grade"],
            })
    _atomic_jsonl(output_root / "binary_clean_labels.jsonl", binary_rows)
    run_manifest_path = source_root / "run.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.is_file() else {}
    layer_indices = records[0].get("layer_indices", [])
    final_layer = int(run_manifest.get("n_layers", max(layer_indices, default=-1) + 2)) - 1
    index = {
        "schema_version": "remote-jspace-1", "run_id": output_root.name,
        "updated_at": datetime.now(timezone.utc).isoformat(), "manifest": "export_manifest.json",
        "layers": {"jspace": layer_indices, "final_output_baseline": final_layer},
        "examples": examples, "splits": splits,
        "counts": {"examples": len(examples), "binary_labels": len(binary_rows)},
    }
    _atomic_json(output_root / "index.json", index)
    manifest = {
        "schema": "hallucinot.training-export.v1", "source_run": str(source_root),
        "source_run_compatibility_sha256": run_manifest.get("compatibility_sha256"),
        "split_seed": seed, "split_policy": "normalized-question-grouped deterministic 80/10/10 split",
        "label_policy": "OpenRouter answer-level grades; UNCERTAIN excluded; NOT_ATTEMPTED is non-hallucinated",
        "onset_policy": "No token onsets are inferred. Use position_invariant labels for fresh runs.",
        "feature_policy": "top-20 logits + full-vocabulary softmax entropy + top-two logit margin per selected layer",
        "example_count": len(examples), "binary_label_count": len(binary_rows),
    }
    _atomic_json(output_root / "export_manifest.json", manifest)
    return manifest
