from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from hallucinot.data import read_input
from hallucinot.export import export_training_run
from hallucinot.lens import fit_artifact
from hallucinot.pipeline import collect_examples, load_calibration_prompts
from hallucinot.tiny import make_tiny_adapter

ROOT = Path(__file__).resolve().parents[1]


def test_judged_collection_exports_complete_trainer_schema(tmp_path: Path):
    adapter = make_tiny_adapter()
    adapter.hf_model.forced_tokens = [ord("O") + 4, ord("K") + 4, 3]
    records = read_input(ROOT / "data" / "qa" / "debug.jsonl")[:3]
    prompts, digest = load_calibration_prompts(ROOT / "data" / "calibration" / "tiny_calibration.txt")
    artifact = fit_artifact(
        adapter, prompts, [0, 2], tmp_path / "lens.safetensors",
        dim_batch=1, max_seq_len=96, skip_first=2,
        corpus_name="tiny export fixture", corpus_sha256=digest,
    )
    raw_run = tmp_path / "raw"
    summary = collect_examples(
        adapter, artifact, records, raw_run, layer_indices=[0, 2], max_new_tokens=4, top_k=20,
    )
    assert summary == {"completed": 3, "skipped_completed": 0, "errors": 0}

    grades = ("CORRECT", "INCORRECT", "NOT_ATTEMPTED")
    with (raw_run / "judgments.jsonl").open("w", encoding="utf-8") as stream:
        for record, grade in zip(records, grades, strict=True):
            stream.write(json.dumps({
                "id": record.id, "grade": grade, "reason": "fixture", "judge_model": "fixture-judge",
                "judged_at_utc": "2026-01-01T00:00:00+00:00",
            }) + "\n")

    output = tmp_path / "exported"
    manifest = export_training_run(raw_run, output, seed=7)
    index = json.loads((output / "index.json").read_text(encoding="utf-8"))

    assert manifest["example_count"] == 3
    assert manifest["binary_label_count"] == 3
    assert index["layers"] == {"jspace": [0, 2], "final_output_baseline": 3}
    assert sum(len(ids) for ids in index["splits"].values()) == 3
    assert all(index["splits"][split] for split in ("train", "val", "test"))

    example = next(iter(index["examples"].values()))
    arrays = load_file(str(output / example["trajectory_file"]))
    token_count = arrays["generated_token_ids"].shape[0]
    assert arrays["jspace.top_scores"].shape == (2, token_count, 20)
    assert arrays["jspace.softmax_entropy"].shape == (2, token_count)
    assert arrays["jspace.top_score_margin"].shape == (2, token_count)
    assert arrays["output_baseline.top_scores"].shape == (token_count, 20)
    assert torch.isfinite(arrays["jspace.softmax_entropy"]).all()
    assert example["Answer"]["hallucinated_tokens"] is None

    labels = [json.loads(line) for line in (output / "binary_clean_labels.jsonl").read_text().splitlines()]
    assert {row["classification"] for row in labels} == {"correct", "hallucinated"}
