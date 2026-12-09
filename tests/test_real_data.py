import json
import zipfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import probe.real_data as real_data
from probe.real_data import FEATURE_DIM, load_run, load_run_final_layer_baseline

N_LAYERS = 6
TOP_K = 20


def _trajectory_tensors(num_tokens: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "jspace.layer_indices": torch.arange(N_LAYERS, dtype=torch.int64),
        "jspace.top_scores": torch.randn(N_LAYERS, num_tokens, TOP_K, generator=generator),
        "jspace.softmax_entropy": torch.rand(N_LAYERS, num_tokens, generator=generator),
        "jspace.top_score_margin": torch.rand(N_LAYERS, num_tokens, generator=generator),
        "output_baseline.top_scores": torch.randn(num_tokens, TOP_K, generator=generator),
        "output_baseline.softmax_entropy": torch.rand(num_tokens, generator=generator),
        "output_baseline.top_score_margin": torch.rand(num_tokens, generator=generator),
    }


def _write_example(
    root: Path,
    example_id: str,
    answer: dict,
    num_tokens: int,
    seed: int,
    *,
    claim_start: int | None = None,
    claim_classification: str = "contradicted_incorrect",
) -> dict:
    """`claim_start`, if given, writes a judges.json + records.json pair with one bad claim
    starting at that character offset, with one token per 5 characters (token i spans chars
    [5i, 5i+5)) -- only needed for examples whose label_mode="prefix" onset will actually be
    looked up (i.e. hallucinated-labeled ones)."""
    trajectory_file = f"trajectories/{example_id}.safetensors"
    (root / "trajectories").mkdir(parents=True, exist_ok=True)
    save_file(_trajectory_tensors(num_tokens, seed), str(root / trajectory_file))
    entry = {"id": example_id, "trajectory_file": trajectory_file, "Answer": dict(answer)}

    if claim_start is not None:
        judge_file = f"judges/{example_id}.json"
        records_file = f"records/{example_id}.json"
        (root / "judges").mkdir(parents=True, exist_ok=True)
        (root / "records").mkdir(parents=True, exist_ok=True)
        (root / judge_file).write_text(
            json.dumps({"result": {"claims": [{"start": claim_start, "classification": claim_classification}]}}),
            encoding="utf-8",
        )
        tokens = [
            {"predictor_row": row, "char_start": row * 5, "char_end": row * 5 + 5} for row in range(num_tokens)
        ]
        (root / records_file).write_text(json.dumps({"tokens": tokens}), encoding="utf-8")
        entry["judge_file"] = judge_file
        entry["Answer"]["token_directory"] = records_file
    return entry


@pytest.fixture
def run_dir(tmp_path) -> Path:
    examples = {
        "labeled-incorrect": _write_example(
            tmp_path,
            "labeled-incorrect",
            {"judge": "hallucinated", "judge_status": "completed", "judge_error_kind": None},
            num_tokens=4,
            seed=0,
            claim_start=10,  # token spans: [0,5) [5,10) [10,15) [15,20) -> onset row 2
        ),
        "labeled-correct": _write_example(
            tmp_path,
            "labeled-correct",
            {"judge": "correct", "judge_status": "completed", "judge_error_kind": None},
            num_tokens=3,
            seed=1,
        ),
        "never-judged": _write_example(
            tmp_path,
            "never-judged",
            {"judge": None, "judge_status": None, "judge_error_kind": None},
            num_tokens=5,
            seed=2,
        ),
        "flagged-inconsistent": _write_example(
            tmp_path,
            "flagged-inconsistent",
            {"judge": "correct", "judge_status": "completed", "judge_error_kind": "inconsistent"},
            num_tokens=2,
            seed=3,
        ),
    }
    index = {
        "examples": examples,
        "splits": {"train": ["labeled-incorrect", "never-judged", "flagged-inconsistent"], "val": ["labeled-correct"]},
        "layers": {"final_output_baseline": N_LAYERS + 1},
    }
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return tmp_path


def test_load_run_keeps_only_cleanly_labeled_examples(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS)
    assert sorted(data.example_ids) == ["labeled-correct", "labeled-incorrect"]
    assert data.n_skipped_unlabeled == 2


def test_load_run_respects_split_filter(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS, split="val")
    assert data.example_ids == ["labeled-correct"]


def test_load_run_feature_shape_matches_strategy_layer_count(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS)
    assert data.features.shape[1] == FEATURE_DIM
    assert data.features.shape[2] == len(data.layers)
    assert data.layers == tuple(sorted(data.layers))


def test_load_run_raises_when_nothing_is_cleanly_labeled(tmp_path):
    examples = {
        "never-judged": _write_example(
            tmp_path,
            "never-judged",
            {"judge": None, "judge_status": None, "judge_error_kind": None},
            num_tokens=3,
            seed=0,
        ),
    }
    index = {"examples": examples, "splits": {"train": ["never-judged"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="no examples have a clean judge label"):
        load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS)


def test_load_run_accepts_an_unextracted_zip_export(run_dir, tmp_path):
    zip_path = tmp_path.parent / "run.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in run_dir.rglob("*"):
            if path.is_file():
                archive.write(path, arcname=f"remote-run-id/{path.relative_to(run_dir)}")
    data = load_run(zip_path, "intermediate_late", n_layers=N_LAYERS)
    assert sorted(data.example_ids) == ["labeled-correct", "labeled-incorrect"]


# ---------------------------------------------------------------------------------------
# label_mode="position_invariant": whole-answer verdict broadcast to every token (kept for
# comparison against "prefix" -- see probe/real_data.py's module docstring).


def test_position_invariant_label_values_match_the_judge_grade(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS, label_mode="position_invariant")
    label_by_example = {
        example_id: data.labels[data.prompt_ids == i][0].item() for i, example_id in enumerate(data.example_ids)
    }
    assert label_by_example["labeled-incorrect"] == 1.0
    assert label_by_example["labeled-correct"] == 0.0


def test_position_invariant_every_token_in_an_example_shares_its_label(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS, label_mode="position_invariant")
    for prompt_id in data.prompt_ids.unique().tolist():
        assert data.labels[data.prompt_ids == prompt_id].unique().numel() == 1


def test_position_invariant_keeps_all_saved_rows(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS, label_mode="position_invariant")
    rows_by_example = {
        example_id: int((data.prompt_ids == i).sum()) for i, example_id in enumerate(data.example_ids)
    }
    assert rows_by_example["labeled-incorrect"] == 4  # the full saved trajectory, no truncation
    assert rows_by_example["labeled-correct"] == 3


# ---------------------------------------------------------------------------------------
# label_mode="prefix" (the default): truncate hallucinated examples at the claim onset row.


def test_prefix_truncates_hallucinated_example_at_the_claim_onset_row(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS)  # default label_mode="prefix"
    rows = int((data.prompt_ids == data.example_ids.index("labeled-incorrect")).sum())
    # claim starts at char 10, tokens span [0,5)[5,10)[10,15)[15,20) -> onset row 2 -> rows 0,1,2 kept
    assert rows == 3


def test_prefix_labels_every_kept_row_as_one_for_a_hallucinated_example(run_dir):
    # Every row from the start of the answer through the claim onset is label 1 -- not just
    # the single onset row -- to reward recognizing risk anywhere before the lie, not only
    # at the exact instant (see probe/real_data.py's module docstring).
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS)
    i = data.example_ids.index("labeled-incorrect")
    labels = data.labels[data.prompt_ids == i]
    assert labels.tolist() == [1.0, 1.0, 1.0]


def test_prefix_keeps_all_rows_for_non_hallucinated_examples(run_dir):
    data = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS)
    i = data.example_ids.index("labeled-correct")
    labels = data.labels[data.prompt_ids == i]
    assert labels.tolist() == [0.0, 0.0, 0.0]  # all 3 saved rows kept, no truncation needed


def test_prefix_raises_when_claim_has_no_span(tmp_path):
    entry = _write_example(
        tmp_path,
        "no-span",
        {"judge": "hallucinated", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=3,
        seed=0,
    )  # no claim_start -- judge_file/token_directory are absent
    entry["judge_file"] = "judges/no-span.json"
    entry["Answer"]["token_directory"] = "records/no-span.json"
    (tmp_path / "judges").mkdir(parents=True, exist_ok=True)
    (tmp_path / "records").mkdir(parents=True, exist_ok=True)
    (tmp_path / "judges/no-span.json").write_text(json.dumps({"result": {"claims": []}}), encoding="utf-8")
    (tmp_path / "records/no-span.json").write_text(json.dumps({"tokens": []}), encoding="utf-8")
    index = {"examples": {"no-span": entry}, "splits": {"train": ["no-span"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="no contradicted/unsupported claim span"):
        load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS)


def test_prefix_rejects_unknown_label_mode(run_dir):
    with pytest.raises(ValueError, match="unknown label_mode"):
        load_run(run_dir, "intermediate_late", n_layers=N_LAYERS, label_mode="bogus")


# ---------------------------------------------------------------------------------------
# label_source="binary_clean": a full-coverage re-judged label file, overriding the
# per-example Answer.judge fields entirely.


def test_binary_clean_label_source_overrides_the_original_judge_grade(tmp_path):
    # Original judge said "correct"; the re-judge says "hallucinated" -- binary_clean wins.
    entry = _write_example(
        tmp_path, "flipped", {"judge": "correct", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=3, seed=0,
    )
    index = {"examples": {"flipped": entry}, "splits": {"train": ["flipped"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "binary_clean_labels.jsonl").write_text(
        json.dumps({"id": "flipped", "classification": "hallucinated", "rationale": "re-judged"}) + "\n",
        encoding="utf-8",
    )
    data = load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS, label_mode="position_invariant",
                     label_source="binary_clean")
    assert data.labels.tolist() == [1.0, 1.0, 1.0]


def test_binary_clean_label_source_skips_examples_missing_from_the_relabel_file(tmp_path):
    entry = _write_example(
        tmp_path, "not-relabeled", {"judge": "hallucinated", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=3, seed=0,
    )
    index = {"examples": {"not-relabeled": entry}, "splits": {"train": ["not-relabeled"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "binary_clean_labels.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no examples have a clean judge label"):
        load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS, label_source="binary_clean")


# ---------------------------------------------------------------------------------------
# label_source="claude_onset": SimpleQA-only labels with a hand-placed onset row, read
# from a fixed repo file rather than either automated judge's claim spans.


@pytest.fixture
def claude_onset_file(tmp_path, monkeypatch):
    path = tmp_path / "claude_onset_labels.jsonl"
    empty_second_path = tmp_path / "claude_onset_labels_other_source.jsonl"
    empty_second_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(real_data, "_CLAUDE_ONSET_FILES", (path, empty_second_path))
    return path


def _write_claude_onset_file(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_claude_onset_label_source_truncates_at_the_precomputed_onset_row(tmp_path, claude_onset_file):
    entry = _write_example(
        tmp_path, "sqa-1", {"judge": "correct", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=5, seed=0,
    )
    entry["source"] = "simpleqa"  # no judge_file/token_directory needed -- claude_onset never reads claim spans
    index = {"examples": {"sqa-1": entry}, "splits": {"train": ["sqa-1"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_claude_onset_file(claude_onset_file, [{"id": "sqa-1", "classification": "hallucinated", "onset_row": 2}])

    data = load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS, label_source="claude_onset")
    assert data.example_ids == ["sqa-1"]
    assert data.labels.tolist() == [1.0, 1.0, 1.0]  # rows 0,1,2 kept, each labeled 1


def test_claude_onset_label_source_keeps_all_rows_for_correct_examples(tmp_path, claude_onset_file):
    entry = _write_example(
        tmp_path, "sqa-2", {"judge": "hallucinated", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=3, seed=0,
    )
    entry["source"] = "simpleqa"
    index = {"examples": {"sqa-2": entry}, "splits": {"train": ["sqa-2"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    # binary_clean reversed the original judge's "hallucinated" to "correct" -- claude_onset
    # trusts that classification verbatim, same as binary_clean would.
    _write_claude_onset_file(claude_onset_file, [{"id": "sqa-2", "classification": "correct", "onset_row": None}])

    data = load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS, label_source="claude_onset")
    assert data.labels.tolist() == [0.0, 0.0, 0.0]


def test_claude_onset_label_source_skips_hallucinated_examples_with_no_placed_onset(tmp_path, claude_onset_file):
    entry = _write_example(
        tmp_path, "sqa-ambiguous", {"judge": "hallucinated", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=3, seed=0,
    )
    entry["source"] = "simpleqa"
    index = {"examples": {"sqa-ambiguous": entry}, "splits": {"train": ["sqa-ambiguous"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_claude_onset_file(
        claude_onset_file, [{"id": "sqa-ambiguous", "classification": "hallucinated", "onset_row": None}]
    )

    with pytest.raises(ValueError, match="no examples have a clean judge label"):
        load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS, label_source="claude_onset")


def test_claude_onset_label_source_works_for_easyballqa_too(tmp_path, claude_onset_file):
    entry = _write_example(
        tmp_path, "eb-1", {"judge": "correct", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=3, seed=0,
    )
    entry["source"] = "easyballqa"
    index = {"examples": {"eb-1": entry}, "splits": {"train": ["eb-1"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    # claude_onset merges a SimpleQA file and an EasyballQA file -- an id can come from either.
    _write_claude_onset_file(claude_onset_file, [{"id": "eb-1", "classification": "correct", "onset_row": None}])

    data = load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS, label_source="claude_onset")
    assert data.example_ids == ["eb-1"]
    assert data.labels.tolist() == [0.0, 0.0, 0.0]


def test_claude_onset_label_source_raises_on_id_missing_from_the_label_file(tmp_path, claude_onset_file):
    entry = _write_example(
        tmp_path, "sqa-missing", {"judge": "correct", "judge_status": "completed", "judge_error_kind": None},
        num_tokens=3, seed=0,
    )
    entry["source"] = "simpleqa"
    index = {"examples": {"sqa-missing": entry}, "splits": {"train": ["sqa-missing"]}}
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_claude_onset_file(claude_onset_file, [])  # empty: sqa-missing isn't in it

    with pytest.raises(ValueError, match="missing from all of them"):
        load_run(tmp_path, "intermediate_late", n_layers=N_LAYERS, label_source="claude_onset")


# ---------------------------------------------------------------------------------------
# load_run_final_layer_baseline


def test_final_layer_baseline_keeps_only_cleanly_labeled_examples(run_dir):
    data = load_run_final_layer_baseline(run_dir, split="train")
    assert sorted(data.example_ids) == ["labeled-incorrect"]
    assert data.n_skipped_unlabeled == 2


def test_final_layer_baseline_feature_shape_has_exactly_one_layer(run_dir):
    data = load_run_final_layer_baseline(run_dir)
    assert data.features.shape[1] == FEATURE_DIM
    assert data.features.shape[2] == 1
    assert len(data.layers) == 1


def test_final_layer_baseline_also_truncates_at_onset_by_default(run_dir):
    jspace = load_run(run_dir, "intermediate_late", n_layers=N_LAYERS)
    baseline = load_run_final_layer_baseline(run_dir)
    jspace_label_by_id = {
        example_id: jspace.labels[jspace.prompt_ids == i].tolist() for i, example_id in enumerate(jspace.example_ids)
    }
    baseline_label_by_id = {
        example_id: baseline.labels[baseline.prompt_ids == i].tolist()
        for i, example_id in enumerate(baseline.example_ids)
    }
    assert jspace_label_by_id == baseline_label_by_id
