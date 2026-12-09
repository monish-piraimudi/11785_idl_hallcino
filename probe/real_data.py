"""Loads a real Hallucinot collection export (schema_version "remote-jspace-1", the format
Monish's collection runs produce) into the same (row, feature_dim, num_layers) shape
`probe.mock_data.MockDataset` uses, restricted to a chosen layer-selection strategy from
`probe.layers`.

Per-token features are the top-k readout diagnostic actually saved by that collector --
*not* the dense j_transport vector `probe/README.md` originally mapped to (dense transports
were deliberately not saved; see the run's manifest.json `features` block). For each
selected layer: `top_scores` (top-k, k=20), `softmax_entropy`, `top_score_margin` ->
22 features/layer, matching the 11/29/2026 planning doc's worked example exactly.

Labels, `label_mode="prefix"` (the default): for a hallucinated answer, every row from the
very first generated token through the onset of the first contradicted/unsupported claim is
labeled 1 -- not just the single onset row. Rows after the claim begins are dropped
entirely (the answer has already committed its factual error by then; scoring those rows
either way wouldn't measure early detection). For a non-hallucinated answer, every row is
labeled 0, unchanged. The reasoning: the deployment goal is an early-warning buffer, not
catching the exact instant, so the model should be rewarded for flagging risk anywhere
along the trajectory leading into the lie, not only in the single token right before it --
while still never seeing the "obviously already wrong" tokens that come after, which is
what made `position_invariant` below an easier, more circular task than this one.

The claim's character span comes from `judges/<id>.json`'s `result.claims[]`; it is mapped
to a token row via `records/<id>.json`'s per-token `char_start`/`char_end`/`predictor_row`
fields. Both files exist for every cleanly-judged example in the run this was developed
against, despite `index.json`'s own `Answer.hallucinated_tokens` field being null
everywhere -- that field appears to be reserved for a *separate* human-labeling pass, not
the judge's own claim spans, and earlier text equating "that field is empty" with "no span
data exists" was wrong.

`label_mode="position_invariant"` is kept for comparison: the whole-answer judge verdict
broadcast to every generated token, including ones after the claim already happened. This
was the original approach built here (matching the Nov 30 2026 email thread's documented
decision to abandon prefix-based labeling for lack of data) before the span data above was
found; it's demonstrably an easier, more circular task (post-onset rows already have the
false claim in context) and should not be read as a measure of early detection.

A label is only trusted when `Answer.judge_status == "completed"` and
`Answer.judge_error_kind is None`.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as load_safetensors_bytes

from .layers import select_layers

TOP_K = 20
FEATURE_DIM = TOP_K + 2  # top_scores (20) + softmax_entropy (1) + top_score_margin (1)

# This run's own judge rubric (manifest.json config.judge), confirmed by direct inspection of
# a real export -- NOT hallucinot/judge.py's generic CORRECT/INCORRECT/NOT_ATTEMPTED/UNCERTAIN
# vocabulary, which does not appear anywhere in this data. Observed grade distribution across
# the 5332-example Nov-19 run: correct=2679, abstain=604, insufficient_reference=430,
# uncertain=368, hallucinated=356, no_response=29. "uncertain" and "insufficient_reference" are
# excluded (ambiguous verdict, not a clean binary label), matching CLASSIFIER_DESIGN.md's
# guidance to adjudicate or exclude rather than guess.
GRADE_TO_LABEL = {
    "hallucinated": 1.0,
    "correct": 0.0,
    "abstain": 0.0,
    "no_response": 0.0,
}


@dataclass
class RealDataset:
    features: torch.Tensor  # (N, FEATURE_DIM, num_layers)
    labels: torch.Tensor  # (N,)
    prompt_ids: torch.Tensor  # (N,): which example each row came from, 0-based per load_run call
    token_positions: torch.Tensor  # (N,): position within the example's generated sequence
    example_ids: list[str]  # index i -> the example id for prompt_id == i
    layers: tuple[int, ...]  # the selected transformer layer indices, in feature order
    n_skipped_unlabeled: int  # examples excluded for missing/inconsistent judge labels


class _DirectorySource:
    def __init__(self, root: Path):
        self.root = root

    def read_json(self, relpath: str) -> Any:
        return json.loads((self.root / relpath).read_text(encoding="utf-8"))

    def read_text(self, relpath: str) -> str:
        return (self.root / relpath).read_text(encoding="utf-8")

    def exists(self, relpath: str) -> bool:
        return (self.root / relpath).exists()

    def read_safetensors(self, relpath: str) -> dict[str, torch.Tensor]:
        from safetensors.torch import load_file

        return load_file(str(self.root / relpath))


class _ZipSource:
    """Reads an unextracted collection export zip directly (these runs are multi-GB)."""

    def __init__(self, zip_path: Path):
        self._zip = zipfile.ZipFile(zip_path)
        names = self._zip.namelist()
        # Exports are a single top-level run-id directory; detect its prefix.
        top_level = {name.split("/", 1)[0] for name in names if "/" in name}
        if len(top_level) != 1:
            raise ValueError(f"{zip_path}: expected one top-level run directory, found {sorted(top_level)}")
        self._prefix = next(iter(top_level)) + "/"

    def _member(self, relpath: str) -> bytes:
        return self._zip.read(self._prefix + relpath)

    def read_json(self, relpath: str) -> Any:
        return json.loads(self._member(relpath).decode("utf-8"))

    def read_text(self, relpath: str) -> str:
        return self._member(relpath).decode("utf-8")

    def exists(self, relpath: str) -> bool:
        try:
            self._zip.getinfo(self._prefix + relpath)
            return True
        except KeyError:
            return False

    def read_safetensors(self, relpath: str) -> dict[str, torch.Tensor]:
        return load_safetensors_bytes(self._member(relpath))


def _open_run(run_dir: str | Path):
    path = Path(run_dir)
    if path.is_dir():
        return _DirectorySource(path)
    if path.suffix == ".zip":
        return _ZipSource(path)
    raise ValueError(f"{path}: expected an extracted run directory or a .zip export")


_BINARY_CLEAN_FILE = "binary_clean_labels.jsonl"
_BINARY_CLEAN_GRADE_TO_LABEL = {"hallucinated": 1.0, "correct": 0.0}

# Onset rows Claude read and judged by hand (not from either automated judge -- see
# scripts/.. one-off build, Dec 2026) for every SimpleQA example in the binary_clean export:
# `classification` is carried over verbatim from binary_clean_labels.jsonl (trusted, not
# re-judged), `onset_row` is the predictor row of the first token of the first
# false/unsupported claim, found by reading each answer directly against its reference
# rather than reusing either judge's claim spans. `onset_row` is null both for "correct"
# examples (no truncation needed) and for "hallucinated" examples Claude judged too
# ambiguous/garbled to confidently place an onset in (~17% of the hallucinated subset) --
# those are skipped under label_mode="prefix", not guessed at.
_CLAUDE_ONSET_FILE = Path(__file__).resolve().parents[1] / "hallucinot" / "data" / "simpleqa_onset_labels.jsonl"
_CLAUDE_ONSET_GRADE_TO_LABEL = {"hallucinated": 1.0, "correct": 0.0}


def _load_claude_onset_labels() -> dict[str, dict[str, Any]]:
    """id -> {"label": 0.0/1.0, "onset_row": int | None}. Covers only the SimpleQA subset of
    the binary_clean export (see module docstring on `_CLAUDE_ONSET_FILE`); callers must not
    use this `label_source` on non-SimpleQA examples or examples missing from this file."""
    if not _CLAUDE_ONSET_FILE.exists():
        raise ValueError(f"label_source='claude_onset' requires {_CLAUDE_ONSET_FILE}, which does not exist")
    labels: dict[str, dict[str, Any]] = {}
    for line in _CLAUDE_ONSET_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grade = row.get("classification")
        if grade not in _CLAUDE_ONSET_GRADE_TO_LABEL:
            raise ValueError(f"{_CLAUDE_ONSET_FILE}: unexpected classification {grade!r} for id {row.get('id')!r}")
        labels[row["id"]] = {"label": _CLAUDE_ONSET_GRADE_TO_LABEL[grade], "onset_row": row.get("onset_row")}
    return labels


def _claude_onset_label_and_row(
    claude_onset_labels: dict[str, dict[str, Any]], entry: dict[str, Any], example_id: str
) -> tuple[float, int | None]:
    """Raises clearly on misuse: an example missing from the claude_onset file, or one whose
    `source` isn't `"simpleqa"` (the only subset this label file covers)."""
    if entry.get("source") != "simpleqa":
        raise ValueError(
            f"{example_id}: label_source='claude_onset' only covers SimpleQA examples, but this "
            f"example's source is {entry.get('source')!r}"
        )
    claude_entry = claude_onset_labels.get(example_id)
    if claude_entry is None:
        raise ValueError(
            f"{example_id}: label_source='claude_onset' requires every SimpleQA example to appear in "
            f"{_CLAUDE_ONSET_FILE}, but this id is missing from it"
        )
    return claude_entry["label"], claude_entry["onset_row"]


def _load_binary_clean_labels(source: Any) -> dict[str, float]:
    """A re-judged, full-coverage binary relabeling (see binary_clean_manifest.json's
    label_policy): every example gets correct/hallucinated, no abstain/uncertain/
    insufficient_reference buckets, and -- unlike the original judge -- refusals and empty
    answers are explicitly scored correct ("they make no factual assertion"), not
    hallucinated. This disagrees with the original per-example judge on ~32% of examples."""
    labels: dict[str, float] = {}
    for line in source.read_text(_BINARY_CLEAN_FILE).splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grade = row.get("classification")
        if grade not in _BINARY_CLEAN_GRADE_TO_LABEL:
            raise ValueError(f"{_BINARY_CLEAN_FILE}: unexpected classification {grade!r} for id {row.get('id')!r}")
        labels[row["id"]] = _BINARY_CLEAN_GRADE_TO_LABEL[grade]
    return labels


def _clean_label(answer: dict[str, Any]) -> float | None:
    """None means "do not trust this example's label" (never judged, or judged but flagged
    by the collector's own consistency check) -- not "assume non-hallucination"."""
    if answer.get("judge_status") != "completed":
        return None
    if answer.get("judge_error_kind") is not None:
        return None
    return GRADE_TO_LABEL.get(answer.get("judge"))


def _layer_feature_positions(layer_indices: torch.Tensor, layers: tuple[int, ...]) -> list[int]:
    available = {layer: position for position, layer in enumerate(layer_indices.tolist())}
    missing = [layer for layer in layers if layer not in available]
    if missing:
        raise ValueError(f"trajectory is missing requested layers {missing}; has {sorted(available)}")
    return [available[layer] for layer in layers]


def _claim_onset_row(source: Any, entry: dict[str, Any], example_id: str) -> int:
    """Predictor row of the first token whose character span overlaps the earliest
    contradicted/unsupported claim -- the first token that is (part of) the lie."""
    judge = source.read_json(entry["judge_file"])
    claims = (judge.get("result") or {}).get("claims") or []
    bad_starts = [
        claim["start"]
        for claim in claims
        if claim.get("classification") != "supported_correct" and claim.get("start") is not None
    ]
    if not bad_starts:
        raise ValueError(f"{example_id}: judged hallucinated but has no contradicted/unsupported claim span")
    claim_start = min(bad_starts)

    records = source.read_json(entry["Answer"]["token_directory"])
    for token in records["tokens"]:
        char_end = token.get("char_end")
        if char_end is not None and char_end > claim_start:
            return token["predictor_row"]
    raise ValueError(f"{example_id}: no token span overlaps claim start offset {claim_start}")


_COMPUTE_ONSET_FROM_CLAIM_SPAN = -1  # sentinel for `onset_row`: derive via `_claim_onset_row`


def _apply_label_mode(
    feat: torch.Tensor,
    label: float,
    label_mode: str,
    source: Any,
    entry: dict[str, Any],
    example_id: str,
    *,
    onset_row: int | None = _COMPUTE_ONSET_FROM_CLAIM_SPAN,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`feat` has the token/position axis first (shape (T, ...)). Returns the feature rows
    actually usable under `label_mode`, and their per-row labels.

    `onset_row`: `_COMPUTE_ONSET_FROM_CLAIM_SPAN` (default, used by `label_source` in
    {"judge", "binary_clean"}) derives the onset from the original judge's claim span via
    `_claim_onset_row`. Any other value is used directly without re-deriving it --
    `label_source="claude_onset"` passes its own precomputed onset row, or `None` if that
    example's onset couldn't be confidently placed (raises below, same as a missing claim
    span, so callers can skip it the same way)."""
    num_tokens = feat.shape[0]
    if label_mode == "position_invariant":
        return feat, torch.full((num_tokens,), label)
    if label_mode != "prefix":
        raise ValueError(f"unknown label_mode {label_mode!r}; expected 'position_invariant' or 'prefix'")
    if label == 0.0:
        return feat, torch.zeros(num_tokens)
    if onset_row == _COMPUTE_ONSET_FROM_CLAIM_SPAN:
        onset = _claim_onset_row(source, entry, example_id)
    elif onset_row is None:
        raise ValueError(f"{example_id}: no onset row available for this hallucinated example")
    else:
        onset = onset_row
    if onset >= num_tokens:
        raise ValueError(f"{example_id}: claim onset row {onset} is out of range for {num_tokens} saved rows")
    return feat[: onset + 1], torch.ones(onset + 1)


def load_run(
    run_dir: str | Path,
    strategy: str,
    *,
    split: str | None = None,
    n_layers: int = 48,
    seed: int = 0,
    k: int | None = None,
    label_mode: str = "prefix",
    label_source: str = "judge",
    source_filter: str | None = None,
) -> RealDataset:
    """`strategy` is one of `probe.layers.LAYER_STRATEGIES` (`"intermediate_late"` for
    Ablation 3). `split`, if given, restricts to one of the run's own `index.json` splits
    ("train"/"val"/"test") instead of re-splitting here -- the run's split is by question,
    which this loader has no way to redo safely post hoc. `k` only applies to the "random"
    strategy; pass it to match another strategy's layer count for a controlled comparison.
    `label_mode`: `"prefix"` (default, see module docstring) or `"position_invariant"`.
    `label_source`: `"judge"` (default, per-example Answer.judge/judge_status/judge_error_kind),
    `"binary_clean"` (the full-coverage re-judged labels in binary_clean_labels.jsonl, which
    fixes the original judge's refusals-counted-as-hallucinated issue -- see
    `_load_binary_clean_labels`), or `"claude_onset"` (SimpleQA-only: classification from the
    binary_clean re-judge, onset row hand-placed by reading each answer directly -- see
    `_load_claude_onset_labels`; raises on any non-SimpleQA example or one missing from that
    file, rather than silently skipping a misuse -- pass `source_filter="simpleqa"` to restrict
    the run to SimpleQA examples up front instead of hitting that error). `label_mode="prefix"`
    with `label_source="binary_clean"` still needs the *original* judge's claim spans to find
    the onset row, so only the subset of newly-hallucinated examples that originally judge
    also flagged a contradicted claim for will have a usable prefix; others are skipped
    (counted in `n_skipped_unlabeled`) -- `label_source="claude_onset"` skips the same way for
    hallucinated examples Claude judged too ambiguous to place an onset in. `source_filter`,
    if given, restricts to examples whose `source` field equals it (e.g. `"simpleqa"` or
    `"easyballqa"`), applied before anything else."""
    source = _open_run(run_dir)
    layers = select_layers(strategy, n_layers=n_layers, seed=seed, k=k)
    index = source.read_json("index.json")

    examples: dict[str, Any] = index["examples"]
    if source_filter is not None:
        examples = {eid: entry for eid, entry in examples.items() if entry.get("source") == source_filter}
    if split is not None:
        wanted = set(index["splits"][split])
        examples = {example_id: entry for example_id, entry in examples.items() if example_id in wanted}

    if label_source == "binary_clean":
        binary_clean_labels = _load_binary_clean_labels(source)
    elif label_source == "claude_onset":
        claude_onset_labels = _load_claude_onset_labels()
    elif label_source != "judge":
        raise ValueError(f"unknown label_source {label_source!r}; expected 'judge', 'binary_clean', or 'claude_onset'")

    features_by_example: list[torch.Tensor] = []
    labels_by_example: list[torch.Tensor] = []
    positions_by_example: list[torch.Tensor] = []
    kept_ids: list[str] = []
    n_skipped = 0

    for example_id, entry in examples.items():
        onset_row = _COMPUTE_ONSET_FROM_CLAIM_SPAN
        if label_source == "binary_clean":
            label = binary_clean_labels.get(example_id)
        elif label_source == "claude_onset":
            label, onset_row = _claude_onset_label_and_row(claude_onset_labels, entry, example_id)
        else:
            label = _clean_label(entry["Answer"])
        if label is None:
            n_skipped += 1
            continue

        tensors = source.read_safetensors(entry["trajectory_file"])
        layer_rows = _layer_feature_positions(tensors["jspace.layer_indices"], layers)

        top_scores = tensors["jspace.top_scores"][layer_rows, :, :].float()  # (L, T, 20)
        entropy = tensors["jspace.softmax_entropy"][layer_rows, :].float()  # (L, T)
        margin = tensors["jspace.top_score_margin"][layer_rows, :].float()  # (L, T)
        feat = torch.cat([top_scores, entropy.unsqueeze(-1), margin.unsqueeze(-1)], dim=-1)  # (L, T, 22)
        if not torch.isfinite(feat).all():
            raise ValueError(f"{example_id}: trajectory features contain NaN or infinity")
        feat = feat.permute(1, 2, 0)  # (T, 22, L): matches MLPProbe's (batch, feature_dim, num_layers)
        try:
            feat, labels = _apply_label_mode(feat, label, label_mode, source, entry, example_id, onset_row=onset_row)
        except ValueError:
            if label_mode == "prefix" and label_source in ("binary_clean", "claude_onset"):
                # No usable onset for this newly-hallucinated example under this label_source
                # (original judge graded it differently, or Claude judged it too ambiguous to
                # place) -- skip rather than crash the run.
                n_skipped += 1
                continue
            raise
        num_tokens = feat.shape[0]

        features_by_example.append(feat)
        labels_by_example.append(labels)
        positions_by_example.append(torch.arange(num_tokens))
        kept_ids.append(example_id)

    if not features_by_example:
        raise ValueError(
            f"{run_dir}: no examples have a clean judge label (judge_status == 'completed' and "
            f"no judge_error_kind); skipped {n_skipped} unlabeled or flagged-inconsistent "
            "examples. Real judge labels are not usable in this run yet -- see docs/RESEARCH_NOTES.md "
            "or ask for a re-judged export before training."
        )

    prompt_ids = torch.cat(
        [torch.full((f.shape[0],), i, dtype=torch.long) for i, f in enumerate(features_by_example)]
    )
    return RealDataset(
        features=torch.cat(features_by_example, dim=0),
        labels=torch.cat(labels_by_example, dim=0),
        prompt_ids=prompt_ids,
        token_positions=torch.cat(positions_by_example, dim=0),
        example_ids=kept_ids,
        layers=layers,
        n_skipped_unlabeled=n_skipped,
    )


def load_run_final_layer_baseline(
    run_dir: str | Path,
    *,
    split: str | None = None,
    label_mode: str = "prefix",
    label_source: str = "judge",
    source_filter: str | None = None,
) -> RealDataset:
    """A non-J-space baseline: the model's ordinary final-layer output (`output_baseline.*`),
    no Jacobian-lens transform at all. Same 22-feature-per-position construction as
    `load_run` (top-20 scores, softmax entropy, top-score margin), but there is only one
    "layer" by construction (the final decoder block's own output head), so `layers=(47,)`
    here just labels it as the lens target block, not a selected source layer. This is the
    natural answer to "is J-space doing anything a plain confidence/entropy signal from the
    model's own output wouldn't already give you" -- the Baseline 2 (entropy) / Baseline 3
    (raw hidden states) comparisons from the 10/20/2026 meeting notes, which were never
    implemented against real data until now."""
    source = _open_run(run_dir)
    index = source.read_json("index.json")
    final_layer = index["layers"]["final_output_baseline"]

    examples: dict[str, Any] = index["examples"]
    if source_filter is not None:
        examples = {eid: entry for eid, entry in examples.items() if entry.get("source") == source_filter}
    if split is not None:
        wanted = set(index["splits"][split])
        examples = {example_id: entry for example_id, entry in examples.items() if example_id in wanted}

    if label_source == "binary_clean":
        binary_clean_labels = _load_binary_clean_labels(source)
    elif label_source == "claude_onset":
        claude_onset_labels = _load_claude_onset_labels()
    elif label_source != "judge":
        raise ValueError(f"unknown label_source {label_source!r}; expected 'judge', 'binary_clean', or 'claude_onset'")

    features_by_example: list[torch.Tensor] = []
    labels_by_example: list[torch.Tensor] = []
    positions_by_example: list[torch.Tensor] = []
    kept_ids: list[str] = []
    n_skipped = 0

    for example_id, entry in examples.items():
        onset_row = _COMPUTE_ONSET_FROM_CLAIM_SPAN
        if label_source == "binary_clean":
            label = binary_clean_labels.get(example_id)
        elif label_source == "claude_onset":
            label, onset_row = _claude_onset_label_and_row(claude_onset_labels, entry, example_id)
        else:
            label = _clean_label(entry["Answer"])
        if label is None:
            n_skipped += 1
            continue

        tensors = source.read_safetensors(entry["trajectory_file"])
        top_scores = tensors["output_baseline.top_scores"].float()  # (T, 20)
        entropy = tensors["output_baseline.softmax_entropy"].float()  # (T,)
        margin = tensors["output_baseline.top_score_margin"].float()  # (T,)
        feat = torch.cat([top_scores, entropy.unsqueeze(-1), margin.unsqueeze(-1)], dim=-1)  # (T, 22)
        if not torch.isfinite(feat).all():
            raise ValueError(f"{example_id}: output_baseline features contain NaN or infinity")
        feat = feat.unsqueeze(-1)  # (T, 22, 1): one "layer" for MLPProbe's shape convention
        try:
            feat, labels = _apply_label_mode(feat, label, label_mode, source, entry, example_id, onset_row=onset_row)
        except ValueError:
            if label_mode == "prefix" and label_source in ("binary_clean", "claude_onset"):
                n_skipped += 1
                continue
            raise
        num_tokens = feat.shape[0]

        features_by_example.append(feat)
        labels_by_example.append(labels)
        positions_by_example.append(torch.arange(num_tokens))
        kept_ids.append(example_id)

    if not features_by_example:
        raise ValueError(f"{run_dir}: no examples have a clean judge label; skipped {n_skipped}")

    prompt_ids = torch.cat(
        [torch.full((f.shape[0],), i, dtype=torch.long) for i, f in enumerate(features_by_example)]
    )
    return RealDataset(
        features=torch.cat(features_by_example, dim=0),
        labels=torch.cat(labels_by_example, dim=0),
        prompt_ids=prompt_ids,
        token_positions=torch.cat(positions_by_example, dim=0),
        example_ids=kept_ids,
        layers=(final_layer,),
        n_skipped_unlabeled=n_skipped,
    )
