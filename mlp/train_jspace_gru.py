#!/usr/bin/env python3
"""Standalone runner converted from JSpace_GRU_Handoff.ipynb.

Runs the same dataset audit, predictor-state feature extraction, causal GRU
training, validation threshold selection, test evaluation and exports without
Colab or manual notebook-cell execution. Full mode is the default.
"""

# ===== Original notebook code cell 2 =====
# ============================================================
# Imports
# ============================================================

import argparse
import json
import hashlib
import random
import collections

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from safetensors import safe_open

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)


# ============================================================
# Dataset and Output Configuration
# ============================================================

# Local CLI configuration (the original notebook path was Colab/Drive-specific).
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = (SCRIPT_DIR.parent / "dataset" / "workspace_export" / "outputs"
                / "remote-20261119T005155Z-b616a47e")
parser = argparse.ArgumentParser(description="Train/evaluate the causal J-Space GRU")
parser.add_argument("--root", default=str(DEFAULT_ROOT), help="J-Space run directory containing index.json")
parser.add_argument("--out", default=str(SCRIPT_DIR / "results"), help="Parent directory for timestamped results")
parser.add_argument("--mode", choices=("full", "smoke"), default="full")
parser.add_argument("--epochs", type=int, default=None, help="Override mode default (full=500, smoke=2)")
parser.add_argument("--batch-size", type=int, default=None, help="Override mode default (full=32, smoke=4)")
parser.add_argument("--patience", type=int, default=100, help="Stop after this many epochs without better validation answer-level AP")
parser.add_argument("--seed", type=int, default=2026)
parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
parser.add_argument("--source-filter", choices=("simpleqa", "all"), default="simpleqa",
                    help="Default simpleqa run tests within-source; use all only as a source-confounded secondary analysis")
parser.add_argument("--target", choices=("all_tokens", "preclaim_prefix"), default="all_tokens",
                    help="all_tokens copies the answer label to every answer token; preclaim_prefix uses judge claim spans")
args = parser.parse_args()

ROOT = Path(args.root).expanduser().resolve()
OUT = Path(args.out).expanduser().resolve()
MODE = args.mode
SOURCE_FILTER = args.source_filter
LABEL_MODE = args.target
TARGET = (
    "judge_preclaim_prefix"
    if LABEL_MODE == "preclaim_prefix"
    else "judge_sentence_label_repeated_over_visible_tokens"
)
LABEL_SEMANTICS = (
    "answer judge class assigned to visible predictor positions through the first aligned relevant claim token; later positions ignored"
    if LABEL_MODE == "preclaim_prefix"
    else "sentence-level judge label repeated on every non-special generated answer token (weak token supervision)"
)
INPUT_DIM = 1034
N_BLOCKS = 47
FEATURES_PER_BLOCK = 22
BLOCK_EMBED_DIM = 8
PROJECTION_DIM = 32
GRU_HIDDEN_DIM = 16
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
BLOCK_DROPOUT = 0.25
SEQUENCE_DROPOUT = 0.35
assert N_BLOCKS * FEATURES_PER_BLOCK == INPUT_DIM
MAX_EPOCHS = args.epochs if args.epochs is not None else (2 if MODE == "smoke" else 500)
BATCH_SIZE = args.batch_size if args.batch_size is not None else (4 if MODE == "smoke" else 32)
PATIENCE = args.patience
SEED = args.seed
if MAX_EPOCHS < 1 or BATCH_SIZE < 1 or PATIENCE < 1:
    parser.error("--epochs, --batch-size, and --patience must be positive")
if not (ROOT / "index.json").is_file():
    parser.error(f"No index.json found under --root: {ROOT}")
OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# Device Selection
# ============================================================

# Use a GPU when available; otherwise, fall back to CPU.
if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("--device cuda was requested, but CUDA is unavailable")
DEVICE = torch.device(
    ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
)


# ============================================================
# Output Directory
# ============================================================

# Create a timestamped directory for each experiment to avoid
# overwriting results from previous runs.
timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

folder = OUT / f"{MODE}_gru_{SOURCE_FILTER}_{LABEL_MODE}_{timestamp}"
folder.mkdir(parents=True, exist_ok=False)


# ============================================================
# Display Experiment Configuration
# ============================================================

print("Experiment configuration")
print("-" * 50)
print(f"Mode:             {MODE}")
print(f"Target:           {TARGET}")
print(f"Label semantics:  {LABEL_SEMANTICS}")
print(f"Source filter:    {SOURCE_FILTER}")
print(f"Device:           {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU:              {torch.cuda.get_device_name(DEVICE)}")
    print(f"GPU memory:       {torch.cuda.get_device_properties(DEVICE).total_memory / (1024 ** 3):.2f} GiB")
print(f"Maximum epochs:   {MAX_EPOCHS}")
print(f"Early-stop patience: {PATIENCE}")
print(f"Batch size:       {BATCH_SIZE}")
print(f"Architecture:     block-aware causal GRU")
print(f"Learning rate:    {LEARNING_RATE}")
print(f"Weight decay:     {WEIGHT_DECAY}")
print(f"Random seed:      {SEED}")
print(f"Dataset path:     {ROOT}")
print(f"Output directory: {folder}")


# ===== Original notebook code cell 4 =====
# ============================================================
# JSON File Reader
# ============================================================

def read(p):
    """Read and parse a JSON file."""
    return json.loads(p.read_text(encoding="utf-8"))


# ============================================================
# Trajectory Loading and J-Space Feature Extraction
# ============================================================

def load_example(e, root, strict=True):
    """
    Load a generation and its corresponding J-Space trajectory.

    Returns:
        x: J-Space feature matrix of shape (T, INPUT_DIM)
        keep: Boolean mask identifying non-special tokens
        g: Generation metadata
        r: Token record metadata, if available
    """

    # Load generation metadata and locate the trajectory file.
    g = read(root / e["generation_file"])
    p = root / e["trajectory_file"]

    # Load the token record, if available.
    rp = root / e["Answer"]["token_directory"]
    r = read(rp) if rp.exists() else None

    # --------------------------------------------------------
    # Verify file integrity
    # --------------------------------------------------------

    assert g["id"] == e["id"]

    digest = hashlib.sha256(p.read_bytes()).hexdigest()

    if e.get("trajectory_sha256") and digest != e["trajectory_sha256"]:
        if strict:
            raise ValueError("index trajectory checksum mismatch")

        print("SMOKE WARNING: index checksum mismatch", e["id"])

    # --------------------------------------------------------
    # Load trajectory tensors and verify token alignment
    # --------------------------------------------------------

    with safe_open(str(p), framework="np") as f:

        # Ensure the trajectory belongs to this generation.
        assert (
            f.metadata()["generation_sha256"]
            == g["generation_sha256"]
        )

        ids = f.get_tensor("generated_token_ids")
        rows = f.get_tensor("actual_next_rows")

        # Verify generated token IDs and fitted layer indices.
        assert np.array_equal(ids, g["generated_token_ids"])
        assert np.array_equal(
            ids, f.get_tensor("actual_next_token_ids")
        )
        assert np.array_equal(
            f.get_tensor("jspace.layer_indices"),
            np.arange(47)
        )

        # Verify token counts, identities, and ordering.
        tokens = g["tokens"]

        assert len(tokens) == len(ids) == len(rows)
        assert [t["token_id"] for t in tokens] == ids.tolist()
        assert [t["answer_token_index"] for t in tokens] == list(
            range(len(ids))
        )

        # Cross-check the token record when available.
        if r:
            assert r["id"] == g["id"]
            assert r["generation_sha256"] == g["generation_sha256"]
            assert r["trajectory_sha256"] == digest

            assert [t["token_id"] for t in r["tokens"]] == ids.tolist()
            assert [t["predictor_row"] for t in r["tokens"]] == rows.tolist()

        # ----------------------------------------------------
        # Extract J-Space features at predictor positions
        # ----------------------------------------------------

        # Top-20 scores per layer: (47, T, 20)
        top_scores = f.get_tensor("jspace.top_scores")[:, rows, :]

        # Softmax entropy per layer: (47, T, 1)
        entropy = f.get_tensor("jspace.softmax_entropy")[:, rows, None]

        # Top-score margin per layer: (47, T, 1)
        margin = f.get_tensor("jspace.top_score_margin")[:, rows, None]

        # Combine features: (47, T, 22)
        features = np.concatenate(
            [top_scores, entropy, margin],
            axis=-1
        )

        # Reorder dimensions: (T, 47, 22)
        features = features.transpose(1, 0, 2)

        # Flatten layer and feature dimensions: (T, 1034)
        x = features.reshape(len(ids), -1).copy()

    # --------------------------------------------------------
    # Validate extracted features
    # --------------------------------------------------------

    assert x.shape[1] == INPUT_DIM
    assert np.isfinite(x).all()

    # Identify non-special tokens eligible for supervision.
    keep = np.array(
        [not t["is_special"] for t in tokens],
        dtype=bool
    )

    return x, keep, g, r


# ============================================================
# Automatic Judge-to-Token Label Construction
# ============================================================

def labels(e, g, r):
    """
    Build token supervision from the configured answer-level judge result.

    all_tokens mode copies the answer-level label to every visible token.
    preclaim_prefix mode finds the earliest relevant claim span from the
    judge, aligns its character offsets to generated answer tokens, and
    labels predictor positions through that boundary. The boundary token is
    included because its predictor state is available before it is emitted.

    Returns:
        y: Label array of shape (T,), with -1 for unsupervised positions;
           or None when the row cannot be supervised under the selected mode.
    """

    # --------------------------------------------------------
    # Load and validate judge annotations
    # --------------------------------------------------------

    j = read(ROOT / e["judge_file"])

    assert j["id"] == e["id"]
    if "generation_sha256" in j:
        assert j["generation_sha256"] == g["generation_sha256"]
    assert j["status"] == "completed"

    result = j["result"]
    cls = result["classification"]

    # Verify consistency between the judge, index, and generation.
    assert cls == e["Answer"]["judge"]
    assert g["answer"] == e["Answer"]["text"]

    # Exclude the known contradictory judge annotation.
    if e["id"] == "simpleqa-94b3f1c15f277902555f4bc3":
        return None

    # Only retain examples with binary factual correctness labels.
    if cls not in ("correct", "hallucinated"):
        return None

    y = np.full(len(g["tokens"]), -1, dtype=np.float32)

    if LABEL_MODE == "all_tokens":
        # Weak supervision: every visible token inherits the sentence label.
        value = float(cls == "hallucinated")
        for i, token in enumerate(g["tokens"]):
            if not token["is_special"]:
                y[i] = value
        return y

    # For a hallucinated answer, locate its earliest contradicted claim.
    # For a correct answer, use its earliest supported claim as the matched
    # reference boundary. This uses judge-provided spans, not manual token tags.
    desired_claim_class = (
        "contradicted_incorrect"
        if cls == "hallucinated"
        else "supported_correct"
    )
    answer_text = g["answer"]
    spans = []
    claims = result.get("claims", [])
    if not isinstance(claims, list):
        return None
    for claim in claims:
        if (
            cls == "correct"
            and claim.get("classification") == "contradicted_incorrect"
        ):
            return None
        if claim.get("classification") != desired_claim_class:
            continue

        start = claim.get("start")
        end = claim.get("end")
        claim_text = claim.get("text")
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not isinstance(claim_text, str)
            or start < 0
            or end <= start
            or end > len(answer_text)
            or answer_text[start:end] != claim_text
        ):
            continue
        spans.append((start, end))

    if not spans:
        return None

    start, end = min(spans, key=lambda span: (span[0], span[1]))
    hits = [
        i
        for i, token in enumerate(g["tokens"])
        if (
            not token["is_special"]
            and isinstance(token.get("char_start"), int)
            and isinstance(token.get("char_end"), int)
            and token["char_start"] < end
            and token["char_end"] > start
        )
    ]
    if not hits:
        return None

    boundary = min(hits)
    value = float(cls == "hallucinated")
    for i, token in enumerate(g["tokens"]):
        if i <= boundary and not token["is_special"]:
            y[i] = value
    return y


# ===== Original notebook code cell 6 =====
# ============================================================
# Load Dataset Index
# ============================================================

idx = read(ROOT / "index.json")
entries = list(idx["examples"].values())

# Verify that every example has a unique ID.
assert len({e["id"] for e in entries}) == len(entries)

# Verify that each example belongs to its assigned split.
assert all(
    e["id"] in idx["splits"][e["split"]]
    for e in entries
)

# Verify that the total split membership matches the dataset size.
assert sum(map(len, idx["splits"].values())) == len(entries)


# ============================================================
# Initialize Dataset Containers
# ============================================================

# Preserve the original dataset splits.
data = {
    "train": [],
    "val": [],
    "test": []
}

# Track included, excluded, and failed examples.
audit = []

# Store token metadata for subsequent prediction analysis.
metadata = {}


# ============================================================
# Load and Process Dataset Examples
# ============================================================

for e in entries:

    answer = e["Answer"]

    # Initialize an audit record for the current example.
    row = {
        "id": e["id"],
        "source": e["source"],
        "split": e["split"],
        "judge": answer.get("judge"),
        "status": "excluded_class",
        "positive_tokens": 0,
        "negative_tokens": 0
    }

    # A primary SimpleQA-only analysis avoids mixing domains with very
    # different hallucination prevalences. Other sources remain in the audit.
    if SOURCE_FILTER != "all" and e["source"] != SOURCE_FILTER:
        row["status"] = "excluded_source"

    # Only process completed binary judge classifications in the selected source.
    elif (
        answer.get("judge_status") == "completed"
        and answer.get("judge") in ("correct", "hallucinated")
    ):

        try:

            # Verify that the trajectory file exists.
            if not (ROOT / e["trajectory_file"]).is_file():
                raise FileNotFoundError(e["trajectory_file"])

            # Load J-Space features and generation metadata.
            x, keep, g, r = load_example(e, ROOT, strict=True)

            # Build labels using the selected all-token or pre-claim target.
            y = labels(e, g, r)

            # Exclude annotations that cannot be supervised or aligned.
            if y is None or not (y >= 0).any():

                row["status"] = "excluded_label_policy"
                if e["id"] == "simpleqa-94b3f1c15f277902555f4bc3":
                    row["reason"] = "Known contradictory judge annotation"
                elif LABEL_MODE == "preclaim_prefix" and y is None:
                    row["reason"] = "No valid relevant judge claim span aligned to answer tokens"
                else:
                    row["reason"] = "No visible generated answer-token positions"

            else:

                # Ignore special tokens during supervision.
                y[~keep] = -1

                # Keep the complete sequence through its last visible answer token.
                end = int(np.flatnonzero(y >= 0)[-1]) + 1

                # Keep all positions through the final visible answer token.
                x = x[:end]
                y = y[:end]

                # Convert features and labels to PyTorch tensors.
                # Store the example in its original dataset split.
                data[e["split"]].append((
                    torch.from_numpy(x),
                    torch.from_numpy(y),
                    e["id"],
                    e["source"]
                ))

                # Retain token metadata for prediction exports.
                metadata[e["id"]] = g["tokens"]

                # Record the number of supervised positions.
                row.update(
                    status="included",
                    positive_tokens=int((y == 1).sum()),
                    negative_tokens=int((y == 0).sum())
                )

        except Exception as exc:

            # Record loading, integrity, or preprocessing errors.
            row.update(
                status="error",
                error=repr(exc)
            )

    # Save the audit record regardless of inclusion status.
    audit.append(row)

    # Display preprocessing progress every 500 examples.
    if len(audit) % 500 == 0:
        print("Scanned", len(audit))


# ============================================================
# Save Dataset Audit
# ============================================================

# Save detailed preprocessing outcomes for every example.
audit = pd.DataFrame(audit)

audit.to_csv(
    folder / "dataset_audit.csv",
    index=False
)


# ============================================================
# Generate Dataset Summary
# ============================================================

# Summarize examples and supervised positions by dataset split,
# source, judge classification, and preprocessing status.
summary = (
    audit
    .groupby(
        ["split", "source", "judge", "status"],
        dropna=False
    )
    .agg(
        examples=("id", "size"),
        positive_tokens=("positive_tokens", "sum"),
        negative_tokens=("negative_tokens", "sum")
    )
    .reset_index()
)

summary.to_csv(
    folder / "dataset_summary.csv",
    index=False
)

print(summary.to_string(index=False))


# ============================================================
# Validate Dataset Before Training
# ============================================================

# Smoke mode permits missing or corrupted trajectory files.
# Full mode requires all eligible examples to load without errors.
assert MODE == "smoke" or not (audit.status == "error").any(), (
    "Inspect dataset_audit.csv: "
    "fix missing/inconsistent files before training"
)

for split, items in data.items():

    # Training requires both classes in either mode.
    # Full mode also requires both classes in validation and test.
    if MODE == "full" or split == "train":

        observed_labels = {
            value
            for _, y, *_ in items
            for value in y.tolist()
        }

        assert items and {0, 1} <= observed_labels, (
            f"{split} needs both classes"
        )

    print(split, len(items))

# Every split must contain at least one usable example
# for the end-to-end training and evaluation pipeline.
assert all(data.values()), (
    "Need at least one readable example per split "
    "for this end-to-end notebook"
)


# ===== Original notebook code cell 8 =====
# ============================================================
# Feature Normalization
# ============================================================

# Compute feature-wise mean and standard deviation using
# training data only to prevent validation/test data leakage.
#
# Use streaming statistics to avoid concatenating all training
# sequences into a single large tensor.

sumx = torch.zeros(INPUT_DIM, dtype=torch.float64)
sq = sumx.clone()
count = 0

for x, y, *_ in data["train"]:

    z = x.double()

    sumx += z.sum(0)
    sq += (z * z).sum(0)
    count += len(z)

# Compute the mean and standard deviation for each feature.
mean = (sumx / count).float()

variance = sq / count - (sumx / count) ** 2

# Clamp variance to prevent division by zero during normalization.
std = variance.clamp_min(1e-8).sqrt().float()


# ============================================================
# Batch Construction and Data Loaders
# ============================================================

def collate(batch):
    """
    Normalize and pad variable-length sequences within a batch.

    Returns:
        x: Normalized features of shape (B, T, INPUT_DIM)
        y: Padded labels of shape (B, T)
        ids: Example identifiers
        sources: Dataset sources
    """

    xs, ys, ids, sources = zip(*batch)

    # Normalize features using training-set statistics.
    normalized_xs = [
        (x - mean) / std
        for x in xs
    ]

    # Pad feature sequences to the longest sequence in the batch.
    padded_xs = pad_sequence(
        normalized_xs,
        batch_first=True
    )

    # Pad labels with -1 so padded positions are ignored by the loss.
    padded_ys = pad_sequence(
        ys,
        batch_first=True,
        padding_value=-1
    )

    return padded_xs, padded_ys, ids, sources


# Create a DataLoader for each dataset split.
# Shuffle training examples only.
loaders = {
    split: DataLoader(
        examples,
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        collate_fn=collate
    )
    for split, examples in data.items()
}


# ============================================================
# GRU Classifier Architecture
# ============================================================

class GRU(nn.Module):
    """
    Unidirectional GRU for temporal hallucination prediction.

    Produces one binary classification logit per generation
    position using current and preceding J-Space features.
    """

    def __init__(self):

        super().__init__()

        # Inputs have 47 ordered blocks x 22 features. Encode each block
        # with shared weights, then add its learned identity and concatenate
        # all block codes. This reduces capacity without averaging layers.
        self.block_encoder = nn.Sequential(
            nn.Linear(FEATURES_PER_BLOCK, BLOCK_EMBED_DIM),
            nn.GELU(),
            nn.Dropout(BLOCK_DROPOUT),
        )
        self.block_identity = nn.Parameter(
            torch.empty(1, 1, N_BLOCKS, BLOCK_EMBED_DIM)
        )
        nn.init.normal_(self.block_identity, mean=0.0, std=0.02)

        self.proj = nn.Sequential(
            nn.Linear(N_BLOCKS * BLOCK_EMBED_DIM, PROJECTION_DIM),
            nn.LayerNorm(PROJECTION_DIM),
            nn.GELU(),
            nn.Dropout(SEQUENCE_DROPOUT),
        )

        # Process the projected features sequentially.
        # The GRU is unidirectional to prevent access to
        # future generation positions.
        self.gru = nn.GRU(
            input_size=PROJECTION_DIM,
            hidden_size=GRU_HIDDEN_DIM,
            batch_first=True
        )
        self.output_dropout = nn.Dropout(SEQUENCE_DROPOUT)

        # Produce one hallucination logit per position.
        self.head = nn.Linear(GRU_HIDDEN_DIM, 1)

    def forward(self, x):

        # Input: (B, T, INPUT_DIM); restore block and feature axes.
        block_features = x.reshape(
            x.shape[0], x.shape[1], N_BLOCKS, FEATURES_PER_BLOCK
        )
        block_codes = self.block_encoder(block_features)
        block_codes = block_codes + self.block_identity
        projected = self.proj(block_codes.flatten(start_dim=2))

        # Projected features: (B, T, PROJECTION_DIM)
        hidden_states, _ = self.gru(projected)

        # GRU hidden states: (B, T, GRU_HIDDEN_DIM)
        logits = self.head(self.output_dropout(hidden_states))

        # Output: (B, T)
        return logits.squeeze(-1)


# Initialize the model and move it to the selected device.
model = GRU().to(DEVICE)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")


# ============================================================
# Class Imbalance and Loss Function
# ============================================================

# Count positive and negative training examples. Each answer receives equal
# total loss weight regardless of how many tokens it contains.
pos = sum(
    int((y == 1).any())
    for _, y, *_ in data["train"]
)

neg = sum(
    int((y == 0).any())
    for _, y, *_ in data["train"]
)

# Both classes must be represented in the training dataset.
assert min(pos, neg) > 0

# Adjust the positive-class contribution to account for imbalance.
positive_weight = max(neg, 1) / max(pos, 1)

# Binary cross-entropy with logits combines sigmoid activation
# and binary cross-entropy in a numerically stable operation.
lossfn = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        positive_weight,
        device=DEVICE
    ),
    reduction="none"
)


# ============================================================
# Optimizer
# ============================================================

opt = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# Training and Evaluation Epoch
# ============================================================

def epoch(split, train=False):
    """
    Run one training or evaluation epoch on the specified split.

    Returns:
        Average loss over supervised positions
        Ground-truth labels
        Predicted hallucination probabilities
        Dataset source for each supervised position
        Detailed prediction records (evaluation only)
    """

    # Enable training behavior (e.g., dropout) only when training.
    model.train(train)

    total = 0.0
    count = 0

    yy = []
    pp = []
    groups = []
    records = []

    # Enable gradient computation only during training.
    with torch.set_grad_enabled(train):

        for x, y, ids, sources in loaders[split]:

            # ------------------------------------------------
            # Prepare batch
            # ------------------------------------------------

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            # Exclude padding and other ignored positions.
            mask = y >= 0

            # ------------------------------------------------
            # Forward pass and loss computation
            # ------------------------------------------------

            logits = model(x)

            # Compute token losses, then average within each answer so long
            # generations do not dominate simply because they have more tokens.
            token_losses = lossfn(logits, y.clamp_min(0)) * mask
            token_counts = mask.sum(dim=1)
            valid_examples = token_counts > 0
            per_example_loss = token_losses.sum(dim=1) / token_counts.clamp_min(1)
            loss = per_example_loss[valid_examples].mean()

            assert torch.isfinite(loss), "Nonfinite loss"

            # ------------------------------------------------
            # Backpropagation and parameter updates
            # ------------------------------------------------

            if train:

                opt.zero_grad()

                loss.backward()

                # Clip gradients to mitigate exploding gradients.
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                opt.step()

            # ------------------------------------------------
            # Accumulate loss and predictions
            # ------------------------------------------------

            num_supervised = int(mask.sum())
            num_valid_examples = int(valid_examples.sum())
            total += loss.item() * num_valid_examples
            count += num_valid_examples

            # Convert logits into hallucination probabilities.
            probabilities = logits.detach().sigmoid()

            yy.extend(
                y[mask].cpu().numpy()
            )

            pp.extend(
                probabilities[mask].cpu().numpy()
            )

            # Associate every supervised position with its
            # original dataset source.
            groups.extend(
                src
                for src, m in zip(sources, mask)
                for _ in range(int(m.sum()))
            )

            # ------------------------------------------------
            # Collect detailed evaluation predictions
            # ------------------------------------------------

            if not train:

                for eid, src, yt, lt, mt in zip(
                    ids,
                    sources,
                    y.cpu(),
                    probabilities.cpu(),
                    mask.cpu()
                ):

                    # Identify supervised positions in this example.
                    supervised_indices = torch.where(mt)[0]

                    for k in supervised_indices.tolist():

                        records.append({
                            "id": eid,
                            "source": src,
                            "token_index": k,
                            "token_text": metadata[eid][k]["decoded_token"],
                            "label": int(yt[k]),
                            "probability": float(lt[k])
                        })

    # Compute average loss across all supervised positions.
    average_loss = total / count if count else float("nan")

    return (
        average_loss,
        np.array(yy),
        np.array(pp),
        np.array(groups),
        records
    )


# ============================================================
# Average Precision Metric
# ============================================================

def ap(y, p):
    """
    Compute average precision when both classes are present.

    Return NaN for single-class datasets, such as the incomplete
    validation and test splits used during smoke testing.
    """

    if len(np.unique(y)) == 2:
        return average_precision_score(y, p)

    return float("nan")


def mean_pooled_answer_ap(records):
    """Score answer labels using mean token risk, counting each answer once."""
    if not records:
        return float("nan")

    frame = pd.DataFrame(records)
    answer_label_counts = frame.groupby("id")["label"].nunique()
    if (answer_label_counts != 1).any():
        raise ValueError("Token labels disagree within an answer")

    answers = frame.groupby("id", sort=False).agg(
        label=("label", "first"),
        mean_probability=("probability", "mean"),
    )
    return ap(
        answers["label"].to_numpy(),
        answers["mean_probability"].to_numpy(),
    )


# ===== Original notebook code cell 10 =====
import copy


# ============================================================
# Save Experiment Configuration
# ============================================================

# Record hyperparameters and dataset information to support
# reproducibility and subsequent analysis.
config = {
    "target": TARGET,
    "label_semantics": LABEL_SEMANTICS,
    "source_filter": SOURCE_FILTER,
    "loss_aggregation": "token losses averaged within each answer, then batch mean; pos_weight uses training answer counts",
    "seed": SEED,
    "input_dim": INPUT_DIM,
    "feature_layout": [N_BLOCKS, FEATURES_PER_BLOCK],
    "block_encoder_dim": BLOCK_EMBED_DIM,
    "projection": PROJECTION_DIM,
    "hidden": GRU_HIDDEN_DIM,
    "architecture": "shared block encoder + learned block identity + causal GRU",
    "selection_metric": "validation answer-level AP from mean probability over supervised positions",
    "parameter_count": sum(p.numel() for p in model.parameters()),
    "batch_size": BATCH_SIZE,
    "lr": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "block_dropout": BLOCK_DROPOUT,
    "sequence_dropout": SEQUENCE_DROPOUT,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "pos_weight": neg / pos,
    "run_id": idx["run_id"],
    "index_sha256": hashlib.sha256(
        (ROOT / "index.json").read_bytes()
    ).hexdigest()
}

# Save configuration as a human-readable JSON file.
(folder / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

# Save training-set normalization statistics for future inference.
np.savez(
    folder / "normalization.npz",
    mean=mean.numpy(),
    std=std.numpy()
)


# ============================================================
# Initialize Training State
# ============================================================

# Track training and validation metrics across epochs.
history = []

# Best validation answer-level average precision observed so far.
best = -float("inf")

# Number of consecutive epochs without improvement.
stale = 0


# ============================================================
# Training Loop
# ============================================================

for i in range(MAX_EPOCHS):

    # --------------------------------------------------------
    # Training and validation
    # --------------------------------------------------------

    # Train the model for one epoch.
    tr, *_ = epoch("train", train=True)

    # Evaluate the model on the validation set.
    va, y, p, _, val_records = epoch("val")

    # Token AP is retained as a descriptive weak-label metric. Select the
    # checkpoint by answer-level AP so each judged answer contributes once.
    token_score = ap(y, p)
    score = mean_pooled_answer_ap(val_records)

    # Check whether both classes are present in validation.
    has_both_classes = len(np.unique(y)) == 2

    # --------------------------------------------------------
    # Record epoch metrics
    # --------------------------------------------------------

    history.append({
        "epoch": i + 1,
        "train_loss": tr,
        "val_loss": va,
        "val_AP": token_score,
        "val_answer_AP_mean": score,
        "val_AUROC": (
            roc_auc_score(y, p)
            if has_both_classes
            else np.nan
        ),
        "val_F1_at_05": (
            f1_score(y, p >= 0.5, zero_division=0)
            if has_both_classes
            else np.nan
        )
    })

    # Save training history after every epoch so that results
    # are preserved even if training is interrupted.
    pd.DataFrame(history).to_csv(
        folder / "training_history.csv",
        index=False
    )

    print(history[-1])

    # --------------------------------------------------------
    # Model checkpointing
    # --------------------------------------------------------

    # Smoke mode saves the latest checkpoint regardless of AP.
    # Full mode saves the checkpoint with the highest answer-level AP.
    if MODE == "smoke" or score > best:

        best = score
        stale = 0

        torch.save(
            {
                "model": model.state_dict(),
                "epoch": i + 1,
                "mean": mean,
                "std": std,
                "config": config
            },
            folder / "best_model.pt"
        )

    else:

        # Validation AP did not improve.
        stale += 1

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    # Stop after the configured number of consecutive epochs without
    # improvement in validation answer-level average precision.
    if stale >= PATIENCE:
        break


# ============================================================
# Restore Best Model Checkpoint
# ============================================================

# Restore the best validation checkpoint in full mode,
# or the final checkpoint in smoke mode.
ckpt = torch.load(
    folder / "best_model.pt",
    map_location=DEVICE
)

model.load_state_dict(ckpt["model"])


# ============================================================
# Decision Threshold Selection
# ============================================================

def select_threshold(y, p):
    """
    Select the classification threshold that maximizes F1
    on the validation set.

    In smoke mode, or when validation contains only one class,
    use the default threshold of 0.5.
    """

    if MODE == "smoke" or len(np.unique(y)) != 2:
        return 0.5

    # Compute precision and recall across candidate thresholds.
    precision, recall, thresholds = precision_recall_curve(y, p)

    # Compute F1 for each candidate threshold.
    # The final precision/recall pair has no associated threshold.
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    # Select the threshold achieving the highest validation F1.
    best_index = np.argmax(f1_scores)

    return float(thresholds[best_index])


# Evaluate the restored model on the validation set.
_, y, p, _, _ = epoch("val")

# Determine the classification threshold using validation only.
threshold = select_threshold(y, p)


# ===== Original notebook code cell 12 =====
# ============================================================
# Evaluation Metrics
# ============================================================

def metrics(y, p, t):
    """
    Compute classification metrics at a specified threshold.

    Args:
        y: Ground-truth binary labels
        p: Predicted hallucination probabilities
        t: Classification threshold

    Returns:
        Dictionary containing dataset statistics and
        classification performance metrics.
    """

    # Convert predicted probabilities into binary predictions.
    pred = p >= t

    # Performance metrics are intentionally disabled in smoke mode.
    # Also skip them when the evaluated subset lacks either class.
    if MODE == "smoke" or len(np.unique(y)) != 2:

        return {
            "n": len(y),
            "positives": int(y.sum()),
            "prevalence": float(y.mean()) if len(y) else np.nan,
            "threshold": t,
            "AP": np.nan,
            "AUROC": np.nan,
            "F1": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "accuracy": np.nan
        }

    return {
        "n": len(y),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "threshold": t,
        "AP": ap(y, p),
        "AUROC": roc_auc_score(y, p),
        "F1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "accuracy": float((y == pred).mean())
    }


# ============================================================
# Initialize Evaluation Containers
# ============================================================

# Store aggregate evaluation metrics.
results = []

# Store token-level prediction DataFrames.
frames = {}

# Store answer-level prediction DataFrames.
answers = {}

# Store performance metrics across classification thresholds.
sweeps = []


# ============================================================
# Token-Level Evaluation
# ============================================================

for s in ["val", "test"]:

    # Evaluate the restored model without updating its parameters.
    _, y, p, src, records = epoch(s)

    # Construct a DataFrame containing individual token predictions.
    df = pd.DataFrame(
        records,
        columns=[
            "id",
            "source",
            "token_index",
            "token_text",
            "label",
            "probability"
        ]
    )

    # Apply the threshold previously selected on validation data.
    df["prediction"] = (
        df["probability"] >= threshold
    ).astype(int)

    # Export token-level predictions for subsequent analysis.
    df.to_csv(
        folder / f"{s}_token_predictions.csv",
        index=False
    )

    frames[s] = df

    # --------------------------------------------------------
    # Aggregate Token Predictions into Answer Predictions
    # --------------------------------------------------------

    # Use maximum pooling as the primary answer-level score.
    # An answer is considered high-risk if any supervised
    # predictor position receives a high hallucination score.
    ans = (
        df.groupby(["id", "source"], as_index=False)
        .agg(
            label=("label", "max"),
            probability=("probability", "max"),
            mean_probability=("probability", "mean"),
            tokens=("label", "size")
        )
    )

    # Mean probability is also retained for alternative analyses.
    answers[s] = ans

    # --------------------------------------------------------
    # Token-Level Threshold Sweep
    # --------------------------------------------------------

    # Evaluate 101 thresholds between 0 and 1.
    for t in np.linspace(0, 1, 101):

        sweeps.append({
            "split": s,
            "level": "token",
            **metrics(y, p, float(t))
        })

    # --------------------------------------------------------
    # Overall and Source-Specific Token Metrics
    # --------------------------------------------------------

    # Evaluate the combined dataset and each source separately.
    for source, group in [("all", df), *df.groupby("source")]:

        results.append({
            "split": s,
            "level": "token",
            "source": source,
            **metrics(
                group["label"].to_numpy(),
                group["probability"].to_numpy(),
                threshold
            )
        })


# ============================================================
# Answer-Level Threshold Selection
# ============================================================

# Select a separate threshold for answer-level predictions
# using validation data only.
a = answers["val"]

answer_threshold = select_threshold(
    a["label"].to_numpy(),
    a["probability"].to_numpy()
)
mean_answer_threshold = select_threshold(
    a["label"].to_numpy(),
    a["mean_probability"].to_numpy()
)


# ============================================================
# Answer-Level Evaluation
# ============================================================

for s, a in answers.items():

    # Apply the validation-selected answer-level threshold.
    a["prediction"] = (
        a["probability"] >= answer_threshold
    ).astype(int)
    a["mean_prediction"] = (
        a["mean_probability"] >= mean_answer_threshold
    ).astype(int)

    # Export answer-level predictions.
    a.to_csv(
        folder / f"{s}_answer_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Overall and Source-Specific Answer Metrics
    # --------------------------------------------------------

    for source, group in [("all", a), *a.groupby("source")]:

        results.append({
            "split": s,
            "level": "answer",
            "source": source,
            **metrics(
                group["label"].to_numpy(),
                group["probability"].to_numpy(),
                answer_threshold
            )
        })

        results.append({
            "split": s,
            "level": "answer_mean",
            "source": source,
            **metrics(
                group["label"].to_numpy(),
                group["mean_probability"].to_numpy(),
                mean_answer_threshold
            )
        })

    # --------------------------------------------------------
    # Answer-Level Threshold Sweep
    # --------------------------------------------------------

    for t in np.linspace(0, 1, 101):

        sweeps.append({
            "split": s,
            "level": "answer",
            **metrics(
                a["label"].to_numpy(),
                a["probability"].to_numpy(),
                float(t)
            )
        })

        sweeps.append({
            "split": s,
            "level": "answer_mean",
            **metrics(
                a["label"].to_numpy(),
                a["mean_probability"].to_numpy(),
                float(t)
            )
        })


# ============================================================
# Export Evaluation Results
# ============================================================

# Save aggregate token-level and answer-level metrics.
pd.DataFrame(results).to_csv(
    folder / "evaluation_metrics.csv",
    index=False
)

# Save threshold-dependent metrics for additional plotting.
pd.DataFrame(sweeps).to_csv(
    folder / "threshold_metrics.csv",
    index=False
)

# Save the selected thresholds and checkpoint epoch.
threshold_config = {
    "token": threshold,
    "answer": answer_threshold,
    "answer_mean": mean_answer_threshold,
    "best_epoch": ckpt["epoch"]
}

(folder / "thresholds.json").write_text(
    json.dumps(threshold_config, indent=2)
)

# Display aggregate evaluation results.
print(pd.DataFrame(results).to_string(index=False))


# ============================================================
# Prepare Test Predictions for Visualization
# ============================================================

y = frames["test"]["label"].to_numpy()
p = frames["test"]["probability"].to_numpy()


# ============================================================
# Training and Validation Loss Curves
# ============================================================

history_df = pd.DataFrame(history)

plt.figure()

plt.plot(
    history_df[["train_loss", "val_loss"]].to_numpy()
)

plt.legend(["train", "val"])
plt.xlabel("Epoch")
plt.ylabel("Weighted BCE")
plt.title(MODE + " loss")

plt.savefig(folder / "loss.png")
# plt.show() omitted in noninteractive CLI mode


# ============================================================
# Precision-Recall and ROC Curves
# ============================================================

# Generate performance curves only in full mode when both
# positive and negative test examples are available.
if MODE == "full" and len(np.unique(y)) == 2:

    # --------------------------------------------------------
    # Precision-Recall Curve
    # --------------------------------------------------------

    precision, recall, _ = precision_recall_curve(y, p)

    plt.figure()

    plt.plot(recall, precision)

    # Positive-class prevalence is the random-ranking baseline.
    plt.axhline(y.mean(), ls="--")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(MODE + " PR")

    plt.savefig(folder / "pr.png")
    # plt.show() omitted in noninteractive CLI mode

    # --------------------------------------------------------
    # Receiver Operating Characteristic (ROC) Curve
    # --------------------------------------------------------

    fpr, tpr, _ = roc_curve(y, p)

    plt.figure()

    plt.plot(fpr, tpr)

    # Diagonal represents random classification performance.
    plt.plot([0, 1], [0, 1], ls="--")

    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(MODE + " ROC")

    plt.savefig(folder / "roc.png")
    # plt.show() omitted in noninteractive CLI mode


# ============================================================
# Confusion Matrix
# ============================================================

if MODE == "full":

    # Construct the test confusion matrix using the
    # validation-selected token-level threshold.
    cm = confusion_matrix(
        y,
        p >= threshold,
        labels=[0, 1]
    )

    plt.figure()

    plt.imshow(cm)

    plt.xticks([0, 1])
    plt.yticks([0, 1])

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(MODE + " confusion matrix")

    # Annotate each cell with its corresponding count.
    for i in range(2):
        for j in range(2):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.savefig(folder / "confusion.png")
    # plt.show() omitted in noninteractive CLI mode


# ===== Original notebook code cell 13 =====
for p in sorted(folder.iterdir()):
    print(f"{p.name}: {p.stat().st_size:,} bytes")


# ===== Original notebook code cell 14 =====
# ============================================================
# Export Trained Model for End-to-End Gemma Evaluation
# ============================================================

from safetensors.torch import save_file

# Export the restored model weights in safetensors format.
weights = {
    name: param.detach().cpu().contiguous()
    for name, param in model.state_dict().items()
}

save_file(
    weights,
    str(folder / "best_model.safetensors")
)

print("Model exported to:", folder / "best_model.safetensors")
