#!/usr/bin/env bash
# Runs the three Ablation 3 models end to end on SimpleQA+EasyballQA combined, writing
# everything under results/full_pipeline/. See README.md ("Full pipeline") for what each
# model trains on and how to read the output.
#
#   ./run_full_pipeline.sh /path/to/export_or.zip
#
# The run export can be the .zip or an already-extracted directory. Everything downstream
# (the MLP and dual-encoder loaders) reads either one directly; the GRU script needs an
# extracted directory, so this script extracts the .zip once into dataset/ if needed.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 /path/to/export_or.zip" >&2
    exit 1
fi
RUN_INPUT="$1"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

OUT="results/full_pipeline"
mkdir -p "$OUT"

if [[ "$RUN_INPUT" == *.zip ]]; then
    EXTRACT_DIR="dataset/$(basename "$RUN_INPUT" .zip)"
    if [ ! -f "$EXTRACT_DIR/index.json" ]; then
        echo "== extracting $RUN_INPUT -> $EXTRACT_DIR"
        mkdir -p "$EXTRACT_DIR"
        unzip -oq "$RUN_INPUT" -d "$EXTRACT_DIR"
        # the export zips its own top-level folder; flatten one level if index.json ended up nested
        if [ ! -f "$EXTRACT_DIR/index.json" ]; then
            NESTED=$(find "$EXTRACT_DIR" -mindepth 1 -maxdepth 1 -type d | head -1)
            EXTRACT_DIR="$NESTED"
        fi
    fi
    RUN_ZIP="$RUN_INPUT"
    RUN_DIR="$EXTRACT_DIR"
else
    RUN_ZIP="$RUN_INPUT"
    RUN_DIR="$RUN_INPUT"
fi
echo "run (zip-or-dir, for MLP/dual-encoder loaders): $RUN_ZIP"
echo "run (extracted dir, for the GRU script):        $RUN_DIR"

echo
echo "== [1/4] MLP (Ablation 3 intermediate_late, claude_onset/prefix labeling, combined sources)"
.venv/bin/python -m probe.train_real \
    --run-dir "$RUN_ZIP" --strategy intermediate_late --fusion concat --epochs 500 \
    --output "$OUT/mlp"

echo
echo "== [2/4] ModernBERT text embedding cache (needed by the dual encoder)"
TEXT_CACHE="$OUT/text_embeddings.pt"
if [ ! -f "$TEXT_CACHE" ]; then
    .venv/bin/python -m probe.text_embeddings --run-dir "$RUN_ZIP" --out "$TEXT_CACHE"
else
    echo "found existing $TEXT_CACHE, skipping"
fi

echo
echo "== [3/4] Dual encoder (J-Space, all 47 fitted layers + frozen ModernBERT, position_invariant/binary_clean, combined sources)"
.venv/bin/python -m probe.train_dual_encoder \
    --run-dir "$RUN_ZIP" --text-cache "$TEXT_CACHE" --epochs 200 \
    --output "$OUT/dual_encoder"

echo
echo "== [4/4] GRU (Monish's train_jspace_gru.py, all_tokens/position_invariant default, combined sources)"
.venv/bin/python mlp/train_jspace_gru.py \
    --root "$RUN_DIR" --mode full --device cpu --source-filter all \
    --out "$OUT/gru_runs"
# the script always makes its own timestamped subdirectory; keep only the newest one under a
# fixed name so downstream tooling (and the README) can point at one stable path.
LATEST_GRU_RUN=$(ls -td "$OUT"/gru_runs/*/ | head -1)
rm -rf "$OUT/gru"
mv "$LATEST_GRU_RUN" "$OUT/gru"
rmdir "$OUT/gru_runs" 2>/dev/null || true

echo
echo "all done -- results under $OUT/{mlp,dual_encoder,gru}"
