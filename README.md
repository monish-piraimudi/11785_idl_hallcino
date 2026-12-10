# HalluciNOT

HalluciNOT studies whether intermediate-model signals can detect factual hallucinations before an answer is complete. This repository consolidates the previously separate collection, evaluation, classifier, GRU, matching, and quantization branches into one reproducible codebase.

## What is included

- **J-Space collection:** fit a Jacobian lens, generate answers, and save aligned per-token trajectories.
- **Answer judging and export:** judge answers through OpenRouter and convert the raw collection into the `remote-jspace-1` training schema.
- **MLP probe:** compare layer-selection strategies and fusion methods.
- **Dual encoder:** fuse J-Space features with frozen ModernBERT question/answer embeddings.
- **Causal GRU:** train a block-aware sequence model over the same trajectories.
- **Baselines:** TruthfulQA generation/judging and final-model output diagnostics stored in every new collection.
- **Matched-dataset analysis:** cosine matching, optional pair difficulty judging, and question-only controls.
- **Quantization study:** BF16, FP8, and FP4 Gemma experiments with baseline and uncertainty-aware prompting.

## Requirements

- Python **3.12** (the dependency lock is intentionally limited to `>=3.12,<3.13`).
- Git, required to install the pinned `jacobian-lens` dependency.
- Enough disk space for PyTorch, model checkpoints, and trajectory exports.
- A CUDA GPU for the full Gemma quantization study. The deterministic fixture and classifier tests run on CPU.

`main.py` uses only the standard library during bootstrap. It creates `.venv`, installs both Python packages, and creates `.env` from `.env.example`.

## Quick start

Windows:

```powershell
py -3.12 main.py setup
py -3.12 main.py test
py -3.12 main.py smoke
```

macOS/Linux:

```bash
python3.12 main.py setup
python3.12 main.py test
python3.12 main.py smoke
```

Subsequent commands can use the same initial Python executable. `main.py` automatically re-executes inside `.venv`. To invoke it directly:

```bash
# Windows
.venv\Scripts\python.exe main.py --help

# macOS/Linux
.venv/bin/python main.py --help
```

Add credentials to `.env` only when an experiment needs them. `.env` is gitignored.

| Variable | Used for |
|---|---|
| `HF_TOKEN` | Gated Hugging Face model/dataset downloads |
| `OPENROUTER_API_KEY` | J-Space answer judging, pair judging, quantization judging |
| `ANTHROPIC_API_KEY` | Default TruthfulQA backend and judge |
| `OPENROUTER_JUDGE_MODEL` | Judge model for fresh collections and quantization |
| `MODERNBERT_MODEL` | Hugging Face id or local ModernBERT checkpoint |

## Run the core study from an existing export

The input can be an extracted run containing `index.json` or its ZIP archive:

```bash
python main.py all --run-dir /path/to/remote-jspace-export.zip
```

This command:

1. Safely extracts the ZIP when necessary.
2. Trains and evaluates the MLP.
3. Builds a run-specific ModernBERT cache.
4. Trains and evaluates the dual encoder.
5. Trains and evaluates the GRU.
6. Writes a manifest and preserves every timestamped GRU run.

Default outputs:

```text
results/full_pipeline/
├── mlp/
├── dual_encoder/
├── gru_runs/
├── _cache/
├── gru_latest.txt
└── pipeline_manifest.json
```

For a two-epoch execution check, not publishable metrics:

```bash
python main.py all --run-dir /path/to/export --smoke
```

The default fresh-run MLP target is `binary_clean` with `position_invariant` labels. To reproduce the published MLP onset/prefix comparison using the checked-in manual annotations:

```bash
python main.py all --run-dir /path/to/export --paper-mlp-labels
```

The legacy `run_full_pipeline.sh` remains as a thin wrapper around this command.

## Run from fresh questions

A fresh run needs a local generator checkpoint, source layer indices, questions, and either a fitted lens or a calibration corpus. Questions can be JSONL with `question` and `answer` fields or the official SimpleQA CSV.

Prepare a SimpleQA sample:

```bash
python main.py prepare-simpleqa --output data/simpleqa.jsonl --count 500 --seed 0
```

Fit a lens separately:

```bash
python main.py fit-lens \
  --model /models/gemma-4-12b-it \
  --layers 0,1,2,3,4,5 \
  --calibration-text data/calibration.txt \
  --lens runs/gemma-lens.safetensors
```

Then run collection, OpenRouter judging, export, and all three trainers:

```bash
python main.py all \
  --model /models/gemma-4-12b-it \
  --lens runs/gemma-lens.safetensors \
  --layers 0,1,2,3,4,5 \
  --input data/simpleqa.jsonl \
  --collection-dir runs/simpleqa-collection \
  --export-dir dataset/simpleqa-export \
  --output results/simpleqa-study
```

Omit `--lens` and provide `--calibration-text` to let `all` fit the lens first. Collection and judging are resumable when the same output directories are reused. Export requires at least three distinct questions; meaningful classifier evaluation requires enough judged examples of both classes in every split.

Manual onset positions cannot be inferred automatically. Fresh runs therefore use answer-level labels and `position_invariant` supervision; the exporter deliberately leaves `hallucinated_tokens` empty rather than fabricating onset labels.

## Data and feature contract

Each visible generated-token position contains, for every selected source layer:

- 20 top readout logits.
- Full-vocabulary softmax entropy.
- The margin between the largest and second-largest logits.

That is **22 features per layer**. The raw final-model output head stores the same 22-value diagnostic separately as `output_baseline.*`.

Prediction-step alignment is fixed:

- Row 0 observes the final prompt state before token 0 is generated.
- Row `s > 0` observes the state after generated token `s-1` is consumed.
- The feature row predicts risk associated with the next generated token, not a hidden state copied from the token being classified.

Raw collection output and trainer output are intentionally different schemas:

```text
raw collection -> OpenRouter judgments -> hallucinot export -> remote-jspace-1 -> trainers
```

The individual stages are available as `main.py collect`, `main.py judge`, and `main.py export`.

## Optional study arms

### TruthfulQA baseline

```bash
python main.py baseline --n 50 --out results/baseline.jsonl
```

Use `--mock` for a no-network plumbing check. Include the real or mock baseline in an `all` run with `--include-baseline` or `--include-baseline --mock-baseline`.

### Quantization study

Install the extra dependencies and run all six conditions:

```bash
python main.py setup --quant
python main.py quantize --full
```

The default is 256 questions rather than the full benchmark:

```bash
python main.py quantize --max-questions 256 --output results/simpleqa_gemma4_quant
```

Use `--preflight` to validate model loading without paid judging. The script checkpoints and resumes generations, judgments, metrics, bootstrap intervals, and plots. Add `--include-quantization` to `all` only on a suitable CUDA machine.

### Difficulty/source-matched analysis

A local ModernBERT checkpoint is required for the matching arm:

```bash
python main.py matched \
  --run-dir /path/to/export \
  --model-dir /models/modernbert-large \
  --output results/difficulty_matched
```

No paid pair-judging request is sent unless `--execute-judge` is present. The question-only MLP uses local eligibility, embedding, and cosine-pairing artifacts and never calls an LLM. Existing artifacts can be evaluated directly:

```bash
python main.py question-only \
  --input-dir results/difficulty_matched \
  --output results/difficulty_matched/question_only
```

## Command reference

| Command | Purpose |
|---|---|
| `setup` | Create the environment, install dependencies, create `.env` |
| `test` | Run root, collector, and matching tests |
| `smoke` | Run the deterministic tiny-model collection fixture |
| `prepare-simpleqa` | Download and sample SimpleQA |
| `fit-lens` | Fit and save model-specific Jacobian transports |
| `collect` | Generate and save resumable trajectories |
| `judge` | Grade a raw collection through OpenRouter |
| `export` | Convert judged raw output to `remote-jspace-1` |
| `train` | Train MLP, dual encoder, and GRU on an existing export |
| `all` | Connect fresh collection or an existing export to the core study |
| `baseline` | Run the TruthfulQA baseline |
| `quantize` | Run the quantization/prompting study |
| `matched` | Build matched pairs and run question-only controls |
| `question-only` | Re-evaluate existing matching artifacts |

Run `python main.py COMMAND --help` for all options. `--skip-install`, placed before the command, prevents dependency installation when using an already prepared environment.

## Published reference results

The checked-in historical artifacts were produced on the combined SimpleQA/EasyballQA export. These are reference results, not outputs of the CPU smoke test:

| Model | Labeling | Test answer-level AUROC |
|---|---|---:|
| MLP (`intermediate_late`) | `claude_onset` / prefix | 0.814 |
| GRU | `binary_clean` / position-invariant | 0.941 max-pooled |
| Dual encoder | `binary_clean` / position-invariant | 0.925 |

The MLP number is not directly comparable to the other two because prefix/onset supervision is a harder and different task. Position-invariant labels repeat an answer-level verdict over visible tokens and can include tokens after an error has already appeared. Always report the labeling mode and within-source metrics alongside pooled metrics.

See `docs/`, `hallucinot/docs/`, and `probe/README.md` for design notes, earlier ablations, and limitations. `mlp/CHANGELOG_GRU_EXPERIMENTS.md` preserves the original GRU experiment history.

## Development and reproducibility

```bash
python main.py test
python main.py smoke
```

Dependencies are declared in the root and `hallucinot/pyproject.toml`. The collector pins the model-critical stack and Jacobian-lens commit. Every training run writes its arguments and metrics; the core pipeline writes `pipeline_manifest.json`. The orchestrator never deletes older results. Timestamped GRU runs are preserved; reusing the same `--output` may overwrite the fixed MLP and dual-encoder output files.
