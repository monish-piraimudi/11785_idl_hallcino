# HalluciNOT

## Baseline

A research pipeline evaluating how **model quantization and uncertainty-aware prompting** affect factual accuracy, hallucination rates, and abstention in Gemma 4 12B.
This experiment evaluates `google/gemma-4-12B-it` on the [SimpleQA](https://huggingface.co/datasets/OpenEvals/SimpleQA) benchmark across six configurations:

| Precision | Baseline | Uncertainty-aware |
|---|---|---|
| BF16 | ✓ | ✓ |
| FP8 | ✓ | ✓ |
| FP4 | ✓ | ✓ |

- **Baseline:** Standard factual question answering.
- **Uncertainty-aware:** Instructs the model to respond with "I don't know" when insufficiently confident.

FP8 uses fine-grained quantization through Transformers, while FP4 uses bitsandbytes.

## Evaluation

Responses are evaluated using Nemotron 3 Ultra through OpenRouter and classified as **correct**, **incorrect**, or **not attempted**.

Key metrics include:

- **Accuracy:** Fraction of questions answered correctly.
- **Hallucination rate:** Fraction of attempted answers that are incorrect.
- **Abstention rate:** Fraction of questions the model declines to answer.
- **Coverage:** Fraction of questions attempted.
- **SimpleQA F-score:** Harmonic mean of overall and attempted accuracy.

The pipeline also computes bootstrap confidence intervals and generates comparison plots.

## Setup

Install dependencies:

```bash
pip install "transformers>=5.10.1" datasets accelerate \
  openai huggingface_hub matplotlib numpy pandas scipy \
  packaging "bitsandbytes>=0.46.1"
```

Configure credentials:

```bash
export HF_TOKEN="your_huggingface_token"
export OPENROUTER_API_KEY="your_openrouter_api_key"
```

Run on a CUDA-enabled GPU:

```bash
python simpleqa_quantization.py
```

By default, the experiment evaluates 256 questions. Set `MAX_QUESTIONS = None` for the full benchmark.

## Outputs

Results are saved to `simpleqa_gemma4_quant/`, including:

- `gemma_outputs.json` — Generated model responses
- `judge_results.json` — LLM judge classifications
- `judge_details.csv` — Per-question evaluation details
- `metrics.csv` — Aggregate performance metrics
- `results_table.tex` — LaTeX results table
- Bootstrap confidence intervals and comparison plots

The pipeline supports automatic checkpointing, resuming interrupted runs, quantization validation, and CUDA out-of-memory recovery.

## Ablation 3: layer selection for the J-Space hallucination probe

Everything below is the Ablation 3 deliverable: does probing intermediate/late J-Space
layers (rather than the raw final-layer output logits, or other layer subsets) let a small
classifier detect a hallucination *before* it's fully generated. This section exists to make
writing the report fast -- it has the methodology, the commands, the headline numbers, and
every honest caveat and dead end we hit, with pointers to the exact file that backs each claim.

### Data

One collection run of Gemma 4 12B over two question sets, saved as a zip export containing,
per generated answer token: J-Space features at 47 fitted decoder blocks (top-20 vocab
logits + softmax entropy + top-score margin = 22 features/layer) and the raw final-layer
output-head logits (`output_baseline.*`) as a non-J-Space comparison point.

- **SimpleQA**: 2,666 examples, 1,506 hallucinated / 1,160 correct (binary_clean grade).
- **EasyballQA**: 2,666 examples, 210 hallucinated / 2,456 correct (binary_clean grade).

Two label sources, both covering every example of both sources (see
`probe/real_data.py` docstrings for the exact mechanics):

- **`binary_clean`**: a full-coverage re-judge (`binary_clean_labels.jsonl` in the export)
  that fixed the original judge's bug of scoring refusals ("I don't know") as hallucinated.
  Whole-answer label only -- no claim as to *where* in the answer things went wrong.
- **`claude_onset`**: `hallucinot/data/{simpleqa,easyballqa}_onset_labels.jsonl`. For every
  hallucinated example, we (Claude, reading the answer against its reference directly, not
  reusing either automated judge's claim spans) hand-placed the token row where the
  hallucination actually starts. Used with `label_mode="prefix"`, which truncates each
  hallucinated example's rows at that onset (everything after is dropped, not mislabeled) --
  this is what lets a classifier be scored on catching a hallucination *before* it's complete,
  not just recognizing a whole answer that's already fully wrong. ~17% of hallucinated
  SimpleQA examples (and a similar fraction of EasyballQA's, which is only 210 examples total,
  so treat that side as a small sample) were too ambiguous to place an onset in and are
  skipped under `label_mode="prefix"`, not guessed at -- see `n_skipped_unlabeled` in any
  run's `metrics.json`.
  - Caveat surfaced while labeling EasyballQA: a handful of examples have a judge `reason`
    field that's garbled/mismatched to the question (reads like it's about a different
    example entirely), with an answer that otherwise matches the reference verbatim. These
    are still labeled "hallucinated" (we didn't re-judge correctness, only placed onsets for
    whatever the judge already decided) -- worth a manual spot check before citing EasyballQA
    numbers as clean.

`label_mode="position_invariant"` is the other option: the whole-answer label is repeated
onto every token row, no truncation. This is what Monish's GRU script and case_01-05 layer
ablations use by default ("weak_repeat_sentence_label") -- it's an easier task (any token of
a hallucinated answer counts as a hit) and the two label modes are **not comparable to each
other** on the same AUROC scale. The MLP results below use `claude_onset`/`prefix` (the harder,
more precise task); GRU and the dual encoder use `binary_clean`/`position_invariant` to match
their existing convention.

### Models compared

1. **MLP** (`probe/train_real.py`, `probe/model.py`) -- the Ablation 3 probe itself. Per-layer
   LayerFusion (concat) over a chosen layer subset -> 256->128->64->1 MLP. Layer-selection
   strategies live in `probe/layers.py`; Ablation 3's own pick is `intermediate_late`
   (layers 19, 26, 33, 40, 43 of 47).
2. **GRU** (`mlp/train_jspace_gru.py`) -- Monish's causal, block-aware GRU: a shared 22->8
   per-block encoder + learned per-block identity vectors for all 47 blocks, concatenated,
   projected to 32, fed into a 1-layer causal GRU (hidden size 16; 15,105 parameters total).
   Pulled from the `results` branch's `train_jspace_gru.py`; one compatibility patch was
   needed (`mlp/train_jspace_gru.py`'s judge-file integrity check expected a
   `generation_sha256` field that this run's re-judged `judges/*.json` files no longer carry --
   patched to skip that check when the field is absent, everything else is his script
   unmodified). See `mlp/CHANGELOG_GRU_EXPERIMENTS.md` (pulled from his `results` branch) for
   his own writeup of this script's iteration history.
3. **Dual encoder** (`probe/dual_encoder.py`, `probe/train_dual_encoder.py`) -- J-Space over
   *all* 47 fitted layers (concat) + a frozen `answerdotai/ModernBERT-base` embedding of
   "Question + Answer" (mean-pooled over tokens, `probe/text_embeddings.py`), each projected
   and concatenated into a small fusion MLP. This reimplements case_05_dual_encoder's design
   ourselves: that case's own `train.ipynb` imports a `shared/` package (`shared.data`,
   `shared.train`, `shared.text`) that was never pushed to any branch, so it isn't runnable as
   committed. One simplification from its spec: we embed the question+answer once per example
   rather than re-embedding a growing per-token answer prefix, since under
   `position_invariant` labeling the supervision target doesn't change across an answer's
   tokens either -- a growing-prefix encode would cost one ModernBERT forward pass per
   generated token for no difference in what's being learned.

### Reproducing everything

```bash
./run_full_pipeline.sh /path/to/export_or.zip
```

Runs the MLP, builds the ModernBERT text-embedding cache, trains the dual encoder, then runs
Monish's GRU script -- in that order, matching `results/full_pipeline/{mlp,dual_encoder,gru}/`.
Takes roughly 10-15 minutes on a CPU-only machine (M-series Mac); the GRU step (full mode,
patience 100) is almost all of that. The `.zip` export is extracted once into `dataset/`
(gitignored -- it's ~4GB unzipped) and reused on subsequent runs.

The EasyballQA onset-row labeling (`hallucinot/data/easyballqa_onset_labels.jsonl`) is **not**
re-run by this script -- it's a one-time hand-judging pass (done once, by Claude, across four
parallel batches) baked into a checked-in file, the same way the SimpleQA onset file already
was. There's nothing mechanical to re-run there short of re-doing the judging itself.

### Results

All three trained/evaluated on SimpleQA+EasyballQA combined (`results/full_pipeline/*/metrics.json`
has the full per-split, per-source breakdown; numbers below are test split, answer-level,
max-pooled over an answer's token rows):

| Model | Labeling | Test AUROC (pooled) | SimpleQA-only | EasyballQA-only |
|---|---|---:|---:|---:|
| MLP (`intermediate_late`) | `claude_onset` / prefix | 0.814 | -- | -- |
| GRU | `binary_clean` / position-invariant | 0.941 (max-pool) / 0.940 (mean-pool) | 0.908 | 0.894 |
| Dual encoder | `binary_clean` / position-invariant | 0.925 | 0.902 | 0.866 |

The MLP number is **not directly comparable** to the other two -- it's solving the harder
prefix/onset task (localizing where a hallucination starts, scored only up to that point),
while GRU and the dual encoder solve the easier copied-whole-answer-label task. If the report
needs an apples-to-apples MLP vs. GRU vs. dual-encoder comparison, rerun the MLP with
`--label-source binary_clean --label-mode position_invariant` first.

Both GRU and the dual encoder show much closer SimpleQA-vs-EasyballQA agreement here than an
earlier GRU run on this same data did (Monish's `CHANGELOG_GRU_EXPERIMENTS.md` logs a pooled
AUROC of 0.933 against a within-SimpleQA AUROC of 0.655 for his original merged-source run) --
but EasyballQA's positive class is only 210 examples total, so its number is directional, not
final.

### Other things we tried and what they showed (for the report's limitations section)

- **Lead time** (`results/lead_time/lead_time_by_method.json`): across six layer-selection
  configs (Ablation 3's own, random-5, random-3, early-only, early+one-late, raw final-layer
  logits), mean warning time before a hallucination completes is essentially the same,
  **~10 generated tokens**, regardless of which layers are used (9.8-10.6 token range).
  Layer choice doesn't move this number much in this data.
- **The classifier almost never correctly flags a genuine correct answer.** Within SimpleQA's
  "correct" class, 93.6% are refusal-style ("I don't know") and only 6.4% (74 examples total,
  60/8/6 across train/val/test) are real factual correctness. The classifier defaults to
  flagging real-correct answers as hallucinated essentially 100% of the time. Verified this is
  a data-scarcity problem, not a training-procedure problem, by trying three separate fixes,
  none of which worked:
  1. Weighted loss / regularization sweeps (`probe/losses.py`'s `weights` param on
     `per_answer_bce_loss`) -- higher positive-class boost monotonically *hurt* overall AUROC
     (0.894 -> 0.803 -> 0.704) without fixing recall on real-correct answers; heavy
     regularization just collapsed the model to a constant output (AUROC 0.500).
  2. Augmenting with EasyballQA's real-correct answers (it has 2,455 of them) -- rejected
     before running it: EasyballQA's question style is different enough that a classifier
     could just learn source identity as a shortcut (see the source-leakage point above).
  3. Isolating the subproblem -- drop all refusal-style correct answers from training/eval,
     train only on hallucinated-vs-genuine-correct SimpleQA examples. Still flagged 6/6 test
     real-correct answers as hallucinated, at a *worse* AUROC (0.642) than the unfiltered run,
     because the fix didn't add any of the missing data -- there are still only 60 real-correct
     training examples either way.
- **Source identity alone is a strong predictor** of the binary_clean label (reported
  elsewhere as AUROC ~0.922 using only which dataset a question came from) -- which is why
  every pooled SimpleQA+EasyballQA number above should be read alongside its within-source
  breakdown, not instead of it.

### File map

- `probe/real_data.py` -- the loader (label sources/modes, layer-selection, source filtering).
- `probe/layers.py` -- layer-selection strategies (`LAYER_STRATEGIES`).
- `probe/model.py`, `probe/dual_encoder.py` -- MLP and dual-encoder architectures.
- `probe/train_real.py`, `probe/train_dual_encoder.py`, `mlp/train_jspace_gru.py` -- the three
  training entry points `run_full_pipeline.sh` calls (`mlp/CHANGELOG_GRU_EXPERIMENTS.md` and
  `mlp/requirements-gru.txt` are Monish's own notes/deps for the GRU script, pulled in alongside it).
- `probe/report.py` -- shared token/answer-level AUROC+AP reporting used by the MLP and
  dual-encoder scripts, so their output is directly comparable.
- `hallucinot/data/simpleqa_onset_labels.jsonl`, `hallucinot/data/easyballqa_onset_labels.jsonl`
  -- the hand-placed onset labels behind `label_source="claude_onset"`.
- `results/full_pipeline/` -- the latest run of all three models (what the table above is from).
- `results/lead_time/`, `results/ablation3_intermediate_late/`, `results/*_comparison*/` --
  earlier Ablation 3 sweeps (layer count, architecture/fusion mode, lead time) from before the
  combined-dataset pipeline existed; still valid, just on SimpleQA only with the labeling
  conventions current at the time each was run (check each directory's own `metrics.json`
  `args` field for exactly which).
