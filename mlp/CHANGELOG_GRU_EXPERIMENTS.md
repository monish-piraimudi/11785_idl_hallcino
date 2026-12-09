# J-Space GRU: implementation and experiment change log

**Prepared:** 2026-11-30  
**Purpose:** Document how the runnable trainer differs from the original notebook, what training runs were completed, and what the current results can support.

## Executive summary

The original notebook implemented a claim-boundary, pre-claim-prefix experiment. The current command-line script defaults to copying each LLM judge's answer-level `correct` or `hallucinated` label onto every non-special generated answer token. It now also exposes the prefix-based target through `--target preclaim_prefix`; that mode maps judge claim character offsets to generated tokens automatically. The prefix mode has not yet been trained as a new run. Neither mode uses manually supplied per-token labels.

There are **six runs with training histories** in `results/`. One additional run directory contains only an audit and stopped before model training. These were iterative experiments, not a formal ablation study: multiple factors changed between several runs, there was one seed, and the same 64-answer test split was inspected repeatedly. Therefore, comparisons are exploratory and do not establish that any one architectural or optimizer change caused a performance difference.

The final block-aware model has **15,105 parameters**, preserves all 47 block positions without averaging, and selects checkpoints by mean-pooled answer-level validation AP. Its test point estimates are above the random-ranking baselines, but performance is modest and the test set is small: answer-level mean-pooling AP is 0.683 on 64 answers, while copied-label token AP is 0.536 on 829 highly correlated token positions. Neither number demonstrates human-validated token localization.

## How the runner differs from the original notebook

The original file is [`JSpace_GRU_Handoff.ipynb`](JSpace_GRU_Handoff.ipynb). Its first Markdown cell now clarifies that it retains the older pre-claim-prefix experiment; the all-token experiment is run by [`train_jspace_gru.py`](train_jspace_gru.py). The notebook was not converted into a cell-for-cell equivalent of the current trainer.

| Area | Original notebook | Current script |
|---|---|---|
| Execution | Colab notebook cells, Google Drive paths, default `MODE="smoke"` | Local CLI, timestamped output folders under `mlp/results/`, CLI arguments for data root, device, source, epochs, and patience |
| Supervision | Finds the earliest relevant judge claim span and labels predictor positions through that boundary; later positions are ignored | `--target all_tokens` (default) repeats the answer class across visible tokens. `--target preclaim_prefix` uses the earliest aligned claim span and ignores later positions. Both use automatic judge-to-token alignment; neither requires manual token labels |
| Sources | Processes the merged dataset | Defaults to `SimpleQA` only; `--source-filter all` is available for a secondary mixed-source analysis |
| Feature input | 47 blocks × (top-20 scores + entropy + top-score margin) = 47 × 22 = 1,034 values per token, flattened | Same trajectory values and token alignment; final model reshapes the 1,034 values into 47 ordered blocks of 22 features |
| Model | Dense 1,034→128 projection, LayerNorm/GELU/dropout 0.1, one-layer causal GRU with 64 hidden units, token head | Shared per-block 22→8 encoder, learned block-identity vectors, concatenation of all 47 block codes, 376→32 projection, causal GRU with 16 hidden units, stronger dropout; 15,105 parameters |
| Loss | Token-weighted BCE; class weight is based on supervised token counts | Per-answer mean token loss, then batch mean; positive-class weight is based on answer counts |
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-4 | AdamW, learning rate 3e-4, weight decay 1e-2 |
| Selection/stopping | Best validation token AP; 20-epoch full-mode cap and patience 4 | Best mean-pooled answer-level validation AP; full-mode cap 500 and patience 100 |
| Evaluation | Threshold by validation F1; answer risk aggregated by maximum token/prefix risk | Validation-only thresholds; reports token metrics and both maximum- and mean-pooled answer metrics |

The block-aware model does **not average transformer blocks**. Each block gets a learned identity and its encoded vector remains in its own ordered position after concatenation. The shared encoder reduces parameters while the learned identities and separate concatenated positions allow block-specific signals to remain distinguishable.

The `preclaim_prefix` option now restores the prefix target in the current CLI runner. It selects the earliest judge claim classified `contradicted_incorrect` for a hallucinated answer and the earliest `supported_correct` claim for a correct answer. The span's character offsets are checked against the answer text, then matched to the first overlapping non-special generated token. Predictor positions through that boundary are labeled with the answer class; later positions are ignored. Rows without a valid, aligned relevant span are recorded as excluded by the label policy. This uses the judge's claim annotations already saved with each record; it does not create ground-truth token labels.

The input consists of compact numeric J-Space features, not full-vocabulary score vectors. The GRU emits one score for each generated answer-token predictor position using that position and earlier positions. Special tokens are excluded from loss and metrics. The script validates trajectory/token alignment and saves audits, configurations, histories, checkpoints, thresholds, and prediction files.

## Data, labels, and splits

The runs use the fixed split assignments recorded in the source `index.json`, with run ID `remote-20261119T005155Z-b616a47e` and index SHA-256 `b2b0e9e3c463f94265f6205ebade7a58abe230552ee63282cf45d3c256e8ed26`. The final default filters to SimpleQA and keeps only rows with a completed binary judge classification (`correct` or `hallucinated`) and a valid trajectory. Abstentions, insufficient-reference cases, uncertain/no-response rows, missing labels, invalid rows, and EasyBallQA rows are not included in that SimpleQA training run.

Only **632 of 2,666 SimpleQA records** were eligible in the final source-filtered run:

| Split | Answers | Hallucinated | Correct | Supervised token positions (positive / negative) |
|---|---:|---:|---:|---:|
| Train | 504 | 277 | 227 | 3,116 / 3,716 |
| Validation | 64 | 31 | 33 | 322 / 522 |
| Test | 64 | 32 | 32 | 303 / 526 |

The eligible subset is close to balanced by answer label. It is not the natural hallucination prevalence of SimpleQA and should not be treated as a calibrated deployment sample. Although there are hundreds of token positions per split, token positions from the same answer are correlated; the independent evaluation unit is the answer (64 in validation and 64 in test).

The current all-token target repeats one judge label across an entire answer. For a hallucinated answer, even tokens before the factual error receive label 1; for a correct answer, every visible token receives label 0. This makes token-level scores a diagnostic against copied sentence labels, not ground-truth labels of the hallucinating token or claim span. The judge itself is an automated annotator, not human-verified ground truth.

## Completed runs and changes

There were **six runs with training histories** and one failed preprocessing attempt. The output directory timestamp is shown below. “Formal ablations” is a separate count: **zero**. A formal ablation would change one factor at a time under otherwise matched conditions and preferably repeat seeds; several of these runs changed the target, source composition, loss, stopping rule, or model together.

| Output folder | What changed | Training/checkpoint outcome |
|---|---|---|
| `full_gru_20261130_183202` | Preprocessing/audit attempt | Stopped before fitting because audit rows had errors. It has audit files but no training history or run configuration; it is not a trained model. |
| `full_gru_20261130_183650` | Original pre-claim-prefix labels; merged SimpleQA + EasyBallQA; original 128/64 GRU and optimizer | 2,427 train / 302 validation / 303 test answers; best epoch 5. Test pooled token AP 0.557 and answer AP 0.644. |
| `full_gru_20261130_184938` | Changed to copy the answer label to all visible tokens; retained both sources and the larger model; token-level class weighting | 2,429 / 302 / 304 answers; best epoch 4. Test pooled token AP 0.564, answer AP 0.628. |
| `full_gru_simpleqa_20261130_185611` | SimpleQA-only; per-answer loss averaging and answer-count class weighting; original 128/64 model; max 20 epochs, patience 4 | 504 / 64 / 64 answers; trained 7 epochs; best epoch 3. Test token AP 0.553 and answer AP 0.717. |
| `full_gru_simpleqa_20261130_200558` | Same data/model as previous run; max 50, patience 10 | Trained 13 epochs; best epoch remained 3. Best checkpoint and test metrics were unchanged. |
| `full_gru_simpleqa_20261130_200907` | Same data/model; max 500, patience 100 | Trained 103 epochs; best epoch remained 3. Best checkpoint and test metrics were unchanged despite much longer training. |
| `full_gru_simpleqa_20261130_201722` | Smaller block-aware model; stronger regularization; lower learning rate; model selection changed to mean-pooled answer AP | Trained 140 epochs; best epoch 40 by answer-level mean AP. It used the all-token target. Test metrics are summarized below. |

The run `20261130_183650` is the pre-claim-prefix training run recorded in its `run_config.json`. Its pooled test AUROC was 0.928 at answer level, but within SimpleQA it was 0.652; EasyBallQA test had only 2 positive answers out of 240. The mixed-source AUROC therefore does not represent a clean within-dataset estimate.

The all-source, all-token run `20261130_184938` shows the same issue: test answer AUROC was 0.933 pooled, but 0.655 within SimpleQA. EasyBallQA had only 2 positive answers out of 240 (and only 6 positive token positions out of 1,414). Source identity and the very different label prevalences can make pooled discrimination look stronger than within-source discrimination. This is why the later primary runs filter to SimpleQA.

The three SimpleQA runs with the original larger GRU are the closest controlled comparison. Their data, seed, model, and checkpoint selection were the same; only epoch cap/patience changed. The best checkpoint was epoch 3 each time, and the final metrics were identical. Extending training did not improve the selected model; the live model continued to overfit while the trainer retained the earlier best checkpoint.

## Results for the final block-aware run

The final run selected epoch **40** because it achieved the best validation mean-pooled answer AP (0.738). It later stopped at epoch 140 after 100 epochs without a new best score. The following test results are from the restored epoch-40 checkpoint.

| Evaluation | Test n | Prevalence baseline AP | AP | AUROC | F1 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Copied-label token scores | 829 positions from 64 answers | 0.366 | 0.536 | 0.638 | 0.538 | 0.395 | 0.842 | 0.472 |
| Answer score, max token probability | 64 answers | 0.500 | 0.694 | 0.658 | 0.588 | 0.556 | 0.625 | 0.563 |
| Answer score, mean token probability | 64 answers | 0.500 | 0.683 | 0.691 | 0.657 | 0.605 | 0.719 | 0.625 |

The token threshold (0.284) and answer thresholds (0.629 max-pool; 0.396 mean-pool) were selected using validation data. The answer-level mean-pooled F1 is the strongest thresholded result in this run, but AP/AUROC are more useful for comparing rankings independently of a single threshold. AP baselines equal each evaluation set's positive prevalence.

## What the results suggest

1. **There is some answer-level ranking signal.** In the final run, mean-pooled answer AP is 0.683 against a 0.500 baseline, with test AUROC 0.691. This is above chance in this sample, but not strong enough to claim a dependable detector.
2. **Token localization remains unproven.** Token AP is 0.536 against a 0.366 copied-label baseline and AUROC is 0.638. The labels are sentence labels repeated over tokens, so these metrics cannot establish that the model points to the actual hallucinated word or claim.
3. **The smaller model did not clearly outperform the earlier model.** On the same 64-answer test split, the previous larger model had max-pooled answer AP 0.717; the block-aware run has max-pooled answer AP 0.694. Their checkpoint selection differs, and the test set is too small for a confident architecture comparison.
4. **Longer training does not solve the data/label limitation.** For the original model, the checkpoint remained at epoch 3 even when training ran to epoch 103. The training loss continued falling while validation performance degraded. More epochs are not evidence of improved generalization.
5. **Pooled metrics from mixed sources are not suitable as the headline result.** SimpleQA and EasyBallQA have very different judge-label distributions. Report source-filtered results, and treat all-source comparisons as secondary domain-shift experiments.

## Interpretation limits and reporting recommendations

- There is one seed and only 64 held-out test answers. A few changed answers can noticeably move answer metrics. No confidence intervals or repeated-seed/cross-validation estimates were run.
- This same test split has been inspected across multiple iterations, so it is now development data rather than an untouched final test set. Reserve a new holdout or use a preplanned grouped cross-validation protocol before making a final performance claim.
- The selected SimpleQA records are conditioned on the judge returning `correct` or `hallucinated` and on having usable trajectory data. Results do not cover abstentions, uncertain answers, missing references, or other excluded cases.
- The label source is the OpenRouter LLM judge annotation stored with the records. These are not human-confirmed answer labels, and the all-token expansion introduces additional token-label noise.
- The run config records seed, split/input hash, architecture, optimizer, class weight, epoch cap, and patience. Per-run `training_history.csv`, `dataset_audit.csv`, `dataset_summary.csv`, `evaluation_metrics.csv`, `thresholds.json`, and predictions are the detailed audit trail. For the final run, see `results/full_gru_simpleqa_20261130_201722/`.
- No formal component ablations, repeated seeds, hyperparameter search, or human token-label evaluation have been completed. The current results should be described as exploratory pilot results.

## Reproducing the current script run

From the `mlp` directory, with the environment in `requirements-gru.txt` installed:

```powershell
python train_jspace_gru.py --mode full --device cuda --source-filter simpleqa --epochs 500 --patience 100
```

Each run creates a new timestamped result directory; prior outputs are not overwritten.

To run the current block-aware GRU with the prefix-before-claim target and the same judge-span alignment logic as the original notebook:

```powershell
python train_jspace_gru.py --mode full --device cuda --source-filter simpleqa --target preclaim_prefix --epochs 500 --patience 100
```

This is a new experiment configuration, not an exact reproduction of the original notebook: it uses the current smaller block-aware model, per-answer loss weighting, and answer-level validation selection. Compare it with an all-token run using the same script version and split; interpret the difference as a target comparison, not a claim that one model is universally better.
