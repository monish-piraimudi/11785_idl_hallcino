"""Per-answer-weighted loss, matching the training objective documented in
hallucinot/docs/CLASSIFIER_DESIGN.md:

    L = (1/N) sum_i (1/T_i) sum_t BCEWithLogits(s_i,t, Y_i)

Every answer gets equal total weight regardless of how many tokens it
generated. A flat mean over all rows (plain BCEWithLogitsLoss on the
concatenated batch) would overweight longer answers, since they contribute
more rows.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def per_answer_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    group_ids: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean-of-means: average BCE within each group (answer), then average
    those group means across groups.

    `weights`, if given, is a per-row tensor (same shape as `labels`) carrying each row's
    answer-level weight (every row of one answer should share the same value) -- used to
    upweight a rare, specifically-interesting subgroup (e.g. genuine correct answers, as
    opposed to the much more common refusal-style correct answers) without changing how
    within-answer tokens are averaged. Without it, every answer gets equal weight."""
    per_row = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    unique_ids, inverse = torch.unique(group_ids, return_inverse=True)
    sums = torch.zeros(unique_ids.numel(), dtype=per_row.dtype)
    sums.index_add_(0, inverse, per_row)
    counts = torch.zeros(unique_ids.numel(), dtype=per_row.dtype)
    counts.index_add_(0, inverse, torch.ones_like(per_row))
    group_means = sums / counts
    if weights is None:
        return group_means.mean()
    group_weights = torch.zeros(unique_ids.numel(), dtype=per_row.dtype)
    group_weights.index_add_(0, inverse, weights)
    group_weights = group_weights / counts  # weights are constant per answer; this just unbroadcasts them
    return (group_means * group_weights).sum() / group_weights.sum()
