"""Dual-encoder probe: frozen ModernBERT question/answer embedding concatenated with the
J-Space MLP branch, matching case_05_dual_encoder's design (Monish's `shared/` module for
that case was never pushed to the repo, so this is our own compatible implementation --
see probe/train_dual_encoder.py). One simplification from the original case_05 spec: we
embed the whole question+answer once per example rather than a growing per-token answer
prefix, since the label itself (position_invariant / binary_clean) is also constant across
an answer's tokens here -- a per-token-growing text encode would cost one ModernBERT forward
pass per generated token instead of one per answer, for no difference in supervision signal.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from probe.model import LayerFusion


class DualEncoderProbe(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_layers: int,
        text_dim: int = 768,
        j_hidden: int = 256,
        text_hidden: int = 128,
        fusion_hidden: int = 128,
    ):
        super().__init__()
        self.fusion = LayerFusion(feature_dim, num_layers, mode="concat")
        self.j_proj = nn.Sequential(nn.Linear(self.fusion.output_dim, j_hidden), nn.ReLU())
        self.text_proj = nn.Sequential(nn.Linear(text_dim, text_hidden), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(j_hidden + text_hidden, fusion_hidden), nn.ReLU(), nn.Linear(fusion_hidden, 1)
        )

    def forward(self, x: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        j = self.j_proj(self.fusion(x))
        t = self.text_proj(text_emb)
        return self.head(torch.cat([j, t], dim=-1)).squeeze(-1)

    def predict_proba(self, x: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x, text_emb))
