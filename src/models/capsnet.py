"""
Geo-ResAttnCapsNet+ v3 — Depth-aware hierarchical geological network.

Architecture:
  1. Random Fourier Feature encoding of 4-D coordinates
  2. Multi-Head Spatial Cross-Attention (2 layers) over k-NN tokens
  3. IDW-weighted context pooling & feature fusion
  4. Primary-to-Digit Capsule dynamic routing
  5. Focal–Margin hybrid loss for class-imbalanced geological data

References:
  He et al. (Measurement, 2025) — CapsNet for geological classification
  Wellmann & Caumon (2018)       — Geological modelling rules
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════
# Utility
# ══════════════════════════════════════════════════════════════════════════

def squash(tensor: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Non-linear squashing: scales capsule vectors to (0, 1) length."""
    sq_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
    return (sq_norm / (1.0 + sq_norm)) * tensor / torch.sqrt(sq_norm + eps)


# ══════════════════════════════════════════════════════════════════════════
# Building Blocks
# ══════════════════════════════════════════════════════════════════════════

class RandomFourierEncoding(nn.Module):
    """
    Map low-dimensional coordinates to a high-dimensional feature space
    via random Fourier features (Rahimi & Recht, 2007).

    ``out_dim = in_dim + 2 * num_freqs``
    """

    def __init__(self, in_dim: int = 4, num_freqs: int = 64, scale: float = 2.0):
        super().__init__()
        self.register_buffer("B", torch.randn(in_dim, num_freqs) * scale)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (coords @ self.B)
        return torch.cat([coords, torch.sin(proj), torch.cos(proj)], dim=-1)


class PreNormResMLP(nn.Module):
    """Pre-LayerNorm residual MLP block."""

    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim),
            nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DigitCapsLayer(nn.Module):
    """
    Digit-capsule layer with dynamic routing-by-agreement.

    Transforms ``in_caps`` primary capsules of dimension ``in_dim``
    into ``num_classes`` output capsules of dimension ``caps_dim``.
    """

    def __init__(
        self,
        in_caps: int,
        in_dim: int,
        num_classes: int,
        caps_dim: int = 16,
        routing_iters: int = 3,
    ):
        super().__init__()
        self.in_caps = in_caps
        self.num_classes = num_classes
        self.routing_iters = routing_iters
        self.W = nn.Parameter(
            0.05 * torch.randn(1, in_caps, num_classes, caps_dim, in_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        u_hat = torch.matmul(
            self.W, x.unsqueeze(2).unsqueeze(-1)
        ).squeeze(-1)
        b_ij = torch.zeros(B, self.in_caps, self.num_classes, 1, device=x.device)
        u_hat_det = u_hat.detach()

        for it in range(self.routing_iters):
            c_ij = F.softmax(b_ij, dim=2)
            if it == self.routing_iters - 1:
                v_j = squash((c_ij * u_hat).sum(dim=1), dim=-1)
            else:
                v_j = squash((c_ij * u_hat_det).sum(dim=1), dim=-1)
                b_ij = b_ij + (u_hat_det * v_j.unsqueeze(1)).sum(
                    dim=-1, keepdim=True
                )
        return v_j


# ══════════════════════════════════════════════════════════════════════════
# Loss
# ══════════════════════════════════════════════════════════════════════════

class FocalMarginHybridLoss(nn.Module):
    """
    Combined capsule margin loss + focal cross-entropy for imbalanced
    geological class distributions.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        m_plus: float = 0.9,
        m_minus: float = 0.1,
        lam: float = 0.5,
        gamma: float = 1.5,
        alpha_ce: float = 0.35,
    ):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.m_plus = m_plus
        self.m_minus = m_minus
        self.lam = lam
        self.gamma = gamma
        self.alpha_ce = alpha_ce

    def forward(
        self, v_caps: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        lengths = torch.sqrt((v_caps ** 2).sum(dim=-1) + 1e-8)
        t_oh = F.one_hot(targets, num_classes=lengths.size(1)).float()

        margin = (
            t_oh * (F.relu(self.m_plus - lengths) ** 2)
            + self.lam * (1.0 - t_oh) * (F.relu(lengths - self.m_minus) ** 2)
        )
        if self.class_weights is not None:
            margin_loss = (
                margin.sum(dim=-1) * self.class_weights[targets]
            ).mean()
        else:
            margin_loss = margin.sum(dim=-1).mean()

        ce = F.cross_entropy(
            lengths * 6.0,
            targets,
            weight=self.class_weights,
            reduction="none",
        )
        focal_ce = (((1.0 - torch.exp(-ce)) ** self.gamma) * ce).mean()
        return margin_loss + self.alpha_ce * focal_ce


# ══════════════════════════════════════════════════════════════════════════
# Main Network
# ══════════════════════════════════════════════════════════════════════════

class GeoResAttnCapsNetPlus(nn.Module):
    """
    Geo-ResAttnCapsNet+ v3: Depth-aware hierarchical geological classifier.

    Accepts:
      - ``coords``: 4-D normalised coordinates ``(x, y, z, depth_surf)``
      - ``tokens``: k-NN spatial context tokens

    Returns capsule output of shape ``(B, num_classes, caps_dim)``.
    """

    def __init__(
        self,
        coord_dim: int,
        token_dim: int,
        num_classes: int,
        d_model: int = 128,
        n_heads: int = 4,
        rff_dim: int = 64,
        rff_scale: float = 2.0,
        caps_dim: int = 16,
        routing_iters: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.coord_enc = RandomFourierEncoding(coord_dim, num_freqs=rff_dim, scale=rff_scale)

        rff_out = coord_dim + 2 * rff_dim
        self.query_proj = nn.Sequential(
            nn.Linear(rff_out, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Two-layer cross-attention
        self.cross_attn_1 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_1 = nn.LayerNorm(d_model)
        self.ffn_1 = PreNormResMLP(d_model, dropout=dropout)

        self.cross_attn_2 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_2 = nn.LayerNorm(d_model)
        self.ffn_2 = PreNormResMLP(d_model, dropout=dropout)

        # Fusion + Capsule head
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            PreNormResMLP(d_model, dropout=dropout),
        )

        self.n_primary_caps = 16
        self.primary_dim = 8
        self.to_primary = nn.Linear(d_model, self.n_primary_caps * self.primary_dim)
        self.caps_head = DigitCapsLayer(
            self.n_primary_caps,
            self.primary_dim,
            num_classes,
            caps_dim,
            routing_iters,
        )

    def forward(
        self, coords: torch.Tensor, tokens: torch.Tensor
    ) -> torch.Tensor:
        """Return capsule vectors ``(B, num_classes, caps_dim)``."""
        q = self.query_proj(self.coord_enc(coords)).unsqueeze(1)
        kv = self.token_proj(tokens)

        a1, _ = self.cross_attn_1(q, kv, kv, need_weights=False)
        q = self.ffn_1(self.norm_1(q + a1))

        a2, _ = self.cross_attn_2(q, kv, kv, need_weights=False)
        q = self.ffn_2(self.norm_2(q + a2))

        # IDW-weighted pooling (column index 5 in tokens = IDW weight)
        pooled_kv = (kv * tokens[..., 5:6]).sum(dim=1)
        fused = self.fusion(torch.cat([q.squeeze(1), pooled_kv], dim=-1))

        p = squash(
            self.to_primary(fused).view(
                fused.size(0), self.n_primary_caps, self.primary_dim
            ),
            dim=-1,
        )
        return self.caps_head(p)

    def predict_probs(
        self, coords: torch.Tensor, tokens: torch.Tensor
    ) -> torch.Tensor:
        """Return per-class probabilities ``(B, num_classes)``."""
        lengths = torch.sqrt(
            (self.forward(coords, tokens) ** 2).sum(dim=-1) + 1e-8
        )
        return F.softmax(lengths * 6.0, dim=-1)
