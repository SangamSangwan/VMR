"""
src/grounding_anchor/model_v3.py

Temporal Self-Attention Anchor Grounding Head (v3):
Builds on EnhancedAnchorGroundingHead (v2.1) by adding:
1. Sinusoidal temporal positional encoding over candidate crop windows.
2. BiGRU for local sequential onset/offset transitions.
3. Multi-head Temporal Self-Attention (TransformerEncoder, pre-norm, key-padding masked)
   with residual connection so every window attends across the entire crop context
   (e.g., "action A then action B" or distinguishing distractors from true boundaries).
4. Boundary-aware pooling [h_start, h_mean, h_end] + SSD-style center/width regression.
"""
import math
from typing import List, Tuple
import torch
import torch.nn as nn

from src.grounding_anchor.model_v2 import EnhancedAnchorGroundingHead, SCALES


def _sinusoidal_pos_enc(T: int, H: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, H, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / H))
    pe = torch.zeros(T, H, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # (1, T, H)


class TemporalAttnAnchorGroundingHead(EnhancedAnchorGroundingHead):
    def __init__(
        self,
        clip_dim: int = 512,
        hidden_dim: int = 256,
        scales: List[int] = None,
        nhead: int = 4,
        num_attn_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__(clip_dim=clip_dim, hidden_dim=hidden_dim, scales=scales or SCALES)
        self.pos_scale = nn.Parameter(torch.tensor(0.1))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_attn = nn.TransformerEncoder(encoder_layer, num_layers=num_attn_layers)

    def forward(self, clip_feats: torch.Tensor, query_feat: torch.Tensor,
                feat_mask: torch.Tensor = None):
        B, T, D = clip_feats.shape
        device = clip_feats.device
        if feat_mask is None:
            feat_mask = torch.ones(B, T, dtype=torch.bool, device=device)
        T_real = feat_mask.long().sum(dim=1)

        feat_h = self.feat_proj(clip_feats)
        query_h = self.query_proj(query_feat).unsqueeze(1).expand(-1, T, -1)
        fused = self.fuse(torch.cat([feat_h, query_h], dim=-1))  # (B, T, H)

        pe = _sinusoidal_pos_enc(T, self.hidden_dim, device)
        fused = fused + self.pos_scale * pe

        gru_out, _ = self.temporal_context(fused)  # (B, T, H)
        pad_mask = ~feat_mask  # True where padded
        attn_out = self.temporal_attn(gru_out, src_key_padding_mask=pad_mask)
        window_repr = gru_out + attn_out

        anchor_t, anchor_scale = self.build_anchors(T, device)
        A = anchor_t.shape[0]
        anchor_t_b = anchor_t.unsqueeze(0).expand(B, A)
        raw_end = anchor_t_b + anchor_scale.unsqueeze(0)
        T_real_b = T_real.unsqueeze(1).expand(B, A)

        anchor_end = torch.minimum(raw_end, T_real_b).clamp(min=1)
        anchor_start = torch.minimum(anchor_t_b, (T_real_b - 1).clamp(min=0))

        anchor_repr = self._pool_anchors(window_repr, anchor_start, anchor_end)

        scores = self.score_head(anchor_repr).squeeze(-1)
        deltas = self.reg_head(anchor_repr)

        a_center = (anchor_start.float() + anchor_end.float()) / 2.0 / T
        a_width = (anchor_end.float() - anchor_start.float()) / float(T)

        delta_center = deltas[..., 0]
        delta_log_width = deltas[..., 1].clamp(-4.0, 4.0)
        centers = a_center + delta_center * a_width
        widths = a_width * torch.exp(delta_log_width)

        return centers, widths, scores


TemporalSpanLocalizer = TemporalAttnAnchorGroundingHead

