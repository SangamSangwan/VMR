"""
src/grounding_anchor/pairwise_reranker.py

True Pairwise Span Re-Ranker:
Encodes each candidate span with query-to-span cross-attention, then explicitly
compares every ordered pair (i, j) via an antisymmetric pairwise comparator
    P_{i,j} = g(h_i, h_j) - g(h_j, h_i)
so P_{i,j} = -P_{j,i}. Candidate i's score is its mean pairwise logit over j != i.
Trained with combined pairwise binary cross-entropy + listwise cross-entropy.
"""
import argparse
import os
import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.clip_extractor import ClipEmbedder
from src.grounding_anchor.reranker import _load_dataset, _build_batch


class PairwiseSpanReranker(nn.Module):
    def __init__(self, clip_dim: int = 512, hidden_dim: int = 256, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feat_proj = nn.Linear(clip_dim, hidden_dim)
        self.query_proj = nn.Linear(clip_dim, hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)

        # Candidate encoder: [q_h, attn_out, span_mean, q_h * attn_out, q_h * span_mean] -> H
        self.cand_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Pairwise comparator: [h_i, h_j, h_i - h_j, h_i * h_j] -> scalar logit
        self.pair_cmp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode_candidates(
        self,
        span_feats: torch.Tensor,  # (B, K, L, D)
        span_mask: torch.Tensor,   # (B, K, L)
        query_feat: torch.Tensor,  # (B, D)
    ) -> torch.Tensor:
        B, K, L, D = span_feats.shape
        H = self.hidden_dim

        sf = self.feat_proj(span_feats.view(B * K, L, D))
        sm = span_mask.view(B * K, L)
        q_h = self.query_proj(query_feat).unsqueeze(1).expand(B, K, H).reshape(B * K, 1, H)

        empty_rows = ~sm.any(dim=1)
        if empty_rows.any():
            sm = sm.clone()
            sm[empty_rows, 0] = True

        attn_out, _ = self.cross_attn(q_h, sf, sf, key_padding_mask=~sm)
        attn_out = self.norm1(q_h + attn_out).squeeze(1)

        sm_f = sm.unsqueeze(-1).float()
        span_mean = (sf * sm_f).sum(dim=1) / sm_f.sum(dim=1).clamp(min=1.0)
        q_flat = q_h.squeeze(1)

        cand_in = torch.cat(
            [q_flat, attn_out, span_mean, q_flat * attn_out, q_flat * span_mean],
            dim=-1,
        )
        return self.cand_mlp(cand_in).view(B, K, H)

    def pairwise_matrix(self, cand_repr: torch.Tensor) -> torch.Tensor:
        """Return antisymmetric pairwise preference logits P of shape (B, K, K)."""
        B, K, H = cand_repr.shape
        hi = cand_repr.unsqueeze(2).expand(B, K, K, H)
        hj = cand_repr.unsqueeze(1).expand(B, K, K, H)
        pair_feat = torch.cat([hi, hj, hi - hj, hi * hj], dim=-1)  # (B, K, K, 4H)
        raw = self.pair_cmp(pair_feat).squeeze(-1)  # (B, K, K)
        # Antisymmetric: P_{ij} = raw_{ij} - raw_{ji}, guaranteed 0 on diagonal
        return raw - raw.transpose(1, 2)

    def forward(
        self,
        span_feats: torch.Tensor,   # (B, K, L, D)
        span_mask: torch.Tensor,    # (B, K, L)
        query_feat: torch.Tensor,   # (B, D)
        cand_mask: Optional[torch.Tensor] = None,  # (B, K)
        return_matrix: bool = False,
    ):
        B, K, _, _ = span_feats.shape
        cand_repr = self.encode_candidates(span_feats, span_mask, query_feat)
        P = self.pairwise_matrix(cand_repr)  # (B, K, K)

        if cand_mask is None:
            cand_mask = torch.ones(B, K, dtype=torch.bool, device=span_feats.device)

        # Zero out comparisons against invalid candidates and self-comparisons
        eye = torch.eye(K, dtype=torch.bool, device=span_feats.device).unsqueeze(0)
        valid_j = cand_mask.unsqueeze(1) & (~eye)  # (B, 1, K) & (1, K, K)
        P_masked = P.masked_fill(~valid_j, 0.0)
        denom = valid_j.float().sum(dim=-1).clamp(min=1.0)
        scores = P_masked.sum(dim=-1) / denom  # (B, K)
        scores = scores.masked_fill(~cand_mask, -1e9)

        if return_matrix:
            return scores, P
        return scores


def train_pairwise(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training PairwiseSpanReranker on {device}...")
    embedder = ClipEmbedder(model_name=args.model_name, pretrained=args.pretrained, device=device)

    train_items, _ = _load_dataset(args.train_jsonl, args.feature_dir, embedder)
    val_items, _ = _load_dataset(args.val_jsonl, args.feature_dir, embedder)
    dim = int(train_items[0]["q_emb"].shape[0])
    print(f"Loaded {len(train_items)} train, {len(val_items)} val items (dim={dim}, K={args.num_cands})")

    model = PairwiseSpanReranker(clip_dim=dim, hidden_dim=256, nhead=4, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    rng = random.Random(42)
    best_val_acc = -1.0
    os.makedirs(args.ckpt_dir, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(train_items)
        loss_sum, acc_sum, n_batches = 0.0, 0.0, 0

        for i in range(0, len(train_items), args.batch_size):
            batch = train_items[i : i + args.batch_size]
            if len(batch) < 4:
                continue
            sf, sm, qf = _build_batch(batch, train_items, args.num_cands, args.max_len, rng, train=True)
            sf, sm, qf = sf.to(device), sm.to(device), qf.to(device)
            labels = torch.zeros(len(batch), dtype=torch.long, device=device)

            scores, P = model(sf, sm, qf, return_matrix=True)
            # Pairwise loss: candidate 0 must beat all negatives 1..K-1
            pair_logits = P[:, 0, 1:]  # (B, K-1)
            pair_loss = F.binary_cross_entropy_with_logits(pair_logits, torch.ones_like(pair_logits))
            list_loss = F.cross_entropy(scores, labels)
            loss = 0.5 * pair_loss + 0.5 * list_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += loss.item()
            acc_sum += (scores.argmax(dim=1) == labels).float().mean().item()
            n_batches += 1

        scheduler.step()

        model.eval()
        val_rng = random.Random(123)
        v_loss, v_acc, v_n = 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, min(len(val_items), 1000), args.batch_size):
                batch = val_items[i : i + args.batch_size]
                sf, sm, qf = _build_batch(batch, val_items, args.num_cands, args.max_len, val_rng, train=False)
                sf, sm, qf = sf.to(device), sm.to(device), qf.to(device)
                labels = torch.zeros(len(batch), dtype=torch.long, device=device)
                scores, P = model(sf, sm, qf, return_matrix=True)
                pair_logits = P[:, 0, 1:]
                pair_loss = F.binary_cross_entropy_with_logits(pair_logits, torch.ones_like(pair_logits))
                list_loss = F.cross_entropy(scores, labels)
                loss = 0.5 * pair_loss + 0.5 * list_loss
                v_loss += loss.item()
                v_acc += (scores.argmax(dim=1) == labels).float().mean().item()
                v_n += 1

        val_acc = v_acc / max(1, v_n)
        print(
            f"epoch {epoch+1:2d}/{args.epochs}  train_loss={loss_sum/max(1,n_batches):.4f} "
            f"train_R@1={acc_sum/max(1,n_batches):.4f}  val_loss={v_loss/max(1,v_n):.4f} "
            f"val_R@1={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{args.ckpt_name}.pt")
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, f"{args.ckpt_name}_best.pt"))
            print(f"  -> new best val_R@1={best_val_acc:.4f} saved to {args.ckpt_name}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", default="data/charades_sta/train.jsonl")
    ap.add_argument("--val_jsonl", default="data/charades_sta/test.jsonl")
    ap.add_argument("--feature_dir", default="data/charades_sta/features")
    ap.add_argument("--model_name", default="ViT-B-32")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_cands", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ckpt_name", default="pairwise_reranker_charades")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    train_pairwise(ap.parse_args())
