"""
src/grounding_anchor/reranker.py

Lightweight Cross-Attention + Listwise Inter-Candidate Span Re-Ranker.
Given a query and K candidate moment spans (each represented by the sequence of
CLIP window embeddings inside [start_sec, end_sec]), scores all K candidates
jointly so the true moment outranks visually similar distractors in long videos.
"""
import argparse
import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.clip_extractor import ClipEmbedder


class SpanCrossReranker(nn.Module):
    def __init__(self, clip_dim: int = 512, hidden_dim: int = 256, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feat_proj = nn.Linear(clip_dim, hidden_dim)
        self.query_proj = nn.Linear(clip_dim, hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)

        # Fuse [q_h, attn_out, span_mean, q_h * attn_out, q_h * span_mean] -> H
        self.pair_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Inter-candidate self-attention (pairwise/listwise comparison across K candidates)
        cand_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cand_attn = nn.TransformerEncoder(cand_layer, num_layers=1)

        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        span_feats: torch.Tensor,   # (B, K, L, D)
        span_mask: torch.Tensor,    # (B, K, L) True = valid window
        query_feat: torch.Tensor,   # (B, D)
        cand_mask: Optional[torch.Tensor] = None,  # (B, K) True = valid candidate
    ) -> torch.Tensor:
        B, K, L, D = span_feats.shape
        H = self.hidden_dim

        # Flatten (B*K, L, H)
        sf = self.feat_proj(span_feats.view(B * K, L, D))
        sm = span_mask.view(B * K, L)
        q_h = self.query_proj(query_feat).unsqueeze(1).expand(B, K, H).reshape(B * K, 1, H)

        # Ensure at least 1 valid token per row to avoid NaN in MultiheadAttention
        empty_rows = ~sm.any(dim=1)
        if empty_rows.any():
            sm = sm.clone()
            sm[empty_rows, 0] = True

        attn_out, _ = self.cross_attn(q_h, sf, sf, key_padding_mask=~sm)
        attn_out = self.norm1(q_h + attn_out).squeeze(1)  # (B*K, H)

        sm_f = sm.unsqueeze(-1).float()
        span_mean = (sf * sm_f).sum(dim=1) / sm_f.sum(dim=1).clamp(min=1.0)  # (B*K, H)
        q_flat = q_h.squeeze(1)  # (B*K, H)

        pair_repr = torch.cat(
            [q_flat, attn_out, span_mean, q_flat * attn_out, q_flat * span_mean],
            dim=-1,
        )
        cand_repr = self.pair_mlp(pair_repr).view(B, K, H)  # (B, K, H)

        if cand_mask is None:
            cand_mask = torch.ones(B, K, dtype=torch.bool, device=span_feats.device)

        cand_ctx = self.cand_attn(cand_repr, src_key_padding_mask=~cand_mask)
        cand_repr = cand_repr + cand_ctx

        logits = self.score_head(cand_repr).squeeze(-1)  # (B, K)
        logits = logits.masked_fill(~cand_mask, -1e9)
        return logits


def slice_span_embeddings(
    window_embs: np.ndarray,
    bounds: np.ndarray,
    start_sec: float,
    end_sec: float,
    pad_sec: float = 1.5,
) -> np.ndarray:
    """Extract window embeddings overlapping [start_sec - pad_sec, end_sec + pad_sec]."""
    s = start_sec - pad_sec
    e = end_sec + pad_sec
    mask = (bounds[:, 1] >= s) & (bounds[:, 0] <= e)
    if not mask.any():
        centers = 0.5 * (bounds[:, 0] + bounds[:, 1])
        mid = 0.5 * (start_sec + end_sec)
        idx = int(np.argmin(np.abs(centers - mid)))
        return window_embs[idx : idx + 1]
    return window_embs[mask]


def _load_dataset(jsonl_path: str, feature_dir: str, embedder: ClipEmbedder):
    raw = [json.loads(l) for l in open(jsonl_path)]
    feat_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    q_map: Dict[str, np.ndarray] = {}
    for q in sorted({it["query"] for it in raw}):
        q_map[q] = embedder.embed_text(q).astype(np.float32)

    items = []
    for it in raw:
        vid = it["vid"]
        if vid not in feat_cache:
            fp = os.path.join(feature_dir, f"{vid}.npz")
            if not os.path.exists(fp):
                continue
            d = np.load(fp)
            embs = d["embeddings"].astype(np.float32)
            bnds = d["window_bounds"].astype(np.float32)
            if len(embs) == 0:
                continue
            feat_cache[vid] = (embs, bnds)
        embs, bnds = feat_cache[vid]
        gt_s, gt_e = float(it["relevant_windows"][0][0]), float(it["relevant_windows"][0][1])
        items.append({
            "vid": vid,
            "embs": embs,
            "bnds": bnds,
            "gt_s": gt_s,
            "gt_e": gt_e,
            "q_emb": q_map[it["query"]],
            "mean_emb": embs.mean(axis=0) / (np.linalg.norm(embs.mean(axis=0)) + 1e-8),
        })
    return items, feat_cache


def _build_batch(
    batch_items: List[Dict],
    all_items: List[Dict],
    num_cands: int,
    max_len: int,
    rng: random.Random,
    train: bool = True,
):
    B = len(batch_items)
    D = int(batch_items[0]["q_emb"].shape[0])
    span_feats = np.zeros((B, num_cands, max_len, D), dtype=np.float32)
    span_mask = np.zeros((B, num_cands, max_len), dtype=bool)
    q_feats = np.zeros((B, D), dtype=np.float32)

    # Precompute similarity matrix to sample hard cross-video distractors
    n_pool = len(all_items)

    for b, it in enumerate(batch_items):
        q_feats[b] = it["q_emb"]
        embs, bnds = it["embs"], it["bnds"]
        dur = float(bnds[-1, 1])

        # Candidate 0: positive GT span (with slight jitter during training)
        gs, ge = it["gt_s"], it["gt_e"]
        if train:
            gs = max(0.0, gs + rng.uniform(-2.0, 2.0))
            ge = min(dur, max(gs + 2.0, ge + rng.uniform(-2.0, 2.0)))
        pos_seq = slice_span_embeddings(embs, bnds, gs, ge)[:max_len]
        span_feats[b, 0, : len(pos_seq)] = pos_seq
        span_mask[b, 0, : len(pos_seq)] = True

        # Remaining K-1 negative candidates: mix of same-video non-GT spans and cross-video spans
        span_w = max(4.0, it["gt_e"] - it["gt_s"])
        for k in range(1, num_cands):
            if k <= 3 and dur > span_w + 3.0:
                # Same-video hard negative
                neg_seq = None
                for _ in range(5):
                    ns = rng.uniform(0.0, max(0.0, dur - span_w))
                    ne = min(dur, ns + span_w)
                    inter = max(0.0, min(ne, it["gt_e"]) - max(ns, it["gt_s"]))
                    if inter < 0.2 * span_w:
                        neg_seq = slice_span_embeddings(embs, bnds, ns, ne)[:max_len]
                        break
                if neg_seq is not None:
                    span_feats[b, k, : len(neg_seq)] = neg_seq
                    span_mask[b, k, : len(neg_seq)] = True
                    continue

            # Cross-video distractor (pick best of 8 random videos by cosine sim to query for hardness)
            best_sim = -1e9
            best_seq = None
            for _ in range(8 if train else 4):
                other = all_items[rng.randrange(n_pool)]
                if other["vid"] == it["vid"]:
                    continue
                o_embs, o_bnds = other["embs"], other["bnds"]
                o_sims = o_embs @ it["q_emb"]
                top_w = int(np.argmax(o_sims))
                sim_val = float(o_sims[top_w])
                if sim_val > best_sim:
                    best_sim = sim_val
                    ws, we = float(o_bnds[top_w, 0]), float(o_bnds[top_w, 1])
                    best_seq = slice_span_embeddings(o_embs, o_bnds, ws, we)[:max_len]
            if best_seq is None:
                best_seq = embs[:1]
            span_feats[b, k, : len(best_seq)] = best_seq
            span_mask[b, k, : len(best_seq)] = True

    return (
        torch.from_numpy(span_feats),
        torch.from_numpy(span_mask),
        torch.from_numpy(q_feats),
    )


def train_reranker(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training SpanCrossReranker on {device}...")
    embedder = ClipEmbedder(model_name=args.model_name, pretrained=args.pretrained, device=device)

    train_items, _ = _load_dataset(args.train_jsonl, args.feature_dir, embedder)
    val_items, _ = _load_dataset(args.val_jsonl, args.feature_dir, embedder)
    dim = int(train_items[0]["q_emb"].shape[0])
    print(f"Loaded {len(train_items)} train, {len(val_items)} val items (dim={dim})")

    model = SpanCrossReranker(clip_dim=dim, hidden_dim=256, nhead=4, dropout=0.1).to(device)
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

            logits = model(sf, sm, qf)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += loss.item()
            acc_sum += (logits.argmax(dim=1) == labels).float().mean().item()
            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        val_rng = random.Random(123)
        v_loss, v_acc, v_n = 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, min(len(val_items), 1000), args.batch_size):
                batch = val_items[i : i + args.batch_size]
                sf, sm, qf = _build_batch(batch, val_items, args.num_cands, args.max_len, val_rng, train=False)
                sf, sm, qf = sf.to(device), sm.to(device), qf.to(device)
                labels = torch.zeros(len(batch), dtype=torch.long, device=device)
                logits = model(sf, sm, qf)
                loss = F.cross_entropy(logits, labels)
                v_loss += loss.item()
                v_acc += (logits.argmax(dim=1) == labels).float().mean().item()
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
    ap.add_argument("--num_cands", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ckpt_name", default="span_reranker_charades")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    train_reranker(ap.parse_args())


CandidateSpanReranker = SpanCrossReranker

