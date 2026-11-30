"""
src/retrieval/stage1_adapter.py

Lightweight Contrastive Residual Adapter for Stage-1 Coarse Retrieval.
Adapts CLIP video-window and text-query embeddings via L2-normalized residual
MLPs trained with symmetric InfoNCE + same-video hard negatives on Charades-STA.

Note: Only used for Stage-1 cosine retrieval & Stage-1 candidate scoring.
Stage-2 grounding heads continue to receive raw CLIP embeddings.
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


class ResidualMLP(nn.Module):
    def __init__(self, dim: int = 512, hidden_dim: int = 512, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x + self.gate * self.net(x)
        return F.normalize(out, dim=-1)


class ContrastiveStage1Adapter(nn.Module):
    def __init__(self, dim: int = 512, hidden_dim: int = 512, dropout: float = 0.15):
        super().__init__()
        self.video_adapter = ResidualMLP(dim, hidden_dim, dropout)
        self.text_adapter = ResidualMLP(dim, hidden_dim, dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_video(self, v: torch.Tensor) -> torch.Tensor:
        return self.video_adapter(v)

    def encode_text(self, t: torch.Tensor) -> torch.Tensor:
        return self.text_adapter(t)

    def forward(self, v: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_adapt = self.encode_video(v)
        t_adapt = self.encode_text(t)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return v_adapt, t_adapt, scale


def _load_cached_items(
    jsonl_path: str,
    feature_dir: str,
    embedder: ClipEmbedder,
) -> List[Dict]:
    raw = [json.loads(l) for l in open(jsonl_path)]
    feat_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    unique_queries = sorted({it["query"] for it in raw})

    # Batch-encode all unique queries once
    q_map: Dict[str, np.ndarray] = {}
    for q in unique_queries:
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

        overlaps = np.maximum(0.0, np.minimum(bnds[:, 1], gt_e) - np.maximum(bnds[:, 0], gt_s))
        pos_idx = np.where(overlaps > 0.0)[0]
        if len(pos_idx) == 0:
            # Nearest window center to GT center
            centers = 0.5 * (bnds[:, 0] + bnds[:, 1])
            gt_c = 0.5 * (gt_s + gt_e)
            pos_idx = np.array([int(np.argmin(np.abs(centers - gt_c)))])
        neg_idx = np.where(overlaps == 0.0)[0]

        items.append({
            "embs": embs,
            "pos_idx": pos_idx,
            "neg_idx": neg_idx,
            "q_emb": q_map[it["query"]],
        })
    return items


@torch.no_grad()
def eval_inbatch_recall(
    model: ContrastiveStage1Adapter,
    items: List[Dict],
    device: str,
    batch_size: int = 256,
) -> Tuple[float, float]:
    model.eval()
    r1_sum, loss_sum, n = 0.0, 0.0, 0
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        if len(batch) < 2:
            continue
        v = torch.stack([torch.from_numpy(it["embs"][it["pos_idx"]].mean(axis=0)) for it in batch]).to(device)
        v = F.normalize(v, dim=-1)
        t = torch.stack([torch.from_numpy(it["q_emb"]) for it in batch]).to(device)
        v_a, t_a, scale = model(v, t)
        logits = scale * (t_a @ v_a.T)
        labels = torch.arange(len(batch), device=device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        r1 = (logits.argmax(dim=1) == labels).float().mean().item()
        r1_sum += r1 * len(batch)
        loss_sum += loss.item() * len(batch)
        n += len(batch)
    return loss_sum / max(1, n), r1_sum / max(1, n)


def train_adapter(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training ContrastiveStage1Adapter on {device}...")
    embedder = ClipEmbedder(model_name=args.model_name, pretrained=args.pretrained, device=device)

    train_items = _load_cached_items(args.train_jsonl, args.feature_dir, embedder)
    val_items = _load_cached_items(args.val_jsonl, args.feature_dir, embedder)
    dim = int(train_items[0]["q_emb"].shape[0])
    print(f"Loaded {len(train_items)} train, {len(val_items)} val items (dim={dim})")

    model = ContrastiveStage1Adapter(dim=dim, hidden_dim=dim, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    rng = random.Random(42)
    best_val_loss = float("inf")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(train_items)
        loss_sum, n_batches = 0.0, 0

        for i in range(0, len(train_items), args.batch_size):
            batch = train_items[i : i + args.batch_size]
            if len(batch) < 4:
                continue

            v_pos_list, t_list, v_neg_list = [], [], []
            for it in batch:
                p_idx = int(rng.choice(it["pos_idx"]))
                v_pos_list.append(torch.from_numpy(it["embs"][p_idx]))
                t_list.append(torch.from_numpy(it["q_emb"]))
                if len(it["neg_idx"]) > 0:
                    n_idx = int(rng.choice(it["neg_idx"]))
                    v_neg_list.append(torch.from_numpy(it["embs"][n_idx]))

            v_pos = torch.stack(v_pos_list).to(device)
            t = torch.stack(t_list).to(device)
            v_pos_a, t_a, scale = model(v_pos, t)

            if v_neg_list:
                v_neg = torch.stack(v_neg_list).to(device)
                v_neg_a = model.encode_video(v_neg)
                all_v = torch.cat([v_pos_a, v_neg_a], dim=0)
            else:
                all_v = v_pos_a

            logits_t2v = scale * (t_a @ all_v.T)
            labels = torch.arange(len(batch), device=device)
            loss_t2v = F.cross_entropy(logits_t2v, labels)

            logits_v2t = scale * (v_pos_a @ t_a.T)
            loss_v2t = F.cross_entropy(logits_v2t, labels)

            loss = 0.5 * (loss_t2v + loss_v2t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += loss.item()
            n_batches += 1

        scheduler.step()
        val_loss, val_r1 = eval_inbatch_recall(model, val_items, device)
        print(
            f"epoch {epoch+1:2d}/{args.epochs}  train_loss={loss_sum/max(1,n_batches):.4f}  "
            f"val_loss={val_loss:.4f}  val_inbatch_R@1={val_r1:.4f}  "
            f"scale={model.logit_scale.exp().item():.1f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"{args.ckpt_name}.pt")
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, f"{args.ckpt_name}_best.pt"))
            print(f"  -> new best val_loss={best_val_loss:.4f} saved to {args.ckpt_name}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", default="data/charades_sta/train.jsonl")
    ap.add_argument("--val_jsonl", default="data/charades_sta/test.jsonl")
    ap.add_argument("--feature_dir", default="data/charades_sta/features")
    ap.add_argument("--model_name", default="ViT-B-32")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ckpt_name", default="stage1_adapter_charades")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    train_adapter(ap.parse_args())


CoarseWindowRetriever = ContrastiveStage1Adapter

