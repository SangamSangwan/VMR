"""
src/grounding_anchor/train_v2.py

Training script for the Enhanced Anchor Grounding Head (v2.1).
Key improvements over v1:
1. Trains EnhancedAnchorGroundingHead with temporal BiGRU context layer and boundary-aware pooling.
2. Supports training directly on Charades-STA (12,408 examples) or QVHighlights.
3. Enhanced loss: Focal-weighted BCE on anchor quality scores + Smooth L1 regression.
"""
import argparse
import os
import torch
from torch.utils.data import DataLoader

from src.grounding_anchor.dataset import AnchorGroundingDataset, collate_fn
from src.grounding_anchor.model_v2 import EnhancedAnchorGroundingHead
from src.grounding_anchor.model_v3 import TemporalAttnAnchorGroundingHead


def giou_loss_1d(pred_c: torch.Tensor, pred_w: torch.Tensor,
                 gt_c: torch.Tensor, gt_w: torch.Tensor) -> torch.Tensor:
    """Generalised IoU loss for 1-D spans (all inputs in the same normalised coords)."""
    pred_s = pred_c - pred_w.clamp(min=1e-4) / 2
    pred_e = pred_c + pred_w.clamp(min=1e-4) / 2
    gt_s   = gt_c   - gt_w   / 2
    gt_e   = gt_c   + gt_w   / 2

    inter = (torch.min(pred_e, gt_e) - torch.max(pred_s, gt_s)).clamp(min=0)
    pred_len = (pred_e - pred_s).clamp(min=1e-6)
    gt_len   = (gt_e   - gt_s ).clamp(min=1e-6)
    union = pred_len + gt_len - inter
    iou   = inter / union.clamp(min=1e-6)

    enclosing = (torch.max(pred_e, gt_e) - torch.min(pred_s, gt_s)).clamp(min=1e-6)
    giou = iou - (enclosing - union).clamp(min=0) / enclosing
    return (1.0 - giou).mean()


def compute_loss(centers, widths, scores, anchor_valid, anchor_label, gt_center, gt_width,
                 pos_weight=2.0, gamma=1.5, giou_weight=0.5):
    pos = anchor_valid & (anchor_label == 1.0)

    if anchor_valid.any():
        valid_scores = scores[anchor_valid]
        valid_labels = anchor_label[anchor_valid]
        p = torch.sigmoid(valid_scores)
        # Focal weight to handle anchor class imbalance
        focal_weight = torch.where(
            valid_labels == 1.0,
            pos_weight * (1.0 - p) ** gamma,
            p ** gamma,
        )
        bce = (torch.nn.functional.binary_cross_entropy_with_logits(
            valid_scores, valid_labels, reduction="none"
        ) * focal_weight).mean()
    else:
        bce = scores.sum() * 0.0

    if pos.any():
        B, A = centers.shape
        gt_c = gt_center.unsqueeze(1).expand(B, A)[pos]
        gt_w = gt_width.unsqueeze(1).expand(B, A)[pos]
        smooth_l1 = (torch.nn.functional.smooth_l1_loss(centers[pos], gt_c)
                     + torch.nn.functional.smooth_l1_loss(widths[pos], gt_w))
        giou = giou_loss_1d(centers[pos], widths[pos], gt_c, gt_w)
        reg = smooth_l1 + giou_weight * giou
    else:
        reg = scores.sum() * 0.0

    total = bce + reg
    return total, bce.detach(), reg.detach()


def mine_hard_negative_queries(clip_feats: torch.Tensor, feat_mask: torch.Tensor,
                               query_feat: torch.Tensor) -> torch.Tensor:
    """Pick the most CLIP-similar mismatched query in the batch for each crop."""
    mask_f = feat_mask.unsqueeze(-1).float()
    crop_mean = (clip_feats * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
    crop_mean = torch.nn.functional.normalize(crop_mean, dim=-1)
    q_norm = torch.nn.functional.normalize(query_feat, dim=-1)
    sim = crop_mean @ q_norm.T
    sim.fill_diagonal_(-1e9)
    hard_idx = sim.argmax(dim=1)
    return query_feat[hard_idx]


def compute_neg_bce(scores: torch.Tensor, anchor_valid: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
    """Focal BCE against all-zero targets for mismatched (crop, query) pairs."""
    if not anchor_valid.any():
        return scores.sum() * 0.0
    valid_scores = scores[anchor_valid]
    p = torch.sigmoid(valid_scores)
    focal_weight = p ** gamma
    zeros = torch.zeros_like(valid_scores)
    return (torch.nn.functional.binary_cross_entropy_with_logits(
        valid_scores, zeros, reduction="none"
    ) * focal_weight).mean()


def save_ckpt(model, ckpt_dir, base_name, tag):
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, f"{base_name}_{tag}.pt"))


def run_epoch(model, loader, device, opt=None, neg_weight=0.5, giou_weight=0.5):
    train_mode = opt is not None
    model.train() if train_mode else model.eval()
    loss_sum, bce_sum, reg_sum, neg_sum, n = 0.0, 0.0, 0.0, 0.0, 0

    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        for batch in loader:
            clip_feats = batch["clip_feats"].to(device)
            feat_mask = batch["feat_mask"].to(device)
            query_feat = batch["query_feat"].to(device)
            anchor_valid = batch["anchor_valid"].to(device)
            anchor_label = batch["anchor_label"].to(device)
            gt_center = batch["gt_center"].to(device)
            gt_width = batch["gt_width"].to(device)

            centers, widths, scores = model(clip_feats, query_feat, feat_mask)
            loss, bce, reg = compute_loss(centers, widths, scores, anchor_valid,
                                           anchor_label, gt_center, gt_width,
                                           giou_weight=giou_weight)

            neg_bce = scores.sum().detach() * 0.0
            if neg_weight > 0.0 and clip_feats.shape[0] > 1:
                neg_q = mine_hard_negative_queries(clip_feats, feat_mask, query_feat)
                _, _, neg_scores = model(clip_feats, neg_q, feat_mask)
                neg_loss = compute_neg_bce(neg_scores, anchor_valid)
                loss = loss + neg_weight * neg_loss
                neg_bce = neg_loss.detach()

            if train_mode:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                opt.step()

            loss_sum += loss.item()
            bce_sum += bce.item()
            reg_sum += reg.item()
            neg_sum += neg_bce.item()
            n += 1

    n = max(1, n)
    return loss_sum / n, bce_sum / n, reg_sum / n, neg_sum / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_jsonl", default="data/charades_sta/train_subset.jsonl")
    p.add_argument("--val_jsonl", default="data/charades_sta/test_subset.jsonl")
    p.add_argument("--feature_dir", default="data/charades_sta/features")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--neg_weight", type=float, default=0.5)
    p.add_argument("--giou_weight", type=float, default=0.5,
                   help="Weight for GIoU regression loss (0 = Smooth L1 only)")
    p.add_argument("--long_mix_prob", type=float, default=0.0,
                   help="Probability of mixing distractor clips around training videos")
    p.add_argument("--max_long_pad", type=float, default=45.0,
                   help="Max context pad (sec) when long_mix_prob triggers")
    p.add_argument("--init_ckpt", default=None)
    p.add_argument("--model_name", default="ViT-B-32")
    p.add_argument("--pretrained", default="openai")
    p.add_argument("--ckpt_name", default="grounding_anchor_v2_charades")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--arch", choices=["v2", "v3"], default="v2")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    head_cls = TemporalAttnAnchorGroundingHead if args.arch == "v3" else EnhancedAnchorGroundingHead
    print(f"Training {head_cls.__name__} on device: {device}")
    print(f"Train: {args.train_jsonl} | Val: {args.val_jsonl} | neg_weight={args.neg_weight} | "
          f"giou_weight={args.giou_weight} | long_mix_prob={args.long_mix_prob} | backbone={args.model_name}")

    train_ds = AnchorGroundingDataset(
        args.train_jsonl, args.feature_dir,
        model_name=args.model_name, pretrained=args.pretrained,
        long_mix_prob=args.long_mix_prob, max_long_pad_sec=args.max_long_pad,
    )
    val_ds = AnchorGroundingDataset(args.val_jsonl, args.feature_dir, embedder=train_ds.embedder)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)

    clip_dim = int(train_ds[0]["clip_feats"].shape[-1])
    model = head_cls(clip_dim=clip_dim).to(device)
    if args.init_ckpt:
        model.load_state_dict(torch.load(args.init_ckpt, map_location=device))
        print(f"Initialized weights from {args.init_ckpt}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    best_val = float("inf")
    for epoch in range(args.epochs):
        train_loss, train_bce, train_reg, train_neg = run_epoch(
            model, train_loader, device, opt,
            neg_weight=args.neg_weight, giou_weight=args.giou_weight,
        )
        val_loss, val_bce, val_reg, val_neg = run_epoch(
            model, val_loader, device, opt=None,
            neg_weight=args.neg_weight, giou_weight=args.giou_weight,
        )
        scheduler.step()

        print(f"epoch {epoch+1}/{args.epochs}  "
              f"train_loss={train_loss:.4f} (bce={train_bce:.4f} reg={train_reg:.4f} neg={train_neg:.4f})  "
              f"val_loss={val_loss:.4f} (bce={val_bce:.4f} reg={val_reg:.4f} neg={val_neg:.4f})  "
              f"lr={scheduler.get_last_lr()[0]:.6f}")

        save_ckpt(model, args.ckpt_dir, args.ckpt_name, "latest")
        if (epoch + 1) % 5 == 0:
            save_ckpt(model, args.ckpt_dir, args.ckpt_name, f"epoch{epoch+1}")
        if val_loss < best_val:
            best_val = val_loss
            save_ckpt(model, args.ckpt_dir, args.ckpt_name, "best")
            torch.save(model.state_dict(), f"{args.ckpt_name}.pt")
            print(f"  -> new best val_loss={best_val:.4f} saved to {args.ckpt_name}.pt")

    print(f"done. best val_loss={best_val:.4f}")


if __name__ == "__main__":
    main()
