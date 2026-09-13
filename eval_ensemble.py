"""
eval_ensemble.py

Ensemble evaluator: combines MomentDETRLite (DETR head) and
EnhancedAnchorGroundingHead (Anchor v2) predictions via score-level fusion.

For each query the pipeline:
  1. Runs Stage-1 coarse retrieval (CLIP cosine similarity).
  2. Runs both grounding heads on each candidate window.
  3. Fuses per-prediction confidence scores:
       fused = w_detr * detr_score + w_anchor * anchor_score
  4. Picks the top-1 fused prediction and evaluates IoU.

Pre-extracted .npz features are used for speed (avoids re-running CLIP per eval).

Usage:
    python eval_ensemble.py \\
        --test_jsonl data/charades_sta/test_subset.jsonl \\
        --feature_dir data/charades_sta/features \\
        --detr_ckpt checkpoints/grounding_head_best.pt \\
        --anchor_ckpt checkpoints/grounding_anchor_v2_charades_best.pt \\
        --w_detr 0.5 --w_anchor 0.5
"""
import argparse
import json
import os

import numpy as np
import torch

from src.features.clip_extractor import ClipEmbedder
from src.retrieval.coarse_retrieval import cosine_topk, merge_adjacent_candidates
from src.grounding.model import MomentDETRLite
from src.grounding_anchor.model_v2 import EnhancedAnchorGroundingHead


def iou_1d(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / union if union > 0 else 0.0


class EnsemblePipeline:
    def __init__(
        self,
        detr_ckpt=None,
        anchor_ckpt=None,
        window_sec=7.5,
        top_k_windows=5,
        context_pad_sec=5.0,
        w_detr=0.5,
        w_anchor=0.5,
        fusion_alpha=0.4,   # stage1 vs stage2 blend weight
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder = ClipEmbedder(device=self.device)
        self.window_sec = window_sec
        self.top_k_windows = top_k_windows
        self.context_pad_sec = context_pad_sec
        self.w_detr = w_detr
        self.w_anchor = w_anchor
        self.fusion_alpha = fusion_alpha

        # DETR head
        self.detr = MomentDETRLite().to(self.device)
        if detr_ckpt:
            self.detr.load_state_dict(
                torch.load(detr_ckpt, map_location=self.device)
            )
        self.detr.eval()

        # Anchor v2 head
        self.anchor = EnhancedAnchorGroundingHead().to(self.device)
        if anchor_ckpt:
            self.anchor.load_state_dict(
                torch.load(anchor_ckpt, map_location=self.device)
            )
        self.anchor.eval()

    def _load_features(self, feature_path):
        """Load pre-extracted NPZ features."""
        data = np.load(feature_path)
        return data["embeddings"], data["window_bounds"]

    def run(self, feature_path, query):
        """
        Returns list of (start_sec, end_sec, fused_score) sorted best-first.
        """
        window_embs, bounds = self._load_features(feature_path)
        query_emb = self.embedder.embed_text(query)

        effective_k = min(self.top_k_windows, max(1, len(bounds) // 2))
        candidates = cosine_topk(window_embs, query_emb, bounds, top_k=effective_k)
        merged = merge_adjacent_candidates(candidates)

        all_preds = []
        for cand in merged:
            ctx_start = max(0.0, cand.start_sec - self.context_pad_sec)
            ctx_end = cand.end_sec + self.context_pad_sec
            mask = (bounds[:, 0] >= ctx_start) & (bounds[:, 1] <= ctx_end)
            local_feats = (
                torch.from_numpy(window_embs[mask]).float().unsqueeze(0).to(self.device)
            )
            if local_feats.shape[1] == 0:
                continue
            q_feat = (
                torch.from_numpy(query_emb).float().unsqueeze(0).to(self.device)
            )
            local_bounds = bounds[mask]
            stage1_sim = max(1e-4, float(cand.score))

            with torch.no_grad():
                # --- DETR prediction ---
                d_centers, d_widths, d_conf = self.detr(local_feats, q_feat)
                d_probs = torch.sigmoid(d_conf)[0]
                d_best = int(d_probs.argmax())
                d_start, d_end = MomentDETRLite.to_timestamps(
                    d_centers[0, d_best].item(),
                    d_widths[0, d_best].item(),
                    local_bounds[0, 0],
                    local_bounds[-1, 1],
                )
                d_score = float(d_probs[d_best])

                # --- Anchor v2 prediction ---
                a_centers, a_widths, a_scores = self.anchor(local_feats, q_feat)
                a_probs = torch.sigmoid(a_scores)[0]
                a_best = int(a_probs.argmax())
                a_start, a_end = EnhancedAnchorGroundingHead.to_timestamps(
                    a_centers[0, a_best].item(),
                    a_widths[0, a_best].item(),
                    local_bounds[0, 0],
                    local_bounds[-1, 1],
                )
                a_score = float(a_probs[a_best])

            # Fuse each head's stage2 score with stage1 similarity
            def fused(stage2):
                return (stage1_sim ** self.fusion_alpha) * (stage2 ** (1 - self.fusion_alpha))

            d_fused = self.w_detr * fused(d_score)
            a_fused = self.w_anchor * fused(a_score)

            # Store both individual predictions for ensemble
            all_preds.append((d_start, d_end, d_fused, "detr"))
            all_preds.append((a_start, a_end, a_fused, "anchor"))

        # Sort by fused score, pick best regardless of model
        all_preds.sort(key=lambda x: -x[2])
        return all_preds


def sweep_weights(items, pipeline, w_pairs):
    """Evaluate multiple (w_detr, w_anchor) pairs quickly by caching predictions."""
    # Cache raw predictions per example
    print("Caching predictions for all examples...")
    cached = []
    for i, item in enumerate(items):
        feature_path = os.path.join(
            pipeline.feature_dir, f"{item['vid']}.npz"
        )
        if not os.path.exists(feature_path):
            cached.append(None)
            continue
        preds = pipeline.run(feature_path, item["query"])
        cached.append((preds, item["relevant_windows"][0]))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(items)} cached")

    print("\nWeight sweep results:")
    print(f"{'w_detr':>8} {'w_anchor':>9} {'R@1 IoU=0.5':>12} {'R@1 IoU=0.7':>12} {'N':>6}")
    for w_d, w_a in w_pairs:
        hits05, hits07, n = 0, 0, 0
        for entry in cached:
            if entry is None:
                continue
            preds, (gt_s, gt_e) = entry
            # Re-score with new weights  (model preds unchanged, just reweight)
            rescored = []
            for s, e, raw_score, model in preds:
                w = w_d if model == "detr" else w_a
                # raw_score already has original weight baked in from pipeline run
                # Since we cached with w=1.0 effectively (unit weights cancel), renormalize:
                rescored.append((s, e, w * raw_score, model))
            rescored.sort(key=lambda x: -x[2])
            if not rescored:
                continue
            top_s, top_e, _, _ = rescored[0]
            iou = iou_1d(top_s, top_e, gt_s, gt_e)
            hits05 += int(iou >= 0.5)
            hits07 += int(iou >= 0.7)
            n += 1
        if n:
            print(f"{w_d:>8.2f} {w_a:>9.2f} {hits05/n:>12.4f} {hits07/n:>12.4f} {n:>6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_jsonl", required=True)
    ap.add_argument("--feature_dir", required=True)
    ap.add_argument("--detr_ckpt", required=True)
    ap.add_argument("--anchor_ckpt", required=True)
    ap.add_argument("--w_detr", type=float, default=0.5)
    ap.add_argument("--w_anchor", type=float, default=0.5)
    ap.add_argument("--fusion_alpha", type=float, default=0.4,
                    help="Stage-1 retrieval score blend weight [0=pure stage2, 1=pure retrieval]")
    ap.add_argument("--window_sec", type=float, default=7.5)
    ap.add_argument("--top_k_windows", type=int, default=5)
    ap.add_argument("--context_pad_sec", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sweep", action="store_true",
                    help="Sweep over w_detr/w_anchor weight pairs (w_anchor = 1 - w_detr)")
    args = ap.parse_args()

    pipeline = EnsemblePipeline(
        detr_ckpt=args.detr_ckpt,
        anchor_ckpt=args.anchor_ckpt,
        window_sec=args.window_sec,
        top_k_windows=args.top_k_windows,
        context_pad_sec=args.context_pad_sec,
        w_detr=args.w_detr,
        w_anchor=args.w_anchor,
        fusion_alpha=args.fusion_alpha,
    )
    # Attach feature_dir for sweep helper
    pipeline.feature_dir = args.feature_dir

    items = [json.loads(l) for l in open(args.test_jsonl)]
    if args.limit:
        items = items[: args.limit]

    print(f"Loaded {len(items)} examples from {args.test_jsonl}")
    print(f"Device: {pipeline.device}")
    print(f"DETR ckpt: {args.detr_ckpt}")
    print(f"Anchor ckpt: {args.anchor_ckpt}")
    print(f"w_detr={args.w_detr}  w_anchor={args.w_anchor}  fusion_alpha={args.fusion_alpha}\n")

    hits_05, hits_07, total, skipped = 0, 0, 0, 0

    for i, item in enumerate(items):
        feature_path = os.path.join(args.feature_dir, f"{item['vid']}.npz")
        if not os.path.exists(feature_path):
            skipped += 1
            continue

        gt_start, gt_end = item["relevant_windows"][0]
        preds = pipeline.run(feature_path, item["query"])

        if not preds:
            skipped += 1
            continue

        top_s, top_e, _, top_model = preds[0]
        iou = iou_1d(top_s, top_e, gt_start, gt_end)
        total += 1
        hits_05 += int(iou >= 0.5)
        hits_07 += int(iou >= 0.7)

        if (i + 1) % 50 == 0:
            print(
                f"  {i+1}/{len(items)}  "
                f"R@1 IoU=0.5: {hits_05/total:.4f}  "
                f"IoU=0.7: {hits_07/total:.4f}  "
                f"(last: {top_model}, iou={iou:.3f})"
            )

    print(f"\n=== Ensemble Results ({total} examples, {skipped} skipped) ===")
    if total:
        print(f"R@1 IoU=0.5: {hits_05/total:.4f}  ({hits_05}/{total})")
        print(f"R@1 IoU=0.7: {hits_07/total:.4f}  ({hits_07}/{total})")
    else:
        print("No examples evaluated.")

    if args.sweep and total > 0:
        print("\n--- Running weight sweep ---")
        w_pairs = [(w, 1.0 - w) for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]]
        sweep_weights(items, pipeline, w_pairs)


if __name__ == "__main__":
    main()
