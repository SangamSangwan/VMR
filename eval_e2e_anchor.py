"""
eval_e2e_anchor.py

Honest end-to-end eval for the anchor-based grounding head.
Supports both v1 (AnchorGroundingHead) and v2 (EnhancedAnchorGroundingHead)
via the --model_version flag.

Usage:
    # v1 (original)
    python eval_e2e_anchor.py --test_jsonl data/charades_sta/test_subset.jsonl \\
        --feature_dir data/charades_sta/features --ckpt checkpoints/grounding_anchor_v1_best.pt

    # v2 (enhanced with BiGRU + boundary-aware pooling)
    python eval_e2e_anchor.py --test_jsonl data/charades_sta/test_subset.jsonl \\
        --feature_dir data/charades_sta/features \\
        --ckpt checkpoints/grounding_anchor_v2_charades_best.pt --model_version 2
"""
import argparse
import json
import os

import numpy as np
import torch

from src.features.clip_extractor import ClipEmbedder
from src.retrieval.coarse_retrieval import cosine_topk, merge_adjacent_candidates
from src.grounding_anchor.model import AnchorGroundingHead
from src.grounding_anchor.model_v2 import EnhancedAnchorGroundingHead


def iou_1d(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / union if union > 0 else 0.0


class AnchorPipeline:
    """Two-stage pipeline with either AnchorGroundingHead (v1) or
    EnhancedAnchorGroundingHead (v2). Reads pre-extracted .npz features
    or raw .mp4 files."""

    def __init__(self, grounding_ckpt=None, model_version=1,
                 window_sec=7.5, top_k_windows=5,
                 context_pad_sec=5.0, fusion_alpha=0.4, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder = ClipEmbedder(device=self.device)
        self.window_sec = window_sec
        self.top_k_windows = top_k_windows
        self.context_pad_sec = context_pad_sec
        self.fusion_alpha = fusion_alpha
        self.model_version = model_version

        if model_version == 2:
            self.grounder = EnhancedAnchorGroundingHead().to(self.device)
            self._to_timestamps = EnhancedAnchorGroundingHead.to_timestamps
        else:
            self.grounder = AnchorGroundingHead().to(self.device)
            self._to_timestamps = AnchorGroundingHead.to_timestamps

        if grounding_ckpt:
            self.grounder.load_state_dict(
                torch.load(grounding_ckpt, map_location=self.device)
            )
        self.grounder.eval()
        print(f"Loaded AnchorGroundingHead v{model_version} from {grounding_ckpt}")

    def _get_features(self, input_path):
        if input_path.endswith(".npz"):
            data = np.load(input_path)
            return data["embeddings"], data["window_bounds"]
        else:
            window_embs, windows = self.embedder.embed_video(input_path, self.window_sec)
            bounds = np.array([[w.start_sec, w.end_sec] for w in windows])
            return window_embs, bounds

    def run(self, input_path, query):
        window_embs, bounds = self._get_features(input_path)
        query_emb = self.embedder.embed_text(query)

        effective_k = min(self.top_k_windows, max(1, len(bounds) // 2))
        candidates = cosine_topk(window_embs, query_emb, bounds, top_k=effective_k)
        merged = merge_adjacent_candidates(candidates)

        predictions = []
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

            with torch.no_grad():
                centers, widths, scores = self.grounder(local_feats, q_feat)
            probs = torch.sigmoid(scores)[0]
            best_i = int(probs.argmax())

            local_bounds = bounds[mask]
            start_sec, end_sec = self._to_timestamps(
                centers[0, best_i].item(),
                widths[0, best_i].item(),
                local_bounds[0, 0],
                local_bounds[-1, 1],
            )
            stage2_conf = float(probs[best_i])
            stage1_sim = max(1e-4, float(cand.score))
            fused = (stage1_sim ** self.fusion_alpha) * (stage2_conf ** (1 - self.fusion_alpha))
            predictions.append((start_sec, end_sec, fused))

        predictions.sort(key=lambda p: -p[2])
        return predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_jsonl", required=True)
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--feature_dir", default=None,
                    help="Path to pre-extracted .npz features (preferred, much faster)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model_version", type=int, default=1, choices=[1, 2],
                    help="1=AnchorGroundingHead, 2=EnhancedAnchorGroundingHead")
    ap.add_argument("--window_sec", type=float, default=7.5)
    ap.add_argument("--top_k_windows", type=int, default=5)
    ap.add_argument("--context_pad_sec", type=float, default=5.0)
    ap.add_argument("--fusion_alpha", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min_gt_duration", type=float, default=0.0)
    ap.add_argument("--max_gt_duration", type=float, default=float("inf"))
    args = ap.parse_args()

    if not args.video_dir and not args.feature_dir:
        ap.error("Provide either --video_dir or --feature_dir")

    pipeline = AnchorPipeline(
        grounding_ckpt=args.ckpt,
        model_version=args.model_version,
        window_sec=args.window_sec,
        top_k_windows=args.top_k_windows,
        context_pad_sec=args.context_pad_sec,
        fusion_alpha=args.fusion_alpha,
    )

    items = [json.loads(l) for l in open(args.test_jsonl)]
    if args.limit:
        items = items[: args.limit]

    hits_05, hits_07, total, skipped = 0, 0, 0, 0

    for i, item in enumerate(items):
        if args.feature_dir:
            input_path = os.path.join(args.feature_dir, f"{item['vid']}.npz")
        else:
            input_path = os.path.join(args.video_dir, f"{item['vid']}.mp4")

        if not os.path.exists(input_path):
            skipped += 1
            continue

        gt_start, gt_end = item["relevant_windows"][0]
        gt_dur = gt_end - gt_start
        if not (args.min_gt_duration <= gt_dur <= args.max_gt_duration):
            continue

        preds = pipeline.run(input_path, item["query"])
        total += 1
        if not preds:
            continue

        top_start, top_end, _ = preds[0]
        iou = iou_1d(top_start, top_end, gt_start, gt_end)
        hits_05 += int(iou >= 0.5)
        hits_07 += int(iou >= 0.7)

        if (i + 1) % 50 == 0:
            print(
                f"  {i+1}/{len(items)}  "
                f"R@1 IoU=0.5: {hits_05/total:.4f}  "
                f"IoU=0.7: {hits_07/total:.4f}"
            )

    print(f"\n=== Anchor v{args.model_version} Results ({total} evaluated, {skipped} skipped) ===")
    if total:
        print(f"R@1 IoU=0.5: {hits_05/total:.4f}  ({hits_05}/{total})")
        print(f"R@1 IoU=0.7: {hits_07/total:.4f}  ({hits_07}/{total})")
    else:
        print("No examples evaluated.")


if __name__ == "__main__":
    main()