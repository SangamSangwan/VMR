"""
eval_long_video_synthetic.py

Needle-in-a-haystack long-video stress test.
Concatenates distractor Charades-STA feature files around a target test clip
to construct 5-min, 15-min, and 30-min videos with exact ground-truth timestamps,
then evaluates Stage-1 recall and end-to-end R@1 / R@5.
"""
import json
import os
import random
import tempfile
import time

import numpy as np

from src.pipeline import MomentRetrievalPipeline, resolve_default_checkpoints


def iou_1d(pred, gt):
    inter = max(0.0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = max(pred[1], gt[1]) - min(pred[0], gt[0])
    return inter / union if union > 0 else 0.0


def build_synthetic_long_video(target_vid, target_gt, all_vids, feature_dir, min_duration_sec, rng):
    """Concatenate distractor .npz files around target_vid to reach min_duration_sec."""
    distractors = [v for v in all_vids if v != target_vid]
    rng.shuffle(distractors)

    target_data = np.load(os.path.join(feature_dir, f"{target_vid}.npz"))
    target_dur = float(target_data["window_bounds"][-1, 1])

    pre_clips, post_clips = [], []
    total_dur = target_dur
    idx = 0
    while total_dur < min_duration_sec and idx < len(distractors):
        p = os.path.join(feature_dir, f"{distractors[idx]}.npz")
        idx += 1
        if not os.path.exists(p):
            continue
        d = np.load(p)
        if len(d["window_bounds"]) == 0:
            continue
        clip_dur = float(d["window_bounds"][-1, 1])
        if rng.random() < 0.5:
            pre_clips.append((d["embeddings"], d["window_bounds"], clip_dur))
        else:
            post_clips.append((d["embeddings"], d["window_bounds"], clip_dur))
        total_dur += clip_dur

    all_embs = []
    all_bounds = []
    offset = 0.0

    for embs, bnds, dur in pre_clips:
        all_embs.append(embs)
        all_bounds.append(bnds + offset)
        offset += dur

    gt_shifted = (target_gt[0] + offset, target_gt[1] + offset)
    all_embs.append(target_data["embeddings"])
    all_bounds.append(target_data["window_bounds"] + offset)
    offset += target_dur

    for embs, bnds, dur in post_clips:
        all_embs.append(embs)
        all_bounds.append(bnds + offset)
        offset += dur

    return np.vstack(all_embs), np.vstack(all_bounds), gt_shifted, offset


def evaluate_duration(pipeline, items, all_vids, feature_dir, target_sec, num_samples=50, seed=42):
    rng = random.Random(seed)
    r1_03 = r1_05 = r1_07 = r5_05 = stage1_hit = 0
    total_ms = 0.0
    durations = []

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        for item in items[:num_samples]:
            embs, bnds, gt_shifted, dur = build_synthetic_long_video(
                item["vid"],
                tuple(item["relevant_windows"][0]),
                all_vids,
                feature_dir,
                target_sec,
                rng,
            )
            durations.append(dur)
            np.savez(tmp_path, embeddings=embs, window_bounds=bnds)

            t0 = time.perf_counter()
            coarse_preds = pipeline.run(tmp_path, item["query"], use_grounding=False)
            preds = pipeline.run(tmp_path, item["query"], use_grounding=True)
            total_ms += (time.perf_counter() - t0) * 1000.0

            if any(iou_1d((c.start_sec, c.end_sec), gt_shifted) > 0.0 for c in coarse_preds):
                stage1_hit += 1

            if preds:
                top_iou = iou_1d((preds[0].start_sec, preds[0].end_sec), gt_shifted)
                if top_iou >= 0.3:
                    r1_03 += 1
                if top_iou >= 0.5:
                    r1_05 += 1
                if top_iou >= 0.7:
                    r1_07 += 1
                if any(iou_1d((p.start_sec, p.end_sec), gt_shifted) >= 0.5 for p in preds[:5]):
                    r5_05 += 1
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    n = min(num_samples, len(items))
    avg_min = np.mean(durations) / 60.0
    print(
        f"Target {target_sec/60:4.0f}m (avg {avg_min:4.1f}m) | "
        f"Stage1-Hit={stage1_hit/n:.3f} | "
        f"R@1@0.3={r1_03/n:.3f} | R@1@0.5={r1_05/n:.3f} | R@1@0.7={r1_07/n:.3f} | "
        f"R@5@0.5={r5_05/n:.3f} | {total_ms/n:5.1f} ms/query"
    )


def main():
    feature_dir = "data/charades_sta/features"
    items = [json.loads(l) for l in open("data/charades_sta/test_subset.jsonl")]
    all_vids = [
        os.path.splitext(f)[0]
        for f in os.listdir(feature_dir)
        if f.endswith(".npz")
    ]

    ckpt, detr_ckpt = resolve_default_checkpoints()
    pipeline = MomentRetrievalPipeline(grounding_ckpt=ckpt, detr_ckpt=detr_ckpt)
    print(f"Pipeline: model_type={pipeline.model_type}, alpha={pipeline.default_alpha}, scale_top_k={pipeline.scale_top_k}")
    print("-" * 105)
    for target_sec in [30, 300, 900, 1800]:
        evaluate_duration(pipeline, items, all_vids, feature_dir, target_sec=target_sec, num_samples=50)


if __name__ == "__main__":
    main()

