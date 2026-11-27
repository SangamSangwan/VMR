"""
eval_option_d.py  --  Benchmark ContrastiveStage1Adapter (stage1_adapter_charades.pt)
with anchor_v2 blend and anchor_v3 on Charades-STA 300 and Synthetic Long Videos.
"""
import json
import os
import random
import tempfile
import numpy as np

from src.pipeline import MomentRetrievalPipeline, resolve_default_checkpoints
from eval_long_video_synthetic import build_synthetic_long_video, iou_1d

FDIR = "data/charades_sta/features"
TEST_JSONL = "data/charades_sta/test_subset.jsonl"

items = [json.loads(l) for l in open(TEST_JSONL)][:300]
all_vids = [os.path.splitext(f)[0] for f in os.listdir(FDIR) if f.endswith(".npz")]
v2_ckpt, detr_ckpt = resolve_default_checkpoints()

configs = [
    ("v2_blend + Stage1Adapter (alpha=0.85)", v2_ckpt, detr_ckpt, "stage1_adapter_charades.pt", 0.85),
    ("v2_blend + Stage1Adapter (alpha=0.50)", v2_ckpt, detr_ckpt, "stage1_adapter_charades.pt", 0.50),
    ("v3_attn + Stage1Adapter (alpha=0.85)", "grounding_anchor_v3_attn.pt", None, "stage1_adapter_charades.pt", 0.85),
]

tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
tmp.close()

try:
    for label, ckpt, d_ckpt, adapter_ckpt, alpha in configs:
        pipe = MomentRetrievalPipeline(
            grounding_ckpt=ckpt,
            detr_ckpt=d_ckpt,
            stage1_adapter_ckpt=adapter_ckpt,
        )
        h3 = h5 = h7 = n = 0
        for it in items:
            fp = os.path.join(FDIR, it["vid"] + ".npz")
            if not os.path.exists(fp):
                continue
            preds = pipe.run(fp, it["query"], use_grounding=True, fusion_alpha=alpha)
            if not preds:
                continue
            gt = tuple(it["relevant_windows"][0])
            iou = iou_1d((preds[0].start_sec, preds[0].end_sec), gt)
            n += 1
            if iou >= 0.3: h3 += 1
            if iou >= 0.5: h5 += 1
            if iou >= 0.7: h7 += 1
        print(f"\n[{label}] Short-300 (n={n}): R@1@0.3={h3/n:.4f} | R@1@0.5={h5/n:.4f} | R@1@0.7={h7/n:.4f}", flush=True)

        for target_sec in [300, 900, 1800]:
            rng = random.Random(42)
            s1 = r1_3 = r1_5 = r1_7 = r5_5 = 0
            for it in items[:50]:
                embs, bnds, gt, dur = build_synthetic_long_video(
                    it["vid"], tuple(it["relevant_windows"][0]),
                    all_vids, FDIR, target_sec, rng,
                )
                np.savez(tmp.name, embeddings=embs, window_bounds=bnds)
                coarse = pipe.run(tmp.name, it["query"], use_grounding=False)
                preds = pipe.run(tmp.name, it["query"], use_grounding=True, fusion_alpha=alpha)
                if any(iou_1d((c.start_sec, c.end_sec), gt) > 0.0 for c in coarse):
                    s1 += 1
                if preds:
                    top_iou = iou_1d((preds[0].start_sec, preds[0].end_sec), gt)
                    if top_iou >= 0.3: r1_3 += 1
                    if top_iou >= 0.5: r1_5 += 1
                    if top_iou >= 0.7: r1_7 += 1
                    if any(iou_1d((p.start_sec, p.end_sec), gt) >= 0.5 for p in preds[:5]):
                        r5_5 += 1
            print(
                f"  Target {target_sec//60:2d}m | Stage1={s1/50:.3f} | "
                f"R@1@0.3={r1_3/50:.3f} | R@1@0.5={r1_5/50:.3f} | R@1@0.7={r1_7/50:.3f} | R@5@0.5={r5_5/50:.3f}",
                flush=True,
            )
finally:
    if os.path.exists(tmp.name):
        os.remove(tmp.name)

