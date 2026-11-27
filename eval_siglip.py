"""
eval_siglip.py  --  Benchmark grounding_anchor_v2_siglip25.pt
on the 300-sample SigLIP test split and synthetic long videos.
"""
import json, os, random, tempfile
import numpy as np
from src.pipeline import MomentRetrievalPipeline
from eval_long_video_synthetic import build_synthetic_long_video, iou_1d

FDIR = "data/charades_sta/features_siglip_25"
import sys
CKPT = sys.argv[1] if len(sys.argv) > 1 else "grounding_anchor_v2_siglip25_full.pt"
TEST_JSONL = sys.argv[2] if len(sys.argv) > 2 else "data/charades_sta/test_siglip_300.jsonl"

test_items = [json.loads(l) for l in open(TEST_JSONL)]

pipeline = MomentRetrievalPipeline(
    grounding_ckpt=CKPT,
    window_sec=2.5,
    clip_model_name="ViT-B-16-SigLIP",
    clip_pretrained="webli",
)

# ---- Short-clip eval (Charades-STA 300) ----
print("=== Charades-STA 300 (SigLIP 2.5s) ===")
for alpha in [0.0, 0.5, 0.85, 1.0]:
    h3 = h5 = h7 = n = 0
    for it in test_items:
        vid = it["vid"]
        fp = os.path.join(FDIR, vid + ".npz")
        if not os.path.exists(fp):
            continue
        preds = pipeline.run(fp, it["query"], use_grounding=True, fusion_alpha=alpha)
        if not preds:
            continue
        gt = tuple(it["relevant_windows"][0])
        iou = iou_1d((preds[0].start_sec, preds[0].end_sec), gt)
        n += 1
        if iou >= 0.3: h3 += 1
        if iou >= 0.5: h5 += 1
        if iou >= 0.7: h7 += 1
    print(f"alpha={alpha:.2f} (n={n}) -> R@1@0.3={h3/max(n,1):.4f} | R@1@0.5={h5/max(n,1):.4f} | R@1@0.7={h7/max(n,1):.4f}", flush=True)

# ---- Long-video eval ----
print("\n=== Synthetic Long Video (SigLIP 2.5s, n=50 per tier) ===")
all_vids = [os.path.splitext(f)[0] for f in os.listdir(FDIR) if f.endswith(".npz")]

tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
tmp.close()
try:
    for target_sec in [30, 300, 900, 1800]:
        rng = random.Random(42)
        s1 = r1_3 = r1_5 = r1_7 = r5_5 = 0
        for it in test_items[:50]:
            embs, bnds, gt, dur = build_synthetic_long_video(
                it["vid"], tuple(it["relevant_windows"][0]),
                all_vids, FDIR, target_sec, rng,
            )
            np.savez(tmp.name, embeddings=embs, window_bounds=bnds)
            coarse = pipeline.run(tmp.name, it["query"], use_grounding=False)
            preds  = pipeline.run(tmp.name, it["query"], use_grounding=True, fusion_alpha=0.85)
            if any(iou_1d((c.start_sec, c.end_sec), gt) > 0 for c in coarse):
                s1 += 1
            if preds:
                top_iou = iou_1d((preds[0].start_sec, preds[0].end_sec), gt)
                if top_iou >= 0.3: r1_3 += 1
                if top_iou >= 0.5: r1_5 += 1
                if top_iou >= 0.7: r1_7 += 1
                if any(iou_1d((x.start_sec, x.end_sec), gt) >= 0.5 for x in preds[:5]):
                    r5_5 += 1
        n = 50
        print(
            f"Target {int(target_sec/60):3d}m | Stage1={s1/n:.3f} | "
            f"R@1@0.3={r1_3/n:.3f} | R@1@0.5={r1_5/n:.3f} | R@1@0.7={r1_7/n:.3f} | "
            f"R@5@0.5={r5_5/n:.3f}", flush=True
        )
finally:
    os.remove(tmp.name)

