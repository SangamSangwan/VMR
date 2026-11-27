"""
eval_giou_model.py -- Benchmark GIoU-trained anchor_v3 vs original anchor_v3.
Tests:
  A) Baseline:    grounding_anchor_v3_attn.pt  ctx=5s  (known: Short R@1@0.5=0.4100)
  B) GIoU ctx=5s: grounding_anchor_v3_giou.pt  ctx=5s
  C) GIoU ctx=10s:grounding_anchor_v3_giou.pt  ctx=10s
"""
import json
import os
import random
import tempfile
import numpy as np

from src.pipeline import MomentRetrievalPipeline
from eval_long_video_synthetic import build_synthetic_long_video, iou_1d

FDIR = "data/charades_sta/features"
TEST_JSONL = "data/charades_sta/test_subset.jsonl"
NUM_SHORT = 300
NUM_LONG = 50

items = [json.loads(l) for l in open(TEST_JSONL)][:NUM_SHORT]
all_vids = [os.path.splitext(f)[0] for f in os.listdir(FDIR) if f.endswith(".npz")]

CONFIGS = [
    ("Baseline  (v3_attn, ctx=5s)",  "grounding_anchor_v3_attn.pt", 5.0),
    ("GIoU      (v3_giou, ctx=5s)",  "grounding_anchor_v3_giou.pt", 5.0),
    ("GIoU      (v3_giou, ctx=10s)", "grounding_anchor_v3_giou.pt", 10.0),
]

tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
tmp.close()

results = {}

try:
    for label, ckpt, ctx in CONFIGS:
        print(f"\n{'='*65}")
        print(f"  {label}")
        print(f"{'='*65}", flush=True)

        pipe = MomentRetrievalPipeline(
            grounding_ckpt=ckpt,
            detr_ckpt="grounding_head_v2_confloss.pt",
            stage1_adapter_ckpt="stage1_adapter_charades.pt",
            reranker_ckpt="span_reranker_charades.pt",
            rerank_weight=0.3,
            window_sec=7.5,
            context_pad_sec=ctx,
        )

        # Short clips
        h3 = h5 = h7 = n = 0
        for it in items:
            fp = os.path.join(FDIR, it["vid"] + ".npz")
            if not os.path.exists(fp):
                continue
            preds = pipe.run(fp, it["query"], use_grounding=True)
            if not preds:
                continue
            gt = tuple(it["relevant_windows"][0])
            iou = iou_1d((preds[0].start_sec, preds[0].end_sec), gt)
            n += 1
            if iou >= 0.3: h3 += 1
            if iou >= 0.5: h5 += 1
            if iou >= 0.7: h7 += 1
        print(f"\n  Short-{NUM_SHORT} (n={n}): "
              f"R@1@0.3={h3/n:.4f} | R@1@0.5={h5/n:.4f} | R@1@0.7={h7/n:.4f}", flush=True)
        results[label] = dict(r3=h3/n, r5=h5/n, r7=h7/n, long={})

        # Long video tiers
        for target_sec in [300, 900, 1800]:
            rng = random.Random(42)
            s1 = r1_3 = r1_5 = r1_7 = r5_5 = 0
            for it in items[:NUM_LONG]:
                embs, bnds, gt, dur = build_synthetic_long_video(
                    it["vid"], tuple(it["relevant_windows"][0]),
                    all_vids, FDIR, target_sec, rng,
                )
                np.savez(tmp.name, embeddings=embs, window_bounds=bnds)
                coarse = pipe.run(tmp.name, it["query"], use_grounding=False)
                preds  = pipe.run(tmp.name, it["query"], use_grounding=True)
                if any(iou_1d((c.start_sec, c.end_sec), gt) > 0.0 for c in coarse):
                    s1 += 1
                if preds:
                    top_iou = iou_1d((preds[0].start_sec, preds[0].end_sec), gt)
                    if top_iou >= 0.3: r1_3 += 1
                    if top_iou >= 0.5: r1_5 += 1
                    if top_iou >= 0.7: r1_7 += 1
                    if any(iou_1d((p.start_sec, p.end_sec), gt) >= 0.5 for p in preds[:5]):
                        r5_5 += 1
            N = NUM_LONG
            results[label]["long"][target_sec] = dict(s1=s1/N, r5=r1_5/N, r7=r1_7/N, r5k=r5_5/N)
            print(f"  {target_sec//60:2d}m | Stage1={s1/N:.3f} | "
                  f"R@1@0.3={r1_3/N:.3f} | R@1@0.5={r1_5/N:.3f} | "
                  f"R@1@0.7={r1_7/N:.3f} | R@5@0.5={r5_5/N:.3f}", flush=True)

    # Delta summary
    print(f"\n{'='*65}")
    print("  SUMMARY TABLE")
    print(f"{'='*65}")
    hdr = f"  {'Config':<30} {'ShrtR@1@0.5':>11} {'ShrtR@1@0.7':>11} {'5mR@1@0.5':>10} {'15mR@1@0.5':>11} {'30mR@1@0.5':>11}"
    print(hdr)
    for lbl, r in results.items():
        print(f"  {lbl:<30} {r['r5']:>11.4f} {r['r7']:>11.4f} "
              f"{r['long'][300]['r5']:>10.3f} {r['long'][900]['r5']:>11.3f} {r['long'][1800]['r5']:>11.3f}")

    # Delta vs baseline
    print(f"\n  {'Delta (GIoU ctx=5s vs Baseline)':<30}", end="")
    base = results["Baseline  (v3_attn, ctx=5s)"]
    giou = results["GIoU      (v3_giou, ctx=5s)"]
    print(f" {giou['r5']-base['r5']:>+11.4f} {giou['r7']-base['r7']:>+11.4f} "
          f"{giou['long'][300]['r5']-base['long'][300]['r5']:>+10.3f} "
          f"{giou['long'][900]['r5']-base['long'][900]['r5']:>+11.3f} "
          f"{giou['long'][1800]['r5']-base['long'][1800]['r5']:>+11.3f}")

finally:
    if os.path.exists(tmp.name):
        os.remove(tmp.name)

