"""
eval_5s_pipeline.py  --  Side-by-side benchmark: 5s ViT-B-32 pipeline vs 7.5s baseline.

Pipelines:
  A) 7.5s baseline  : grounding_anchor_v3_attn.pt + grounding_head_v2_confloss.pt
                      + stage1_adapter_charades.pt + span_reranker_charades.pt
  B) 5s pipeline    : grounding_anchor_v3_5s.pt + grounding_head_v2_confloss.pt
                      + stage1_adapter_5s.pt + span_reranker_5s.pt  (window_sec=5.0)

Eval sets:
  - Short: 300 Charades-STA test clips (features from each pipeline's own feature dir)
  - Long:  50 synthetic videos at 5m / 15m / 30m
"""
import json
import os
import random
import tempfile
import numpy as np

from src.pipeline import MomentRetrievalPipeline
from eval_long_video_synthetic import build_synthetic_long_video, iou_1d

FDIR_75 = "data/charades_sta/features"
FDIR_5S = "data/charades_sta/features_vitb32_5s"
TEST_JSONL = "data/charades_sta/test_subset.jsonl"
NUM_SHORT = 300
NUM_LONG = 50

items = [json.loads(l) for l in open(TEST_JSONL)][:NUM_SHORT]
all_vids_75 = [os.path.splitext(f)[0] for f in os.listdir(FDIR_75) if f.endswith(".npz")]
all_vids_5s = [os.path.splitext(f)[0] for f in os.listdir(FDIR_5S) if f.endswith(".npz")]

CONFIGS = [
    {
        "label": "7.5s baseline (anchor_v3 + reranker w=0.3)",
        "grounding_ckpt": "grounding_anchor_v3_attn.pt",
        "detr_ckpt": "grounding_head_v2_confloss.pt",
        "stage1_adapter_ckpt": "stage1_adapter_charades.pt",
        "reranker_ckpt": "span_reranker_charades.pt",
        "rerank_weight": 0.3,
        "window_sec": 7.5,
        "fdir": FDIR_75,
        "all_vids": all_vids_75,
    },
    {
        "label": "5s pipeline  (anchor_v3_5s + reranker_5s w=0.3)",
        "grounding_ckpt": "grounding_anchor_v3_5s.pt",
        "detr_ckpt": "grounding_head_v2_confloss.pt",
        "stage1_adapter_ckpt": "stage1_adapter_5s.pt",
        "reranker_ckpt": "span_reranker_5s.pt",
        "rerank_weight": 0.3,
        "window_sec": 5.0,
        "fdir": FDIR_5S,
        "all_vids": all_vids_5s,
    },
]

tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
tmp.close()

results = {}

try:
    for cfg in CONFIGS:
        label = cfg["label"]
        fdir = cfg["fdir"]
        all_vids = cfg["all_vids"]
        print(f"\n{'='*70}")
        print(f"  {label}")
        print(f"{'='*70}", flush=True)

        pipe = MomentRetrievalPipeline(
            grounding_ckpt=cfg["grounding_ckpt"],
            detr_ckpt=cfg["detr_ckpt"],
            stage1_adapter_ckpt=cfg["stage1_adapter_ckpt"],
            reranker_ckpt=cfg["reranker_ckpt"],
            rerank_weight=cfg["rerank_weight"],
            window_sec=cfg["window_sec"],
        )

        # ---- SHORT CLIPS ----
        h3 = h5 = h7 = n = 0
        for it in items:
            fp = os.path.join(fdir, it["vid"] + ".npz")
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

        short_res = dict(n=n, r3=h3/n, r5=h5/n, r7=h7/n)
        print(
            f"\n  Short-{NUM_SHORT} (n={n}): "
            f"R@1@0.3={h3/n:.4f} | R@1@0.5={h5/n:.4f} | R@1@0.7={h7/n:.4f}",
            flush=True,
        )

        # ---- LONG VIDEO TIERS ----
        long_res = {}
        for target_sec in [300, 900, 1800]:
            rng = random.Random(42)
            s1 = r1_3 = r1_5 = r1_7 = r5_5 = 0
            for it in items[:NUM_LONG]:
                embs, bnds, gt, dur = build_synthetic_long_video(
                    it["vid"], tuple(it["relevant_windows"][0]),
                    all_vids, fdir, target_sec, rng,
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
            long_res[target_sec] = dict(s1=s1/N, r3=r1_3/N, r5=r1_5/N, r7=r1_7/N, r5k=r5_5/N)
            print(
                f"  {target_sec//60:2d}m | Stage1={s1/N:.3f} | "
                f"R@1@0.3={r1_3/N:.3f} | R@1@0.5={r1_5/N:.3f} | "
                f"R@1@0.7={r1_7/N:.3f} | R@5@0.5={r5_5/N:.3f}",
                flush=True,
            )

        results[label] = dict(short=short_res, long=long_res)

    # ---- DELTA SUMMARY ----
    print(f"\n{'='*70}")
    print("  DELTA: 5s pipeline vs 7.5s baseline")
    print(f"{'='*70}")
    b = results[CONFIGS[0]["label"]]
    n = results[CONFIGS[1]["label"]]
    def d(new, old): return f"{new:.4f} ({'+' if new>=old else ''}{new-old:+.4f})"
    print(f"  Short R@1@0.3: {d(n['short']['r3'], b['short']['r3'])}")
    print(f"  Short R@1@0.5: {d(n['short']['r5'], b['short']['r5'])}")
    print(f"  Short R@1@0.7: {d(n['short']['r7'], b['short']['r7'])}")
    for sec in [300, 900, 1800]:
        bn, nn = b["long"][sec], n["long"][sec]
        print(f"  {sec//60:2d}m R@1@0.5: {d(nn['r5'], bn['r5'])}  |  R@5@0.5: {d(nn['r5k'], bn['r5k'])}")

finally:
    if os.path.exists(tmp.name):
        os.remove(tmp.name)

