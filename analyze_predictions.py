import json
import os
import numpy as np
import torch

from src.features.clip_extractor import ClipEmbedder
from src.retrieval.coarse_retrieval import cosine_topk, merge_adjacent_candidates
from src.grounding.model import MomentDETRLite
from src.grounding_anchor.model_v2 import EnhancedAnchorGroundingHead

def iou_1d(pred, gt):
    pred_s, pred_e = pred
    gt_s, gt_e = gt
    inter = max(0.0, min(pred_e, gt_e) - max(pred_s, gt_s))
    union = max(pred_e, gt_e) - min(pred_s, gt_s)
    if union <= 0:
        return 0.0
    return inter / union

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = ClipEmbedder(device=device)

    detr = MomentDETRLite().to(device)
    detr.load_state_dict(torch.load("grounding_head_v2_confloss.pt", map_location=device))
    detr.eval()

    anchor = EnhancedAnchorGroundingHead().to(device)
    anchor.load_state_dict(torch.load("grounding_anchor_v2_charades.pt", map_location=device))
    anchor.eval()

    items = [json.loads(l) for l in open("data/charades_sta/test_subset.jsonl")][:300]
    feature_dir = "data/charades_sta/features"

    data_records = []

    with torch.no_grad():
        for idx, item in enumerate(items):
            p = os.path.join(feature_dir, f"{item['vid']}.npz")
            if not os.path.exists(p):
                continue
            d = np.load(p)
            embs = d["embeddings"]
            bnds = d["window_bounds"]
            gt = item["relevant_windows"][0]

            q_emb = embedder.embed_text(item["query"])
            top_cands = cosine_topk(embs, q_emb, bnds, top_k=5)
            cands = merge_adjacent_candidates(top_cands)

            cand_results = []
            for c in cands:
                mask = (bnds[:, 0] >= max(0.0, c.start_sec - 5.0)) & (bnds[:, 1] <= c.end_sec + 5.0)
                lf = torch.from_numpy(embs[mask]).float().unsqueeze(0).to(device)
                if lf.shape[1] == 0:
                    continue
                qf = torch.from_numpy(q_emb).float().unsqueeze(0).to(device)
                lb = bnds[mask]
                sim = max(1e-4, float(c.score))

                # DETR
                ct, wt, cf = detr(lf, qf)
                d_probs = torch.sigmoid(cf)[0]
                bi_d = int(d_probs.argmax())
                s_d, e_d = MomentDETRLite.to_timestamps(ct[0, bi_d].item(), wt[0, bi_d].item(), lb[0, 0], lb[-1, 1])
                conf_d = float(d_probs[bi_d])

                # Anchor
                ca, wa, sa = anchor(lf, qf)
                a_probs = torch.sigmoid(sa)[0]
                bi_a = int(a_probs.argmax())
                s_a, e_a = EnhancedAnchorGroundingHead.to_timestamps(ca[0, bi_a].item(), wa[0, bi_a].item(), lb[0, 0], lb[-1, 1])
                conf_a = float(a_probs[bi_a])

                cand_results.append({
                    "sim": sim,
                    "detr": (s_d, e_d, conf_d),
                    "anchor": (s_a, e_a, conf_a)
                })

            if not cand_results:
                continue

            data_records.append({
                "item_idx": idx,
                "vid": item["vid"],
                "query": item["query"],
                "gt": gt,
                "cands": cand_results
            })

    print(f"Total processed: {len(data_records)}")

    # Let's test different alphas for standalone models
    print("\n--- Alpha Sweep (Standalone) ---")
    for alpha in [0.0, 0.2, 0.4, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]:
        # Anchor
        a_h05, a_h07 = 0, 0
        d_h05, d_h07 = 0, 0
        union_05, union_07 = 0, 0

        for r in data_records:
            gt = r["gt"]
            # Rank candidates by (sim^alpha * conf^(1-alpha))
            a_preds = [(c["anchor"][0], c["anchor"][1], (c["sim"]**alpha) * (c["anchor"][2]**(1-alpha))) for c in r["cands"]]
            d_preds = [(c["detr"][0], c["detr"][1], (c["sim"]**alpha) * (c["detr"][2]**(1-alpha))) for c in r["cands"]]
            a_preds.sort(key=lambda x: -x[2])
            d_preds.sort(key=lambda x: -x[2])

            a_top = (a_preds[0][0], a_preds[0][1])
            d_top = (d_preds[0][0], d_preds[0][1])

            a_ok05 = iou_1d(a_top, gt) >= 0.5
            a_ok07 = iou_1d(a_top, gt) >= 0.7
            d_ok05 = iou_1d(d_top, gt) >= 0.5
            d_ok07 = iou_1d(d_top, gt) >= 0.7

            if a_ok05: a_h05 += 1
            if a_ok07: a_h07 += 1
            if d_ok05: d_h05 += 1
            if d_ok07: d_h07 += 1
            if a_ok05 or d_ok05: union_05 += 1
            if a_ok07 or d_ok07: union_07 += 1

        n = len(data_records)
        print(f"alpha={alpha:<4}: Anchor R@0.5={a_h05/n:.4f}, R@0.7={a_h07/n:.4f} | DETR R@0.5={d_h05/n:.4f}, R@0.7={d_h07/n:.4f} | Oracle Union R@0.5={union_05/n:.4f}, R@0.7={union_07/n:.4f}")

    # Now let's test selection strategies!
    print("\n--- Selection Strategies (at best alpha=1.0) ---")
    # What if both models agree (IoU between DETR and Anchor is high)?
    # If they agree, boost confidence or average?
    # What if we use consensus?
    for iou_thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
        hits05, hits07 = 0, 0
        for r in data_records:
            gt = r["gt"]
            # at alpha=1.0, top candidate is the one with highest sim
            best_cand = max(r["cands"], key=lambda c: c["sim"])
            s_d, e_d, conf_d = best_cand["detr"]
            s_a, e_a, conf_a = best_cand["anchor"]

            # Agreement between DETR and Anchor
            agree_iou = iou_1d((s_d, e_d), (s_a, e_a))
            if agree_iou >= iou_thresh:
                # If they agree, take union or anchor or blend
                pred = ((s_d + s_a)/2, (e_d + e_a)/2)
            else:
                # Disagree: pick anchor (since anchor is stronger)
                pred = (s_a, e_a)

            if iou_1d(pred, gt) >= 0.5: hits05 += 1
            if iou_1d(pred, gt) >= 0.7: hits07 += 1

        print(f"Agreement-blend (thresh={iou_thresh}): R@0.5={hits05/n:.4f}, R@0.7={hits07/n:.4f}")

    # Save data_records for further analysis
    torch.save(data_records, "cached_eval_300.pt")
    print("\nSaved cached_eval_300.pt")

if __name__ == "__main__":
    main()
