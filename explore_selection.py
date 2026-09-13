import torch
import numpy as np

def iou_1d(pred, gt):
    pred_s, pred_e = pred
    gt_s, gt_e = gt
    inter = max(0.0, min(pred_e, gt_e) - max(pred_s, gt_s))
    union = max(pred_e, gt_e) - min(pred_s, gt_s)
    if union <= 0:
        return 0.0
    return inter / union

data = torch.load("cached_eval_300.pt", weights_only=False)
print(f"Loaded {len(data)} items")

# At alpha=1.0, candidate selection is driven by highest sim
# Let's see: for each sample, which model was right at IoU=0.5?
both_correct = 0
anchor_only = 0
detr_only = 0
neither = 0

diff_stats = []

for r in data:
    gt = r["gt"]
    best_cand = max(r["cands"], key=lambda c: c["sim"])
    s_d, e_d, c_d = best_cand["detr"]
    s_a, e_a, c_a = best_cand["anchor"]

    d_ok = iou_1d((s_d, e_d), gt) >= 0.5
    a_ok = iou_1d((s_a, e_a), gt) >= 0.5

    d_dur = e_d - s_d
    a_dur = e_a - s_a
    gt_dur = gt[1] - gt[0]
    agree = iou_1d((s_d, e_d), (s_a, e_a))

    if d_ok and a_ok:
        both_correct += 1
    elif a_ok and not d_ok:
        anchor_only += 1
    elif d_ok and not a_ok:
        detr_only += 1
        diff_stats.append({
            "type": "detr_wins",
            "c_d": c_d, "c_a": c_a,
            "d_dur": d_dur, "a_dur": a_dur,
            "gt_dur": gt_dur, "agree": agree,
            "sim": best_cand["sim"]
        })
    else:
        neither += 1

print(f"Both correct:   {both_correct} ({both_correct/len(data):.1%})")
print(f"Anchor only:    {anchor_only} ({anchor_only/len(data):.1%})")
print(f"DETR only:      {detr_only} ({detr_only/len(data):.1%})")
print(f"Neither:        {neither} ({neither/len(data):.1%})")

print("\nWhen DETR wins over Anchor:")
for stat in diff_stats[:10]:
    print(f"  DETR conf={stat['c_d']:.3f}, Anchor conf={stat['c_a']:.3f}, d_dur={stat['d_dur']:.1f}s, a_dur={stat['a_dur']:.1f}s, gt_dur={stat['gt_dur']:.1f}s, agree_iou={stat['agree']:.2f}")

# Let's test a simple decision rule:
# What if we pick DETR when DETR confidence is notably higher than Anchor confidence, or when Anchor predicts a very short/long duration?
print("\n--- Exploration of Selection Rules ---")
best_score = 0.0
best_rule = None

for conf_diff_thresh in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
    for min_d_conf in [0.3, 0.4, 0.5, 0.6, 0.7]:
        hits = 0
        for r in data:
            gt = r["gt"]
            best_cand = max(r["cands"], key=lambda c: c["sim"])
            s_d, e_d, c_d = best_cand["detr"]
            s_a, e_a, c_a = best_cand["anchor"]

            # Rule: default Anchor, switch to DETR if DETR is very confident relative to Anchor
            if c_d > min_d_conf and (c_d - c_a) > conf_diff_thresh:
                pred = (s_d, e_d)
            else:
                pred = (s_a, e_a)

            if iou_1d(pred, gt) >= 0.5:
                hits += 1
        acc = hits / len(data)
        if acc > best_score:
            best_score = acc
            best_rule = (conf_diff_thresh, min_d_conf)

print(f"Best confidence switching rule: R@0.5 = {best_score:.4f} with (conf_diff > {best_rule[0]}, min_d_conf > {best_rule[1]})")

# What about multi-candidate NMS / reranking?
# Across top-3 candidates, consider all anchor & DETR predictions
print("\n--- Multi-Candidate Window Re-ranking ---")
for top_n in [1, 2, 3]:
    for alpha in [0.8, 0.9, 1.0]:
        hits05 = 0
        for r in data:
            gt = r["gt"]
            # get all candidates sorted by sim
            sorted_cands = sorted(r["cands"], key=lambda c: -c["sim"])[:top_n]
            # collect anchor preds
            all_a = []
            for c in sorted_cands:
                s, e, conf = c["anchor"]
                score = (c["sim"] ** alpha) * (conf ** (1 - alpha))
                all_a.append(((s, e), score))
            all_a.sort(key=lambda x: -x[1])
            if iou_1d(all_a[0][0], gt) >= 0.5:
                hits05 += 1
        print(f"Top-{top_n} candidates, alpha={alpha}: R@0.5 = {hits05/len(data):.4f}")
