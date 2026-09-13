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
n = len(data)

models = ["DETR v2", "Anchor v2", "Agreement-Blend Ensemble (thr=0.6)", "Oracle Union Ceiling"]
metrics = {"R@0.3": [0]*4, "R@0.5": [0]*4, "R@0.7": [0]*4, "mIoU": [0.0]*4}

for r in data:
    gt = r["gt"]
    best_cand = max(r["cands"], key=lambda c: c["sim"])
    s_d, e_d, c_d = best_cand["detr"]
    s_a, e_a, c_a = best_cand["anchor"]

    d_pred = (s_d, e_d)
    a_pred = (s_a, e_a)

    agree = iou_1d(d_pred, a_pred)
    if agree >= 0.6:
        blend_pred = ((s_d + s_a)/2, (e_d + e_a)/2)
    else:
        blend_pred = a_pred

    iou_d = iou_1d(d_pred, gt)
    iou_a = iou_1d(a_pred, gt)
    iou_b = iou_1d(blend_pred, gt)
    iou_oracle = max(iou_d, iou_a)

    ious = [iou_d, iou_a, iou_b, iou_oracle]

    for m_idx, iou in enumerate(ious):
        if iou >= 0.3: metrics["R@0.3"][m_idx] += 1
        if iou >= 0.5: metrics["R@0.5"][m_idx] += 1
        if iou >= 0.7: metrics["R@0.7"][m_idx] += 1
        metrics["mIoU"][m_idx] += iou

print("=" * 80)
print(f"{'Model / Pipeline':<35} | {'R@1 (0.3)':<10} | {'R@1 (0.5)':<10} | {'R@1 (0.7)':<10} | {'mIoU':<8}")
print("-" * 80)
for idx, name in enumerate(models):
    r3 = metrics["R@0.3"][idx] / n
    r5 = metrics["R@0.5"][idx] / n
    r7 = metrics["R@0.7"][idx] / n
    miou = metrics["mIoU"][idx] / n
    print(f"{name:<35} | {r3:<10.4f} | {r5:<10.4f} | {r7:<10.4f} | {miou:<8.4f}")
print("=" * 80)
