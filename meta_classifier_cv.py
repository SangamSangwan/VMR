import torch
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def iou_1d(pred, gt):
    pred_s, pred_e = pred
    gt_s, gt_e = gt
    inter = max(0.0, min(pred_e, gt_e) - max(pred_s, gt_s))
    union = max(pred_e, gt_e) - min(pred_s, gt_s)
    if union <= 0:
        return 0.0
    return inter / union

data = torch.load("cached_eval_300.pt", weights_only=False)

# Build feature matrix and target labels
# For each sample, target is 1 if DETR IoU > Anchor IoU, else 0
X = []
y = []
samples = []

for r in data:
    gt = r["gt"]
    best_cand = max(r["cands"], key=lambda c: c["sim"])
    s_d, e_d, c_d = best_cand["detr"]
    s_a, e_a, c_a = best_cand["anchor"]

    iou_d = iou_1d((s_d, e_d), gt)
    iou_a = iou_1d((s_a, e_a), gt)

    agree = iou_1d((s_d, e_d), (s_a, e_a))
    d_dur = e_d - s_d
    a_dur = e_a - s_a

    # Features
    feats = [
        best_cand["sim"],
        c_d,
        c_a,
        c_d - c_a,
        d_dur,
        a_dur,
        abs(d_dur - a_dur),
        agree
    ]
    X.append(feats)
    # Target: 1 if DETR was strictly better, 0 otherwise
    y.append(1 if iou_d > iou_a and iou_d >= 0.5 else 0)
    samples.append((gt, (s_d, e_d), (s_a, e_a), agree))

X = np.array(X)
y = np.array(y)

print(f"Total positive labels (DETR better & valid): {y.sum()} / {len(y)}")

# 5-fold cross validation to evaluate generalization
kf = KFold(n_splits=5, shuffle=True, random_state=42)
anchor_baseline_hits = 0
ensemble_hits = 0
agreement_blend_hits = 0

for train_idx, val_idx in kf.split(X):
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Handle class imbalance
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_val)[:, 1]

    for i, idx in enumerate(val_idx):
        gt, d_pred, a_pred, agree = samples[idx]
        # Baseline anchor
        if iou_1d(a_pred, gt) >= 0.5:
            anchor_baseline_hits += 1

        # Agreement blend (if agree >= 0.6 average, else anchor)
        if agree >= 0.6:
            blend = ((d_pred[0] + a_pred[0])/2, (d_pred[1] + a_pred[1])/2)
        else:
            blend = a_pred
        if iou_1d(blend, gt) >= 0.5:
            agreement_blend_hits += 1

        # Meta-classifier: if high prob DETR is better
        if probs[i] > 0.65:
            pred = d_pred
        else:
            pred = blend
        if iou_1d(pred, gt) >= 0.5:
            ensemble_hits += 1

n = len(samples)
print(f"Anchor Standalone R@0.5:      {anchor_baseline_hits/n:.4f}")
print(f"Agreement-Blend (No ML):      {agreement_blend_hits/n:.4f}")
print(f"Meta-Classifier (5-fold CV):  {ensemble_hits/n:.4f}")
