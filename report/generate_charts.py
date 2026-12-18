"""Generate EDA stats and academic matplotlib charts for the VMR lab report."""
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
OUT  = Path(__file__).parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

# ── 1. EDA Stats on Charades-STA ──
def load_jsonl(p):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

train_rows = load_jsonl(ROOT / "data/charades_sta/train_subset.jsonl")
test_rows  = load_jsonl(ROOT / "data/charades_sta/test_subset.jsonl")

def stats_for(rows):
    vids = set(r["vid"] for r in rows)
    m_durs = [w[1] - w[0] for r in rows for w in r["relevant_windows"]]
    q_lens = [len(r["query"].split()) for r in rows]
    missing = sum(1 for r in rows if not r.get("vid") or not r.get("query") or not r.get("relevant_windows"))
    dups = len(rows) - len(set((r["vid"], r["query"], tuple(tuple(w) for w in r["relevant_windows"])) for r in rows))
    return {
        "records": len(rows),
        "unique_videos": len(vids),
        "moment_mean": round(statistics.mean(m_durs), 2),
        "moment_median": round(statistics.median(m_durs), 2),
        "moment_min": round(min(m_durs), 2),
        "moment_max": round(max(m_durs), 2),
        "query_words_mean": round(statistics.mean(q_lens), 2),
        "query_words_min": min(q_lens),
        "query_words_max": max(q_lens),
        "missing": missing,
        "duplicates": dups,
        "m_durs": m_durs,
        "q_lens": q_lens,
    }

tr_s = stats_for(train_rows)
te_s = stats_for(test_rows)
summary = {k: v for k, v in tr_s.items() if k not in ("m_durs", "q_lens")}
summary_test = {k: v for k, v in te_s.items() if k not in ("m_durs", "q_lens")}
(OUT / "eda_summary.json").write_text(json.dumps({"train": summary, "test": summary_test}, indent=2))
print("EDA:", json.dumps({"train": summary, "test": summary_test}))

# ── Figure 1: EDA Histograms ──
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.1), dpi=200)
ax1.hist(tr_s["m_durs"], bins=28, color="#4a5568", edgecolor="white", alpha=0.9, label="Train (12,408)")
ax1.hist(te_s["m_durs"], bins=28, color="#a0aec0", edgecolor="white", alpha=0.75, label="Test (3,720)")
ax1.axvline(tr_s["moment_mean"], color="#1a202c", linestyle="--", linewidth=1, label=f"Mean ({tr_s['moment_mean']}s)")
ax1.set_title("Ground-Truth Moment Duration Distribution")
ax1.set_xlabel("Moment Duration (seconds)")
ax1.set_ylabel("Number of Queries")
ax1.legend(frameon=False, fontsize=8)
ax1.grid(axis="y", linestyle=":", alpha=0.4)

ax2.hist(tr_s["q_lens"], bins=range(2, 18), color="#2d3748", edgecolor="white", alpha=0.9, align="left")
ax2.axvline(tr_s["query_words_mean"], color="#718096", linestyle="--", linewidth=1, label=f"Mean ({tr_s['query_words_mean']} words)")
ax2.set_title("Query Word-Length Distribution (Train)")
ax2.set_xlabel("Words per Query")
ax2.set_ylabel("Number of Queries")
ax2.legend(frameon=False, fontsize=8)
ax2.grid(axis="y", linestyle=":", alpha=0.4)

plt.tight_layout()
plt.savefig(OUT / "fig1_eda.png", dpi=200)
plt.close()

# ── Figure 2: Model Progression (Honest E2E Charades-STA) ──
models = [
    "Frame & Text\nEncoder Only",
    "Boundary\nCross-Checker",
    "Cross-Checker +\nRetriever Fusion",
    "Full Pipeline\n(+ Localizer &\nReranker)",
]
r05 = [0.3150, 0.2750, 0.3500, 0.4100]
r07 = [0.1600, 0.1350, 0.1750, 0.2033]

x = np.arange(len(models))
w = 0.34
fig, ax = plt.subplots(figsize=(7.6, 3.3), dpi=200)
b1 = ax.bar(x - w/2, [v * 100 for v in r05], w, label="R@1 @ IoU=0.5 (%)", color="#2d3748")
b2 = ax.bar(x + w/2, [v * 100 for v in r07], w, label="R@1 @ IoU=0.7 (%)", color="#a0aec0")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=8.5)
ax.set_ylabel("Recall@1 (%)")
ax.set_ylim(0, 49)
ax.set_title("End-to-End Pipeline Progression on Charades-STA")
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="y", linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(OUT / "fig2_progression.png", dpi=200)
plt.close()

# ── Figure 3: Candidate Span Reranker Weight Ablation ──
weights = [0.0, 0.3, 0.5, 0.7, 1.0]
short_05 = [41.67, 41.00, 41.67, 41.00, 38.00]
m5_05    = [14.0,  18.0,  16.0,  14.0,  12.0]
m15_05   = [8.0,   12.0,  10.0,  10.0,  8.0]
m30_05   = [10.0,  8.0,   8.0,   4.0,   4.0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2), dpi=200)
ax1.plot(weights, short_05, marker="o", color="#1a202c", linewidth=1.8, label="Short-300 R@1@0.5")
ax1.axvline(0.3, color="#718096", linestyle="--", linewidth=1, label="Selected (w=0.3)")
ax1.set_title("Short-Clip Performance vs. Reranker Weight")
ax1.set_xlabel("Reranker Weight (w)")
ax1.set_ylabel("R@1 @ IoU=0.5 (%)")
ax1.set_ylim(34, 45)
ax1.legend(frameon=False, fontsize=8)
ax1.grid(True, linestyle=":", alpha=0.4)

ax2.plot(weights, m5_05, marker="s", color="#2d3748", linewidth=1.6, label="5-min R@1@0.5")
ax2.plot(weights, m15_05, marker="^", color="#718096", linewidth=1.6, label="15-min R@1@0.5")
ax2.plot(weights, m30_05, marker="d", color="#a0aec0", linewidth=1.6, label="30-min R@1@0.5")
ax2.axvline(0.3, color="#718096", linestyle="--", linewidth=1)
ax2.set_title("Long-Video Performance vs. Reranker Weight")
ax2.set_xlabel("Reranker Weight (w)")
ax2.set_ylabel("R@1 @ IoU=0.5 (%)")
ax2.set_ylim(2, 21)
ax2.legend(frameon=False, fontsize=8)
ax2.grid(True, linestyle=":", alpha=0.4)

plt.tight_layout()
plt.savefig(OUT / "fig3_reranker_ablation.png", dpi=200)
plt.close()

# ── Figure 4: 7.5s vs 5.0s Window & LongMix Comparison ──
cats = ["Short R@1@0.5", "5-min R@1@0.5", "15-min R@1@0.5", "30-min R@1@0.5"]
v_75   = [41.00, 18.0, 12.0, 8.0]
v_50   = [36.00, 10.0, 6.0, 10.0]
v_lmix = [37.67, 10.0, 8.0, 8.0]

x = np.arange(len(cats))
w = 0.25
fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=200)
ax.bar(x - w, v_75, w, label="7.5s Default Pipeline", color="#1a202c")
ax.bar(x,     v_50, w, label="5.0s Window Retrain", color="#718096")
ax.bar(x + w, v_lmix, w, label="Synthetic Long-Mix (45s pad)", color="#cbd5e0")
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=8.5)
ax.set_ylabel("R@1 @ IoU=0.5 (%)")
ax.set_ylim(0, 48)
ax.set_title("Ablation: Default 7.5s Pipeline vs. 5.0s Windows & Long-Mix")
ax.legend(frameon=False, fontsize=8.5)
ax.grid(axis="y", linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(OUT / "fig4_ablations.png", dpi=200)
plt.close()

# ── Figure 5: Dedicated Long-Video Evaluation Chart ──
lv_tiers = ["Short Clips\n(~30s, n=300)", "5-Minute\nVideos (n=50)", "15-Minute\nVideos (n=50)", "30-Minute\nVideos (n=50)"]
lv_vals  = [41.00, 18.00, 12.00, 8.00]
fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
bars = ax.bar(lv_tiers, lv_vals, width=0.48, color=["#1a202c", "#2d3748", "#4a5568", "#718096"])
for b in bars:
    h = b.get_height()
    ax.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("R@1 @ IoU=0.5 (%)")
ax.set_ylim(0, 48)
ax.set_title("Final Pipeline Performance Across Video Lengths (R@1 @ IoU=0.5)")
ax.grid(axis="y", linestyle=":", alpha=0.4)
plt.tight_layout()
plt.savefig(OUT / "fig_long_video.png", dpi=200)
plt.close()

# ── Figure 6: Clean Vector-Arrow Pipeline Flowchart ──
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(7.8, 6.2), dpi=200)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

def draw_box(cx, cy, w, h, title, sub, fill="#f7f7f7"):
    box = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                         boxstyle="round,pad=0.08,rounding_size=0.12",
                         facecolor=fill, edgecolor="#222222", linewidth=1.1)
    ax.add_patch(box)
    ax.text(cx, cy + h*0.14, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#111111")
    ax.text(cx, cy - h*0.20, sub, ha="center", va="center", fontsize=8.2, color="#333333")

def draw_arrow(x1, y1, x2, y2):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3",
                          color="#222222", linewidth=1.2)
    ax.add_patch(arr)

draw_box(5.0, 9.15, 7.4, 0.95, "Frame & Text Encoder", "CLIP ViT-B-32: 7.5s video windows + text query -> 512-d vectors")
draw_arrow(5.0, 8.60, 5.0, 8.12)

draw_box(5.0, 7.55, 7.4, 0.95, "Coarse Window Retriever", "Contrastive adapter scores windows & merges top regions (+/-5s pad)")
draw_arrow(5.0, 7.00, 3.0, 6.50)
draw_arrow(5.0, 7.00, 7.0, 6.50)

draw_box(2.7, 5.90, 4.1, 1.00, "Temporal Span Localizer", "BiGRU + 2-Layer Self-Attention\nPredicts exact [start, end] + score")
draw_box(7.3, 5.90, 4.1, 1.00, "Boundary Cross-Checker", "DETR-style Transformer\nIndependent second-opinion span")
draw_arrow(2.7, 5.32, 4.5, 4.78)
draw_arrow(7.3, 5.32, 5.5, 4.78)

draw_box(5.0, 4.20, 7.4, 0.95, "Agreement Check (IoU >= 0.6)", "Yes -> Average both spans   |   No (< 0.6) -> Keep Temporal Span Localizer", fill="#efefef")
draw_arrow(5.0, 3.65, 5.0, 3.18)

draw_box(5.0, 2.60, 7.4, 0.95, "Candidate Span Reranker", "Cross-attention compares top spans side-by-side (blend weight = 0.3)")
draw_arrow(5.0, 2.05, 5.0, 1.58)

draw_box(5.0, 1.00, 7.4, 0.95, "Clip Cutter (ffmpeg)", "Exports ranked MP4 clips with timestamps and relative match scores")

plt.tight_layout()
plt.savefig(OUT / "fig_flowchart.png", dpi=200)
plt.close()

# ── Figure 7: Wide Horizontal Flowchart for PPT Slide 4 ──
fig, ax = plt.subplots(figsize=(12.2, 4.0), dpi=220)
ax.set_xlim(0, 12.2)
ax.set_ylim(0, 4.0)
ax.axis("off")

def hbox(x, y, w, h, title, body, fill="#f7f6f2"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
                       facecolor=fill, edgecolor="#222222", linewidth=1.2)
    ax.add_patch(b)
    ax.text(x + w/2, y + h*0.72, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1b365d")
    ax.text(x + w/2, y + h*0.32, body, ha="center", va="center",
            fontsize=8.8, color="#222222", linespacing=1.35)

def harrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                 arrowstyle="-|>,head_length=6,head_width=3.5",
                 color="#222222", linewidth=1.4))

# 4 main horizontal columns + 5th output box
hbox(0.15, 1.15, 2.05, 1.75, "1. Frame & Text\nEncoder", "CLIP ViT-B-32\nSplits video into 7.5s\nclips & encodes query\ninto 512 numbers")
harrow(2.26, 2.02, 2.58, 2.02)

hbox(2.64, 1.15, 2.10, 1.75, "2. Coarse Window\nRetriever", "Trained Adapter\nScores all clips &\npicks top regions\n(+/- 5s context)")
harrow(4.80, 2.25, 5.12, 2.85)
harrow(4.80, 1.80, 5.12, 1.20)

hbox(5.18, 2.15, 2.30, 1.45, "3a. Temporal Span\nLocalizer", "BiGRU + Self-Attention\nFinds exact start & end")
hbox(5.18, 0.40, 2.30, 1.45, "3b. Boundary\nCross-Checker", "DETR Model\nSecond-opinion span")

harrow(7.54, 2.85, 7.86, 2.25)
harrow(7.54, 1.20, 7.86, 1.80)

hbox(7.92, 1.15, 2.05, 1.75, "4. Candidate Span\nReranker", "IoU >= 0.6: average 3a+3b\nElse keep 3a\nCompares top clips\nside-by-side (w=0.3)", fill="#efede7")
harrow(10.03, 2.02, 10.35, 2.02)

hbox(10.41, 1.15, 1.65, 1.75, "5. Clip\nCutter", "ffmpeg\nCuts ranked\nMP4 clips +\ntimestamps")

plt.tight_layout()
plt.savefig(OUT / "fig_flowchart_horiz.png", dpi=220)
plt.close()

print("All charts saved to", OUT)
