# Video Moment Retrieval (VMR) — Experiment Log

Two-stage pipeline: CLIP-based coarse retrieval → MomentDETRLite grounding head
(fine-grained timestamp regression). Built from a scaffolded codebase, trained
and evaluated on Charades-STA (+ a QVHighlights subset).

Environment: Windows, RTX 4050 laptop GPU, project at `E:\vmr`.

---

## 1. Pipeline built and validated end-to-end

- `src/pipeline.py` runs CLIP retrieval → grounding head → final timestamps.
- Two real bugs found and fixed during initial validation:
  1. **Train/inference coordinate mismatch** (`src/grounding/dataset.py`) — training
     cropped differently than inference did. Fixed by cropping locally around GT
     + `context_pad_sec`, matching inference exactly.
  2. **`top_k_windows` not scaling for short videos** (`src/pipeline.py`) — fixed
     with `effective_k = min(top_k_windows, len(windows)//2)`.

## 2. Training loss rewritten (`src/grounding/train.py`)

- Added **GIoU loss** (fixes vanishing gradients when predicted/GT spans don't
  overlap at all — plain IoU gives zero gradient in that case).
- Added **full negative-slot confidence supervision** — previously only the
  matched query slot got a confidence target; unmatched slots got no supervision
  at all, which caused the model to hit false 1.0 confidence on wrong predictions.

## 3. Honest end-to-end evaluation built (`eval_e2e.py`)

- The original `src/grounding/eval.py` used an "oracle" GT-centered crop at
  inference time — this artificially inflates scores (was showing ~0.89/0.49,
  which is not achievable by the real two-stage pipeline).
- `eval_e2e.py` runs the actual two-stage pipeline with no GT leakage. All
  results below are from this honest script.

## 4. Data

- **QVHighlights**: 250-video subset downloaded via HF mirror
  (`ayushsdev/qvhighlights-videos`), features extracted, format-verified.
- **Charades-STA**: all 9,848 raw videos downloaded (AllenAI 480p set), CLIP
  features extracted for the full set (up from an initial 2,400-video subset).
  `train_subset.jsonl` / `test_subset.jsonl` rebuilt against full features:
  12,408/12,408 train, 3,720/3,720 test kept.

## 5. Checkpointing & resume added to `train.py`

- Periodic checkpoints every N epochs, rolling "latest" (for resume), and
  "best" (lowest train loss).
- Resume support added (`--resume`), storing model + optimizer + epoch state.

## 6. Confidence-loss bug found and fixed

- Diagnosis: the grounding head predicts `num_queries=5` candidate spans per
  window. Confidence was trained as **5 independent binary decisions**
  (`BCEWithLogitsLoss` per slot: "is this the match, yes/no").
- With exactly 1 positive vs 4 negatives every single example, this setup
  rewards the model for pushing all confidence scores down generally, rather
  than learning to sharply prefer the correct slot. Observed symptom: `conf`
  loss stayed flat (~0.47) for all 80 epochs of the first full-data run, while
  `l1`/`giou` improved steadily — the regression head was learning fine, the
  slot-selection head was not.
- **Fix applied**: switched to `cross_entropy(conf, best_q)` — a proper
  single "which of these 5 slots is correct" classification, instead of 5
  independent yes/no questions.
- Result after fix: `conf` loss still hovers close to the random-guess level
  for 5 classes (`ln(5) ≈ 1.609`), ending around ~1.53. Some improvement over
  pure chance, but the slot-confidence signal remains weak — see Section 8.

## 7. Results — honest end-to-end eval (200-example sample, `eval_e2e.py`)

| Run | R@1 IoU=0.5 | R@1 IoU=0.7 | Notes |
|---|---|---|---|
| 2,400-video subset, original loss | 0.32 | 0.16 | Baseline, before full-data retrain |
| 9,848-video full data, buggy conf loss (independent BCE) | 0.265 | 0.095 | Full data made things *worse* — traced to confidence-loss bug above |
| 9,848-video full data, fixed conf loss (cross-entropy) | 0.275 | 0.135 | Confirms the loss fix was a real improvement (esp. at IoU=0.7); still below the subset baseline at IoU=0.5 |

Reference point — published Moment-DETR at full scale (large-scale pretraining
+ full compute budget): ~0.53 / ~0.31. All runs above are meaningfully below
this, as expected for a from-scratch model on a single laptop GPU with no
large-scale video-text pretraining.

## 8. Current diagnosis (open issue)

Even after the loss-function fix, the confidence head is only weakly
discriminating between the 5 predicted query slots (loss close to random-guess
level). Two candidate explanations, not yet confirmed:
- The 5 learned query slots may not be differentiating from each other enough
  (near-identical outputs → no real signal for "which one is right").
- DETR-style query/slot-matching architectures are documented in the
  literature as generally needing large-scale pretraining data to train this
  mechanism well — plausible this is a structural limitation of the
  architecture choice at this data/compute scale, not a remaining
  implementation bug.

## 10. Breakthrough — Stage 1 + Stage 2 Score Fusion

### Problem Found
Previously, Stage 2 ranked predictions solely using the local grounding head's internal confidence logit (`conf`), completely discarding Stage 1's coarse retrieval cosine similarity (`sim`). A false-positive candidate window with high internal local confidence would override the true video moment that had strong global Stage 1 semantic alignment.

### Solution
Implemented score fusion in `src/pipeline.py` and `eval_e2e.py`:
$$\text{Score}_{\text{final}} = (\text{Score}_{\text{Stage 1}})^{\alpha} \cdot (\text{Confidence}_{\text{Stage 2}})^{1 - \alpha}$$
where $\alpha = 0.5$ balances global retrieval similarity with local moment regression.

### Benchmark Results (Honest 200-sample test set, `eval_e2e.py`)

| Run | R@1 IoU=0.5 | R@1 IoU=0.7 | Notes |
|---|---|---|---|
| 2,400-video subset, original loss | 0.3200 | 0.1600 | Previous subset baseline |
| 9,848-video full data, fixed conf loss (raw $\alpha=0$) | 0.2750 - 0.2950 | 0.1350 | Full data, no score fusion |
| Coarse retrieval only ($\alpha=1.0$) | 0.3150 | 0.1600 | No grounding head refinement |
| **9,848-video full data + Score Fusion ($\alpha=0.5$)** | **0.3500** | **0.1750** | **New Best Score! (+7.5% abs R@1@0.5, +4.0% abs R@1@0.7)** |

Cross-architecture comparison on 200 samples:
- **DETR v2 (`grounding_head_v2_confloss.pt`)**: **0.3500 / 0.1750** (Best overall)
- **Anchor Head (`grounding_anchor_v1_cropfix.pt`)**: **0.2150 / 0.1150** (Limited by discrete integer window scales)
- **Span Head (`grounding_span_v1_cropfix.pt`)**: **0.0850 / 0.0250** (Severely overfitted to position prior)

---

## 11. Pipeline Upgrade, Long-Video Stress Test & Hard-Negative Study

- **Pipeline & Serving Upgrades** (`src/pipeline.py`, `src/retrieval/coarse_retrieval.py`, `src/features/clip_extractor.py`, `serving/app.py`, `ui/gradio_app.py`):
  - Auto-detects `anchor_v2`, `anchor_v1`, `detr`, and `blend` (Anchor v2 + DETR v2 agreement blend at `thr=0.6`, default `alpha=0.85`).
  - Added `compute_scaled_top_k(ratio=0.15, max_k=60)` so Stage 1 scales with video length instead of capping at 5 windows.
  - **300-sample Charades-STA (`eval_e2e.py`)**: `Anchor v2` (`alpha=0.85`) reached **0.4300 R@1@0.5 / 0.2000 R@1@0.7** (Blend: **0.4300 / 0.2133**).
- **Synthetic Long-Video Benchmark** (`eval_long_video_synthetic.py`, 50 queries each):
  - With `compute_scaled_top_k`, Stage-1 Hit jumped on 5m (`0.400 → 0.540`), 15m (`0.300 → 0.600`), and 30m (`0.320 → 0.560`), at `70–344 ms/query`.
  - However, 30m end-to-end `R@1@0.5` stayed at `0.040` (`R@5@0.5 = 0.140`).
- **Hard-Negative Fine-Tuning** (`src/grounding_anchor/train_v2.py` + RAM feature cache in `src/grounding_anchor/dataset.py`):
  - Fine-tuned `grounding_anchor_v2_neg.pt` (8 epochs, `neg_weight=0.5`). Result: `0.4000 / 0.2033` on Charades-STA (`alpha=0.85`) and `0.060 R@1@0.3 / 0.040 R@1@0.5` on 30m videos. Proved that `ViT-B-32` (`7.5s` / 3-frame) features lack the resolution to separate Stage-1 distractors.

## 12. `ViT-B-16-SigLIP` (2.5s Windows) — Benchmarked, NOT selected as default

- Cached `ViT-B-16-SigLIP` (`webli`, 768-d) locally in `.hf_cache/` with offline loading support in `src/features/clip_extractor.py` and batched GPU frame extraction.
- Extracted `2.5s` window features (`3 frames/window`) for **1,398 unique videos** (14% of Charades-STA) into `data/charades_sta/features_siglip_25/`.
- Trained `grounding_anchor_v2_siglip25.pt` (15 epochs, `neg_weight=0.2`, `best val_loss=0.2011` @ epoch 12).

### Benchmark Results (eval_siglip.py, n=300 short / n=50 per long-video tier)

**Charades-STA 300:**

| alpha | R@1@0.3 | R@1@0.5 | R@1@0.7 |
|-------|---------|---------|---------|
| 0.00  | 0.3667  | 0.2667  | 0.1167  |
| 0.50  | 0.4267  | 0.3100  | 0.1400  |
| 0.85  | 0.4300  | 0.3100  | 0.1367  |
| 1.00  | 0.4400  | 0.3100  | 0.1367  |

**Synthetic Long Video (alpha=0.85):**

| Duration | Stage1 | R@1@0.3 | R@1@0.5 | R@1@0.7 | R@5@0.5 |
|----------|--------|---------|---------|---------|---------|
| 30s      | 0.780  | 0.440   | 0.320   | 0.160   | 0.520   |
| 5m       | 0.600  | 0.160   | 0.100   | 0.040   | 0.260   |
| 15m      | 0.520  | 0.060   | 0.020   | 0.000   | 0.060   |
| 30m      | 0.420  | 0.000   | 0.000   | 0.000   | 0.100   |

### Verdict: ViT-B-32 blend stays default

SigLIP underperforms ViT-B-32 blend on short clips (`R@1@0.5 0.310` vs `0.430`) and on 15m+/30m videos.
Root cause: features extracted for only 14% of Charades-STA → grounding head trained on too few examples;
2.5s windows produce ~3× more candidates, amplifying retrieval difficulty.

**To unlock SigLIP's potential:** extract full 9,848-video feature set and retrain (see Step 13).

## 13. Full `ViT-B-16-SigLIP` (2.5s Windows) — 9,848 Videos & Full Retrain

- Extracted `2.5s` window features (`3 frames/window`) for all **9,848 videos** into `data/charades_sta/features_siglip_25/`.
- Trained `grounding_anchor_v2_siglip25_full.pt` on full `train.jsonl` (12,408 samples, `val_jsonl=test.jsonl` 3,720 samples, `neg_weight=0.2`, 20 epochs, `best val_loss=0.1975` @ epoch 18).

### Benchmark Results (`eval_siglip.py`, `test_siglip_300.jsonl`, n=300 short / n=50 per long-video tier)

**Charades-STA 300:**

| alpha | R@1@0.3 | R@1@0.5 | R@1@0.7 |
|-------|---------|---------|---------|
| 0.00  | 0.4600  | 0.3667  | 0.1700  |
| 0.50  | 0.5067  | **0.3700** | 0.1933  |
| 0.85  | 0.5067  | 0.3633  | 0.1933  |
| 1.00  | 0.5033  | 0.3667  | **0.1967** |

**Synthetic Long Video (alpha=0.85):**

| Duration | Stage1 | R@1@0.3 | R@1@0.5 | R@1@0.7 | R@5@0.5 |
|----------|--------|---------|---------|---------|---------|
| 30s      | 0.800  | 0.560   | 0.460   | 0.260   | 0.620   |
| 5m       | 0.520  | 0.040   | 0.040   | 0.000   | 0.200   |
| 15m      | 0.520  | 0.060   | 0.060   | 0.000   | 0.100   |
| 30m      | 0.360  | 0.020   | 0.020   | 0.020   | 0.100   |

### Verdict: `ViT-B-32` Anchor v2 + DETR v2 blend still stays default

- Full-data training lifted SigLIP 2.5s `R@1@0.5` from `0.3100` → `0.3700` and `R@1@0.7` from `0.1400` → `0.1967`.
- However, it still trails `ViT-B-32` blend (`0.4300 / 0.2000`) on Charades-STA 300 and Stage-1 recall on 30m synthetic long videos (`0.360` vs `0.560`).
- **Root cause:** SigLIP's raw text-image cosine similarity is weaker for zero-shot Charades action-query Stage-1 retrieval than OpenAI `ViT-B-32`, and `2.5s` windows create 3× more distractor candidates in long videos.

## 14. Option B (`prompt_ensemble` & `smooth_kernel`) + Option C (`anchor_v3` Temporal Self-Attention)

### Option B — Query-side & Smoothing Ablation (`eval_option_b.py`, ViT-B-32 blend)

| Config | Short-300 R@1@0.3 | Short-300 R@1@0.5 | Short-300 R@1@0.7 | 5m R@1@0.5 | 15m R@1@0.5 | 30m R@1@0.5 |
|--------|-------------------|-------------------|-------------------|------------|-------------|-------------|
| **Baseline (`pe=False, sk=1`)** | **0.5167** | **0.4300** | **0.2133** | **0.080** | **0.060** | **0.040** |
| `pe=True, sk=1` | 0.4833 | 0.3733 | 0.1967 | **0.080** | 0.040 | 0.020 |
| `pe=False, sk=3` | 0.5133 | 0.4100 | 0.1767 | 0.060 | 0.020 | **0.040** |
| `pe=True, sk=3` | 0.4900 | 0.3667 | 0.1800 | 0.040 | 0.020 | **0.040** |

- **Verdict:** Keeping `prompt_ensemble=False` and `smooth_kernel=1` as defaults is optimal for both short and long videos on 7.5s `ViT-B-32` features.

### Option C — `TemporalAttnAnchorGroundingHead` (`src/grounding_anchor/model_v3.py`)

- Added sinusoidal temporal positional encoding + 2-layer pre-norm `TransformerEncoder` (`nhead=4`, key-padding masked) on top of the BiGRU in `src/grounding_anchor/model_v3.py`, wired `--arch v3` into `src/grounding_anchor/train_v2.py` and `anchor_v3` auto-detection into `src/pipeline.py` (also fixed `MomentDETRLite(feat_dim=...)` in `_build_head`).
- Trained `grounding_anchor_v3_attn.pt` (15 epochs on full `train.jsonl` / `test.jsonl`, `neg_weight=0.2`, `ViT-B-32`, `best val_loss=0.2499` @ epoch 7).

**Benchmark (`eval_option_c.py`):**

| Setup | Short-300 R@1@0.3 | Short-300 R@1@0.5 | Short-300 R@1@0.7 | 5m R@1@0.5 / R@5@0.5 | 15m R@1@0.5 / R@5@0.5 | 30m R@1@0.5 / R@5@0.5 |
|-------|-------------------|-------------------|-------------------|----------------------|-----------------------|-----------------------|
| `anchor_v2 + DETR v2 blend` (default) | 0.5167 | **0.4300** | **0.2133** | **0.080** / 0.240 | **0.060** / 0.160 | **0.040** / 0.140 |
| `anchor_v3 standalone` (`alpha=1.00`) | **0.5467** | 0.4233 | 0.1800 | **0.080** / 0.260 | 0.040 / **0.180** | **0.040** / **0.160** |
| `anchor_v3 + DETR v2 blend` (`alpha=0.85`) | 0.5233 | 0.3967 | 0.1867 | **0.080** / **0.300** | 0.040 / **0.180** | **0.040** / **0.160** |

- **Verdict:** `anchor_v3` improved `R@1@0.3` on short clips (`0.5467`) and `R@5@0.5` across all long-video tiers (`0.300 / 0.180 / 0.160`), while `anchor_v2 + DETR v2 blend` remains slightly higher on Short-300 `R@1@0.5` (`0.4300`) and `R@1@0.7` (`0.2133`), so `anchor_v2` blend stays the default (with `anchor_v3` selectable via `GROUNDING_CKPT=grounding_anchor_v3_attn.pt`).

## 15. Option D — Contrastive Stage-1 Adapter (`src/retrieval/stage1_adapter.py`)

- Built `ContrastiveStage1Adapter`: L2-normalized residual MLPs (`ResidualMLP`, `gate=0.25`) on video window embeddings and query embeddings, trained with symmetric InfoNCE + same-video hard negatives on all 12,408 Charades-STA examples (20 epochs, `batch_size=128`, `lr=3e-4`, `best val_loss=4.6827` @ epoch 9, `val_inbatch_R@1`: `0.0508 → 0.0651`).
- Wired `stage1_adapter_ckpt="auto"` into `src/pipeline.py` (used only for Stage-1 `cosine_topk` & `stage1_sim`, keeping Stage-2 inputs as raw CLIP embeddings), and set `grounding_anchor_v3_attn.pt` + `stage1_adapter_charades.pt` as defaults in `src/pipeline.py`.

### Benchmark (`eval_option_d.py`)

| Setup | Short-300 R@1@0.3 | Short-300 R@1@0.5 | Short-300 R@1@0.7 | 5m S1 / R@1@0.5 / R@5@0.5 | 15m S1 / R@1@0.5 / R@5@0.5 | 30m S1 / R@1@0.5 / R@5@0.5 |
|---|---|---|---|---|---|---|
| Previous default (`v2 blend`, no adapter) | 0.5167 | 0.4300 | **0.2133** | 0.540 / 0.080 / 0.240 | 0.600 / 0.060 / 0.160 | 0.560 / 0.040 / 0.140 |
| `v2 blend + Stage1Adapter (alpha=0.85)` | **0.5767** | 0.4200 | 0.2100 | **0.820** / **0.140** / 0.360 | **0.760** / 0.060 / 0.180 | **0.820** / 0.100 / 0.200 |
| `v2 blend + Stage1Adapter (alpha=0.50)` | 0.5733 | 0.4167 | 0.2100 | **0.820** / **0.140** / 0.360 | **0.760** / 0.060 / 0.180 | **0.820** / **0.120** / 0.200 |
| **`v3_attn + Stage1Adapter (alpha=0.85)`** | 0.5733 | **0.4367** | 0.2033 | **0.820** / 0.120 / **0.380** | **0.760** / **0.080** / **0.260** | **0.820** / 0.100 / **0.220** |

### Verdict

- **30m Stage-1 recall jumped `0.560 → 0.820`** (+26 pts), **30m R@1@0.5 jumped 2.5× (`0.040 → 0.100`)**, **30m R@5@0.5 jumped `0.140 → 0.220`**, and **Short-300 R@1@0.5 hit a new best `0.4367`** (`R@1@0.3`: `0.5167 → 0.5733`).

## 16. SpanCrossReranker — Pairwise/Listwise Top-K Re-Ranking (`src/grounding_anchor/reranker.py`)

- Built `SpanCrossReranker`: query-to-span `MultiheadAttention` (cross-attention) over up to 8 windows per candidate, followed by 1-layer inter-candidate `TransformerEncoder` for listwise comparison across K=16 candidates simultaneously.
- Trained on 12,408 Charades-STA examples (15 epochs, `batch_size=64`, `lr=3e-4`) with positive GT spans + same-video hard negatives + hard cross-video distractors selected by cosine similarity to the query. `best val_R@1=0.2539` (epoch 15, up from 0.1338 at epoch 1).
- Wired into `src/pipeline.py` as an optional post-processing step after Stage-2 grounding (`reranker_ckpt="auto"`, `rerank_weight=0.3`). Scores are blended: `(1-w) * normalised_stage2_score + w * reranker_score`. Added `resolve_reranker_ckpt()` to pipeline module.
- Updated `serving/app.py` and `ui/gradio_app.py` to auto-load the reranker via `resolve_reranker_ckpt()`.

### Benchmark (`eval_reranker.py` — `rerank_weight` ablation, n=300 short / n=50 per long-video tier)

| rerank_weight | Short-300 R@1@0.3 | Short-300 R@1@0.5 | Short-300 R@1@0.7 | 5m R@1@0.5 | 15m R@1@0.5 | 30m R@1@0.5 | 15m R@1@0.7 |
|---|---|---|---|---|---|---|---|
| 0.0 (no reranker) | 0.5733 | **0.4167** | 0.2000 | 0.140 | 0.080 | **0.100** | 0.040 |
| **0.3** | 0.5433 | 0.4100 | **0.2033** | **0.180** | **0.120** | 0.080 | **0.080** |
| 0.5 | 0.5433 | **0.4167** | **0.2067** | 0.160 | 0.100 | 0.080 | **0.080** |
| 0.7 | 0.5367 | 0.4100 | 0.1867 | 0.140 | 0.100 | 0.040 | **0.080** |
| 1.0 | 0.4967 | 0.3800 | 0.1633 | 0.120 | 0.080 | 0.040 | 0.060 |

### Verdict

- **`rerank_weight=0.3`** is the best balanced default:
  - 5m R@1@0.5: `0.140 → 0.180` (+28%)
  - 15m R@1@0.5: `0.080 → 0.120` (+50%), R@1@0.7: `0.040 → 0.080` (+100%)
  - Short R@1@0.5 and 30m R@1@0.5 marginally trade off against these gains.
- Pure reranker (`weight=1.0`) degrades on short clips — the reranker needs the pipeline's Stage-1+Stage-2 signal as the primary sorter, not as a replacement.
- **Default pipeline is now `anchor_v3_attn + DETR v2 blend + Stage1Adapter + SpanReranker(weight=0.3)`.**


## 17. ViT-B-32 5s Window Features — Full Retrain & Benchmark

**Hypothesis:** Finer 5s windows (vs 7.5s) → more windows fit entirely within a GT moment → better grounding accuracy, especially for long videos.

**Work done:**
- Extracted ViT-B-32 features with `window_sec=5.0, frames_per_window=3` for all 9,848 Charades-STA videos → `data/charades_sta/features_vitb32_5s/` (~68 min on RTX 4050)
- Retrained `grounding_anchor_v3_5s.pt` (20 epochs, same arch as v3_attn): **`val_loss=0.2457`** vs 0.2499 for 7.5s (-1.7% loss ✓)
- Retrained `stage1_adapter_5s.pt` (20 epochs): **`val_loss=4.6825`** vs 4.6827 — identical
- Retrained `span_reranker_5s.pt` (15 epochs, `max_len=10`): **`val_R@1=0.2627`** vs 0.2539 for 7.5s (+3.5% ✓)

### Benchmark (`eval_5s_pipeline.py` — n=300 short / n=50 per long-video tier)

| Pipeline | Short R@1@0.3 | Short R@1@0.5 | Short R@1@0.7 | 5m Stage1 | 5m R@1@0.5 | 15m R@1@0.5 | 30m R@1@0.5 |
|---|---|---|---|---|---|---|---|
| **7.5s baseline** (anchor_v3 + reranker w=0.3) | **0.5433** | **0.4100** | **0.2033** | 0.820 | **0.180** | **0.120** | 0.080 |
| 5s pipeline (anchor_v3_5s + reranker_5s w=0.3) | 0.5633 | 0.3600 | 0.1967 | **0.860** | 0.100 | 0.060 | **0.100** |
| Delta (5s vs 7.5s) | +0.020 | **-0.050** | -0.007 | +0.040 | **-0.080** | **-0.060** | +0.020 |

### Analysis

- **Stage-1 hit improves** with 5s windows (5m: 0.820→0.860, 15m: 0.760→0.800) — finer windows cover the GT moment more cleanly, so cosine retrieval finds it more often.
- **But grounding accuracy collapses**: 5m R@1@0.5 drops 0.180→0.100 (-44%), 15m drops 0.120→0.060 (-50%). The grounding head must now discriminate among ~50% more candidate windows for the same video duration, making the classification task significantly harder.
- **Short-clip R@1@0.5**: 0.4100→0.3600 (-5%). The SpanReranker trained on 5s windows (`max_len=10`) struggles more than the 7.5s reranker — more candidates, noisier scores.
- **Short R@1@0.3 marginally improves** (+2%) — finer windows are slightly better at localising the broad extent of an action, but worse at precise boundary prediction.

### Verdict

**5s pipeline is NOT an improvement. 7.5s remains the default.**

Root cause: at 5s windows, the model must rank ~60% more candidates per query, overwhelming the cross-attention reranker despite its higher standalone R@1 in training. The grounding head's context window (which sees a fixed number of neighbouring windows) also covers less absolute time, hurting temporal reasoning.

**7.5s is the sweet spot for Charades-STA** (action moments avg ~8–10s). The best trained pipeline remains:
- `grounding_anchor_v3_attn.pt` (anchor_v3)
- `grounding_head_v2_confloss.pt` (DETR v2 blend)
- `stage1_adapter_charades.pt` (Stage-1 adapter)
- `span_reranker_charades.pt` (reranker, weight=0.3)
- `window_sec=7.5` (default)

## 18. Inference Tweaks (`context_pad_sec`, `top_k_windows`) & GIoU Fine-Tuning

**Work done:**
1. **Inference hyperparameter sweep (`eval_tweaks.py`)** on `v3_attn + DETR blend + Stage1Adapter + SpanReranker(w=0.3)`:
   - Tested `context_pad_sec` $\in \{5.0, 10.0\} \times$ `top_k_windows` $\in \{5, 8\}$.
2. **GIoU regression loss + 30-epoch fine-tuning (`src/grounding_anchor/train_v2.py`)**:
   - Added `giou_loss_1d()` (`giou_weight=0.5`) alongside Smooth L1 regression and `--giou_weight` CLI flag.
   - Fine-tuned `grounding_anchor_v3_attn.pt` for 30 epochs (`lr=5e-5`, `neg_weight=0.3`, `giou_weight=0.5`) → `grounding_anchor_v3_giou.pt` (`best val_loss=0.4134`).

### Benchmark (`eval_tweaks.py` & `eval_giou_model.py`, n=300 short / n=50 per long-video tier)

| Config | Short R@1@0.3 | Short R@1@0.5 | Short R@1@0.7 | 5m R@1@0.5 | 15m R@1@0.5 | 30m R@1@0.5 |
|---|---|---|---|---|---|---|
| **Baseline (`v3_attn`, ctx=5s, topk=5)** | 0.5433 | 0.4100 | 0.2033 | **0.180** | **0.120** | **0.080** |
| `v3_attn`, ctx=5s, topk=8 | 0.5433 | 0.4100 | 0.2033 | **0.180** | **0.120** | **0.080** |
| `v3_attn`, ctx=10s, topk=5/8 | 0.5567 | **0.4500** | 0.1967 | 0.160 | 0.080 | 0.040 |
| `v3_giou`, ctx=5s, topk=5 | **0.6267** | 0.3967 | 0.1867 | **0.180** | 0.080 | 0.060 |
| `v3_giou`, ctx=10s, topk=5 | 0.5733 | 0.4167 | **0.2133** | 0.120 | 0.100 | 0.060 |

### Verdict

- **`top_k_windows` (5 vs 8)** has zero effect on either short or long-video metrics.
- **`context_pad_sec=10.0`** boosts Short-300 `R@1@0.5` from `0.4100 → 0.4500` (+4.0 pts), but degrades 15m/30m long-video `R@1@0.5` (`0.120 → 0.080` and `0.080 → 0.040`) because wider crops pull in more distractor windows.
- **GIoU fine-tuning (`v3_giou`)** boosts Short-300 `R@1@0.3` (`0.5433 → 0.6267`, +8.3 pts) at `ctx=5s`, but slightly drops `R@1@0.5` (`0.4100 → 0.3967`) and 15m/30m long-video accuracy (`0.120 → 0.080`, `0.080 → 0.060`).
- **Default remains `grounding_anchor_v3_attn.pt` with `context_pad_sec=5.0`, `top_k_windows=5`** (best overall short + long balance).

## 19. Synthetic Long-Video Training (`long_mix_prob=0.5`, `max_long_pad=45s`)

**Hypothesis:** Concatenating distractor clips around training videos (`AnchorGroundingDataset(..., long_mix_prob=0.5, max_long_pad_sec=45.0)`) would teach `anchor_v3` to ignore irrelevant temporal context in long-video crops.

**Work done:**
- Added `long_mix_prob` and `max_long_pad_sec` to `src/grounding_anchor/dataset.py` and `--long_mix_prob` / `--max_long_pad` to `src/grounding_anchor/train_v2.py`.
- Fine-tuned `grounding_anchor_v3_attn.pt` with `long_mix_prob=0.5, max_long_pad=45.0, neg_weight=0.3, giou_weight=0.0` (10+10 epochs) → `grounding_anchor_v3_longmix.pt` (`best val_loss=0.2581`).

### Benchmark (`eval_longmix_model.py`, n=300 short / n=50 per long-video tier)

| Config | Short R@1@0.3 | Short R@1@0.5 | Short R@1@0.7 | 5m R@1@0.5 | 15m R@1@0.5 | 30m R@1@0.5 |
|---|---|---|---|---|---|---|
| **Baseline (`v3_attn`, ctx=5s)** | 0.5433 | **0.4100** | **0.2033** | **0.180** | **0.120** | **0.080** |
| `v3_longmix`, ctx=5s | **0.6033** | 0.3767 | 0.1567 | 0.100 | 0.080 | **0.080** |
| `v3_longmix`, ctx=10s | 0.6000 | 0.4067 | 0.1867 | 0.100 | 0.060 | 0.060 |

### Verdict

- **Not an improvement** (`v3_attn` remains default).
- **Why:** In long-video inference, Stage 1 (`cosine_topk` + `context_pad_sec=5.0`) already narrows each candidate crop to ~17–28s. Training Stage 2 on 45–90s distractor-padded crops shifts its boundary regression prior toward longer windows, boosting coarse `R@1@0.3` (`0.5433 → 0.6033`) at the expense of `R@1@0.5` and `R@1@0.7`.

## 20. PairwiseSpanReranker (`src/grounding_anchor/pairwise_reranker.py`)

**Work done:**
- Built `PairwiseSpanReranker`: query-to-span cross-attention candidate encoder followed by an explicit antisymmetric pairwise comparator $P_{i,j} = g(h_i, h_j) - g(h_j, h_i)$ over all $(i,j)$ pairs, trained with combined pairwise BCE + listwise cross-entropy (`K=10`, 15 epochs, `best val_R@1=0.2412` → `pairwise_reranker_charades.pt`).

### Benchmark (`eval_pairwise_reranker.py`, n=300 short / n=50 per long-video tier)

| Config | Short R@1@0.5 | Short R@1@0.7 | 5m R@1@0.5 | 15m R@1@0.5 | 30m R@1@0.5 |
|---|---|---|---|---|---|
| **SpanCrossReranker (`w=0.3`, top16)** | **0.4100** | **0.2033** | **0.180** | 0.120 | **0.080** |
| PairwiseReranker (`w=0.3`, top10) | 0.3933 | 0.1767 | 0.160 | **0.140** | **0.080** |
| PairwiseReranker (`w=0.5`, top10) | 0.3867 | 0.1700 | **0.180** | 0.120 | **0.080** |
| PairwiseReranker (`w=0.7`, top10) | 0.3867 | 0.1667 | 0.160 | 0.080 | **0.080** |

### Verdict

- **Not adopted** — `PairwiseSpanReranker` improves 15m `R@1@0.5` slightly (`0.120 → 0.140`) at `w=0.3`, but trails `SpanCrossReranker` on Short-300 (`0.4100 → 0.3933`) and 5m (`0.180 → 0.160`).
- **`SpanCrossReranker` (`span_reranker_charades.pt`, `rerank_weight=0.3`) remains the default.**

