"""
End-to-end: video + text query -> ranked timestamp predictions.
This is the "meet at the candidate windows interface" point between the
two halves of the project (retrieval/embedding owner vs grounding/serving owner).
"""
from dataclasses import dataclass
import os
from typing import List, Optional, Tuple
import numpy as np
import torch

from src.features.clip_extractor import ClipEmbedder
from src.retrieval.coarse_retrieval import (
    Candidate,
    compute_scaled_top_k,
    cosine_topk,
    merge_adjacent_candidates,
)
from src.retrieval.stage1_adapter import ContrastiveStage1Adapter
from src.grounding.model import MomentDETRLite
from src.grounding_anchor.model import AnchorGroundingHead
from src.grounding_anchor.model_v2 import EnhancedAnchorGroundingHead
from src.grounding_anchor.model_v3 import TemporalAttnAnchorGroundingHead
from src.grounding_anchor.reranker import SpanCrossReranker, slice_span_embeddings
from src.grounding_anchor.pairwise_reranker import PairwiseSpanReranker


@dataclass
class MomentPrediction:
    start_sec: float
    end_sec: float
    confidence: float


def _iou_1d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def _infer_model_type(state_dict: dict) -> str:
    keys = state_dict.keys()
    if any(k.startswith("temporal_attn.") for k in keys):
        return "anchor_v3"
    if any(k.startswith("temporal_context.") for k in keys):
        return "anchor_v2"
    if any(k.startswith("score_head.") for k in keys):
        return "anchor_v1"
    return "detr"


def _build_head(head_type: str, device: str, clip_dim: int = 512):
    if head_type == "anchor_v3":
        return TemporalAttnAnchorGroundingHead(clip_dim=clip_dim).to(device), TemporalAttnAnchorGroundingHead.to_timestamps
    if head_type == "anchor_v2":
        return EnhancedAnchorGroundingHead(clip_dim=clip_dim).to(device), EnhancedAnchorGroundingHead.to_timestamps
    if head_type == "anchor_v1":
        return AnchorGroundingHead(clip_dim=clip_dim).to(device), AnchorGroundingHead.to_timestamps
    if head_type == "detr":
        return MomentDETRLite(feat_dim=clip_dim).to(device), MomentDETRLite.to_timestamps
    raise ValueError(f"Unsupported head_type: {head_type}")


def resolve_default_checkpoints() -> Tuple[Optional[str], Optional[str]]:
    """Return (primary_ckpt, detr_ckpt) using env vars or best local checkpoints."""
    primary = os.environ.get("GROUNDING_CKPT")
    if not primary:
        for cand in (
            "grounding_anchor_v3_attn.pt",
            os.path.join("checkpoints", "grounding_anchor_v3_attn_best.pt"),
            "grounding_anchor_v2_charades.pt",
            os.path.join("checkpoints", "grounding_anchor_v2_charades_best.pt"),
            "grounding_head_v2_confloss.pt",
        ):
            if os.path.exists(cand):
                primary = cand
                break

    detr_ckpt = os.environ.get("DETR_CKPT")
    if not detr_ckpt and primary and "anchor" in primary:
        for cand in (
            "grounding_head_v2_confloss.pt",
            os.path.join("checkpoints", "grounding_head_v2_confloss_best.pt"),
        ):
            if os.path.exists(cand):
                detr_ckpt = cand
                break
    return primary, detr_ckpt


def resolve_reranker_ckpt() -> Optional[str]:
    """Auto-detect span reranker checkpoint."""
    ckpt = os.environ.get("RERANKER_CKPT")
    if ckpt:
        return ckpt
    for cand in (
        "span_reranker_charades.pt",
        os.path.join("checkpoints", "span_reranker_charades_best.pt"),
    ):
        if os.path.exists(cand):
            return cand
    return None


class MomentRetrievalPipeline:
    def __init__(
        self,
        grounding_ckpt: Optional[str] = None,
        model_type: str = "auto",
        detr_ckpt: Optional[str] = None,
        window_sec: float = 7.5,
        top_k_windows: int = 5,
        context_pad_sec: float = 5.0,
        smooth_kernel: int = 1,
        scale_top_k: bool = True,
        prompt_ensemble: bool = False,
        agreement_threshold: float = 0.6,
        default_alpha: Optional[float] = None,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "openai",
        stage1_adapter_ckpt: Optional[str] = "auto",
        reranker_ckpt: Optional[str] = "auto",
        rerank_top_k: int = 16,
        rerank_weight: float = 0.3,
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder = ClipEmbedder(
            model_name=clip_model_name, pretrained=clip_pretrained, device=self.device
        )
        self.window_sec = window_sec
        self.top_k_windows = top_k_windows
        self.context_pad_sec = context_pad_sec
        self.smooth_kernel = smooth_kernel
        self.scale_top_k = scale_top_k
        self.prompt_ensemble = prompt_ensemble
        self.agreement_threshold = agreement_threshold

        self.detr_grounder = None
        self.detr_to_timestamps = None

        sd = None
        clip_dim = 512
        if grounding_ckpt:
            sd = torch.load(grounding_ckpt, map_location=self.device)
        if sd is not None:
            if "feat_proj.weight" in sd:
                clip_dim = int(sd["feat_proj.weight"].shape[1])
            elif "input_proj.weight" in sd:
                clip_dim = int(sd["input_proj.weight"].shape[1])

        if model_type == "auto":
            if grounding_ckpt and detr_ckpt:
                model_type = "blend"
            elif sd is not None:
                model_type = _infer_model_type(sd)
            else:
                model_type = "anchor_v2"

        self.model_type = model_type
        if model_type == "blend":
            primary_type = _infer_model_type(sd) if sd is not None else "anchor_v2"
        else:
            primary_type = model_type
        self.grounder, self._to_timestamps = _build_head(primary_type, self.device, clip_dim=clip_dim)
        if sd is not None:
            self.grounder.load_state_dict(sd)
        self.grounder.eval()

        if model_type == "blend" and detr_ckpt:
            detr_sd = torch.load(detr_ckpt, map_location=self.device)
            detr_dim = int(detr_sd["input_proj.weight"].shape[1]) if "input_proj.weight" in detr_sd else 512
            self.detr_grounder, self.detr_to_timestamps = _build_head("detr", self.device, clip_dim=detr_dim)
            self.detr_grounder.load_state_dict(detr_sd)
            self.detr_grounder.eval()

        if default_alpha is not None:
            self.default_alpha = default_alpha
        elif self.model_type in ("anchor_v2", "anchor_v3", "blend"):
            self.default_alpha = 0.85
        else:
            self.default_alpha = 0.5

        self.stage1_adapter = None
        resolved_adapter = stage1_adapter_ckpt
        if resolved_adapter == "auto":
            resolved_adapter = os.environ.get("STAGE1_ADAPTER_CKPT")
            if not resolved_adapter and clip_dim == 512 and clip_model_name == "ViT-B-32":
                for cand in (
                    "stage1_adapter_charades.pt",
                    os.path.join("checkpoints", "stage1_adapter_charades_best.pt"),
                ):
                    if os.path.exists(cand):
                        resolved_adapter = cand
                        break
        if resolved_adapter:
            a_sd = torch.load(resolved_adapter, map_location=self.device)
            a_dim = int(a_sd["video_adapter.net.0.weight"].shape[1])
            self.stage1_adapter = ContrastiveStage1Adapter(dim=a_dim, hidden_dim=a_dim).to(self.device)
            self.stage1_adapter.load_state_dict(a_sd)
            self.stage1_adapter.eval()

        self.rerank_top_k = rerank_top_k
        self.rerank_weight = rerank_weight
        self.reranker = None
        if reranker_ckpt:
            resolved_rr = reranker_ckpt
            if resolved_rr == "auto":
                resolved_rr = resolve_reranker_ckpt()
            if resolved_rr:
                r_sd = torch.load(resolved_rr, map_location=self.device)
                r_dim = int(r_sd["feat_proj.weight"].shape[1])
                if any(k.startswith("pair_cmp.") for k in r_sd.keys()):
                    self.reranker = PairwiseSpanReranker(clip_dim=r_dim).to(self.device)
                else:
                    self.reranker = SpanCrossReranker(clip_dim=r_dim).to(self.device)
                self.reranker.load_state_dict(r_sd)
                self.reranker.eval()

    @staticmethod
    def _predict_single(
        model,
        to_timestamps_fn,
        local_feats: torch.Tensor,
        q_feat: torch.Tensor,
        local_bounds: np.ndarray,
    ) -> Tuple[float, float, float]:
        centers, widths, logits = model(local_feats, q_feat)
        probs = torch.sigmoid(logits)[0]
        best_i = int(probs.argmax())
        start_sec, end_sec = to_timestamps_fn(
            centers[0, best_i].item(),
            widths[0, best_i].item(),
            float(local_bounds[0, 0]),
            float(local_bounds[-1, 1]),
        )
        return start_sec, end_sec, float(probs[best_i])

    def run(
        self,
        video_path: str,
        query: str,
        use_grounding: bool = True,
        fusion_alpha: Optional[float] = None,
    ) -> List[MomentPrediction]:
        alpha = self.default_alpha if fusion_alpha is None else fusion_alpha

        # --- Stage 1: coarse retrieval ---
        if video_path.endswith(".npz"):
            data = np.load(video_path)
            window_embs = data["embeddings"]
            bounds = data["window_bounds"]
        else:
            window_embs, windows = self.embedder.embed_video(video_path, self.window_sec)
            bounds = np.array([[w.start_sec, w.end_sec] for w in windows])

        if self.prompt_ensemble:
            query_emb = self.embedder.embed_text_multi(query)
        else:
            query_emb = self.embedder.embed_text(query)

        if self.scale_top_k:
            effective_k = compute_scaled_top_k(len(bounds), base_k=self.top_k_windows)
        else:
            effective_k = min(self.top_k_windows, max(1, len(bounds) // 2))

        if self.stage1_adapter is not None:
            with torch.no_grad():
                v_t = torch.from_numpy(window_embs).float().to(self.device)
                q_t = torch.from_numpy(query_emb).float().unsqueeze(0).to(self.device)
                s1_window_embs = self.stage1_adapter.encode_video(v_t).cpu().numpy()
                s1_query_emb = self.stage1_adapter.encode_text(q_t).squeeze(0).cpu().numpy()
        else:
            s1_window_embs = window_embs
            s1_query_emb = query_emb

        candidates: List[Candidate] = cosine_topk(
            s1_window_embs,
            s1_query_emb,
            bounds,
            top_k=effective_k,
            smooth_kernel=self.smooth_kernel,
        )

        if not use_grounding:
            return [MomentPrediction(c.start_sec, c.end_sec, c.score) for c in candidates]

        # --- Stage 2: fine-grained grounding on top candidates only ---
        video_end = float(bounds[-1, 1]) if len(bounds) > 0 else 0.0
        merged = merge_adjacent_candidates(candidates)
        predictions = []
        for cand in merged:
            ctx_start = max(0.0, cand.start_sec - self.context_pad_sec)
            ctx_end = cand.end_sec + self.context_pad_sec

            mask = (bounds[:, 0] >= ctx_start) & (bounds[:, 1] <= ctx_end)
            local_feats = torch.from_numpy(window_embs[mask]).float().unsqueeze(0).to(self.device)
            if local_feats.shape[1] == 0:
                continue
            q_feat = torch.from_numpy(query_emb).float().unsqueeze(0).to(self.device)
            local_bounds = bounds[mask]

            with torch.no_grad():
                start_sec, end_sec, stage2_conf = self._predict_single(
                    self.grounder, self._to_timestamps, local_feats, q_feat, local_bounds
                )
                if self.detr_grounder is not None:
                    d_s, d_e, _ = self._predict_single(
                        self.detr_grounder, self.detr_to_timestamps, local_feats, q_feat, local_bounds
                    )
                    if _iou_1d((d_s, d_e), (start_sec, end_sec)) >= self.agreement_threshold:
                        start_sec = 0.5 * (start_sec + d_s)
                        end_sec = 0.5 * (end_sec + d_e)

            start_sec = max(0.0, min(start_sec, video_end))
            end_sec = max(start_sec, min(end_sec, video_end))

            stage1_sim = max(1e-4, cand.score)
            fused_score = (stage1_sim ** alpha) * (stage2_conf ** (1.0 - alpha))
            predictions.append(MomentPrediction(start_sec, end_sec, fused_score))

        predictions.sort(key=lambda p: -p.confidence)

        if self.reranker is not None and len(predictions) > 1:
            top_preds = predictions[: self.rerank_top_k]
            seqs = [
                slice_span_embeddings(window_embs, bounds, p.start_sec, p.end_sec)[:12]
                for p in top_preds
            ]
            K = len(seqs)
            L_max = max(len(s) for s in seqs)
            D = window_embs.shape[1]
            sf_np = np.zeros((1, K, L_max, D), dtype=np.float32)
            sm_np = np.zeros((1, K, L_max), dtype=bool)
            for k, s in enumerate(seqs):
                sf_np[0, k, : len(s)] = s
                sm_np[0, k, : len(s)] = True

            with torch.no_grad():
                logits = self.reranker(
                    torch.from_numpy(sf_np).to(self.device),
                    torch.from_numpy(sm_np).to(self.device),
                    torch.from_numpy(query_emb).float().unsqueeze(0).to(self.device),
                )[0]
                r_probs = torch.softmax(logits, dim=-1).cpu().numpy()

            max_conf = max(1e-6, max(p.confidence for p in top_preds))
            max_prob = max(1e-6, float(r_probs.max()))
            w = self.rerank_weight
            for k, p in enumerate(top_preds):
                p.confidence = (1.0 - w) * (p.confidence / max_conf) + w * (float(r_probs[k]) / max_prob)
            top_preds.sort(key=lambda p: -p.confidence)
            tail = predictions[self.rerank_top_k :]
            if tail:
                min_top = top_preds[-1].confidence
                for p in tail:
                    p.confidence = min(p.confidence, min_top * 0.99)
            predictions = top_preds + tail

        return predictions
