"""
CLIP feature extraction (frozen backbone) for:
  - video windows -> one pooled embedding per window
  - text query -> one embedding

Usage (single video, in-process):
    from src.features.clip_extractor import ClipEmbedder
    embedder = ClipEmbedder()
    window_embs, windows = embedder.embed_video("my_video.mp4", window_sec=7.5)
    query_emb = embedder.embed_text("find where the dog jumps into the pool")

Usage (batch, precompute + cache to disk):
    python -m src.features.clip_extractor --video_dir data/charades_sta/videos \
        --out_dir data/charades_sta/features --window_sec 5
"""
import argparse
import os
import glob
import numpy as np
import torch
import open_clip
from PIL import Image
from tqdm import tqdm

from src.features.video_utils import chunk_video, Window


class ClipEmbedder:
    def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        local_snap = None
        if model_name == "ViT-B-16-SigLIP":
            snaps = glob.glob(os.path.join(".hf_cache", "hub", "models--timm--ViT-B-16-SigLIP", "snapshots", "*"))
            if snaps:
                local_snap = snaps[0]

        if local_snap and os.path.exists(os.path.join(local_snap, "open_clip_model.safetensors")):
            from open_clip.tokenizer import HFTokenizer
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=os.path.join(local_snap, "open_clip_model.safetensors")
            )
            self.tokenizer = HFTokenizer(local_snap, context_length=64, clean="canonicalize")
        else:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained
            )
            self.tokenizer = open_clip.get_tokenizer(model_name)

        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad = False  # frozen backbone, per project brief
        self._text_cache = {}

    @torch.no_grad()
    def embed_text(self, text: str) -> np.ndarray:
        if text in self._text_cache:
            return self._text_cache[text]
        tokens = self.tokenizer([text]).to(self.device)
        feat = self.model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        arr = feat.cpu().numpy()[0]
        self._text_cache[text] = arr
        return arr

    @torch.no_grad()
    def embed_text_multi(self, text: str, templates=None) -> np.ndarray:
        """Average L2-normalized CLIP text embeddings across prompt templates
        to reduce single-phrasing sensitivity in Stage-1 retrieval."""
        templates = templates or (
            "{query}",
            "a video of {query}",
            "a person {query}",
        )
        cache_key = ("__multi__", text, tuple(templates))
        if cache_key in self._text_cache:
            return self._text_cache[cache_key]
        prompts = [t.format(query=text) for t in templates]
        tokens = self.tokenizer(prompts).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        pooled = feats.mean(dim=0)
        pooled = pooled / pooled.norm()
        arr = pooled.cpu().numpy()
        self._text_cache[cache_key] = arr
        return arr


    @torch.no_grad()
    def embed_frames(self, frames: np.ndarray) -> np.ndarray:
        """frames: (N, H, W, 3) uint8 RGB -> pooled (D,) embedding averaged over N frames."""
        imgs = torch.stack(
            [self.preprocess(Image.fromarray(f)) for f in frames]
        ).to(self.device)
        feats = self.model.encode_image(imgs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        pooled = feats.mean(dim=0)
        pooled = pooled / pooled.norm()
        return pooled.cpu().numpy()

    def embed_video(
        self,
        video_path: str,
        window_sec: float = 7.5,
        frames_per_window: int = 3,
        batch_size: int = 64,
    ):
        """Returns (window_embeddings [num_windows, D], windows: List[Window])."""
        windows = chunk_video(video_path, window_sec, frames_per_window)
        if not windows:
            return np.zeros((0, 512), dtype=np.float32), []

        # Batch all frames across windows for fast GPU extraction
        all_imgs = [self.preprocess(Image.fromarray(f)) for w in windows for f in w.frames]
        feats_list = []
        with torch.no_grad():
            for i in range(0, len(all_imgs), batch_size):
                batch = torch.stack(all_imgs[i : i + batch_size]).to(self.device)
                f = self.model.encode_image(batch)
                f = f / f.norm(dim=-1, keepdim=True)
                feats_list.append(f.cpu())
        all_feats = torch.cat(feats_list, dim=0).view(len(windows), frames_per_window, -1)
        pooled = all_feats.mean(dim=1)
        pooled = pooled / pooled.norm(dim=-1, keepdim=True)
        return pooled.numpy(), windows


def precompute_features(
    video_dir: str,
    out_dir: str,
    window_sec: float,
    frames_per_window: int,
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
):
    os.makedirs(out_dir, exist_ok=True)
    embedder = ClipEmbedder(model_name=model_name, pretrained=pretrained)
    video_paths = sorted(
        glob.glob(os.path.join(video_dir, "*.mp4")) + glob.glob(os.path.join(video_dir, "*.avi"))
    )
    for vp in tqdm(video_paths, desc=f"extracting {model_name} features"):
        vid_id = os.path.splitext(os.path.basename(vp))[0]
        out_path = os.path.join(out_dir, f"{vid_id}.npz")
        if os.path.exists(out_path):
            continue  # cache hit, don't recompute
        embs, windows = embedder.embed_video(vp, window_sec, frames_per_window)
        bounds = np.array([[w.start_sec, w.end_sec] for w in windows])
        np.savez(out_path, embeddings=embs, window_bounds=bounds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--window_sec", type=float, default=7.5)
    ap.add_argument("--frames_per_window", type=int, default=3)
    ap.add_argument("--model_name", default="ViT-B-32")
    ap.add_argument("--pretrained", default="openai")
    args = ap.parse_args()
    precompute_features(
        args.video_dir,
        args.out_dir,
        args.window_sec,
        args.frames_per_window,
        model_name=args.model_name,
        pretrained=args.pretrained,
    )
