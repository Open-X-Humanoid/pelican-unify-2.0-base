"""Shared single-video inference path for the Pelican-Unify 2.0 Base 2B and 8B exports."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .checkpoint import config_for, load_joint, resolve_weight_paths
from .encoders.vae import WanVAE
from .models.layout import canvas_size
from .schedulers.sampling import sample_latents


def prepare_image(image, settings, width, height):
    if (width is None) != (height is None):
        raise ValueError("Provide both width and height or neither")
    if image is None:
        raise ValueError("An input image is required for image-to-video inference")
    with Image.open(image) as src:
        image = src.convert("RGB")
    if width is not None:
        size = canvas_size((width, height), None)
    elif "short_edge" in settings:
        size = canvas_size(image.size, settings["short_edge"])
    else:
        size = settings["width"], settings["height"]
    if "short_edge" in settings:
        image = image.resize(size, Image.Resampling.LANCZOS)
    else:
        image = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
    return image, size


class Pipeline:
    @classmethod
    def from_pretrained(cls, size, root=None, attention="flash2", *, dit=None, vlm=None, vae=None):
        config = config_for(size)
        dit_path, vlm_path, vae_path = resolve_weight_paths(size, root, dit=dit, vlm=vlm, vae=vae)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16-capable CUDA device is required")
        if attention == "flash2":
            from flash_attn import flash_attn_varlen_func  # noqa: F401
        is_8b = config["encoder"] == "qwen3_vl"
        if is_8b:
            from .encoders.qwen3vl import QwenLastFour as Encoder
        else:
            from .encoders.qwen35 import Qwen35 as Encoder
        joint = load_joint(dit_path, config["network"], attention)
        vae_model = WanVAE(vae_path, torch.bfloat16 if is_8b else torch.float32,
                           native_8b=is_8b)
        return cls(size, config["sampling"], joint, Encoder(vlm_path), vae_model)

    def __init__(self, size, sampling, joint, encoder, vae):
        self.size, self.sampling = size, sampling
        self.joint, self.encoder, self.vae = joint, encoder, vae

    @torch.inference_mode()
    def generate(self, prompt, image=None, *, negative="", seed=42, width=None, height=None,
                 frames=None, fps=None, steps=None, guidance=None, shift=None,
                 sampler="unipc", layout=None):
        if not prompt.strip():
            raise ValueError("Missing prompt")
        if image is None or layout is not None:
            raise ValueError("Single-view image-to-video requires an input image and does not accept layout")
        is_8b = self.size == "8b"
        cfg = self.sampling.copy()
        overrides = dict(frames=frames, fps=fps, steps=steps, guidance=guidance, shift=shift)
        cfg.update({k: v for k, v in overrides.items() if v is not None})
        frames = cfg["frames"]
        if frames < 5 or (frames - 1) % 4:
            raise ValueError("Expected 4n + 1 frames, n >= 1")
        image, (w, h) = prepare_image(image, cfg, width, height)
        prompts = [prompt]
        if cfg["guidance"] != 1:
            prompts.append(negative)
        if not is_8b:
            prompts = [p.strip() for p in prompts]
        features = self.encoder.encode_batch(prompts, image)
        device = next(self.joint.parameters()).device
        # The 8B reference projects in FP32 before casting. 2B uses BF16 autocast.
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=not is_8b and device.type == "cuda"):
            conditions = [self.joint.adapter(f) for f in features]
        if device.type == "cuda":
            conditions = [c.bfloat16() for c in conditions]
        shape = (1, 48, 1 + (frames - 1) // 4, h // 16, w // 16)
        initial = torch.randn(shape, device=device, dtype=torch.float32,
                              generator=torch.Generator(device=device).manual_seed(seed))
        first = None
        if image is not None:
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None, :, None].to(device)
            first = self.vae.encode(pixels.float() / 127.5 - 1)
        context = {"cpu_position_cache": {}} if is_8b else {}

        def velocity(z, condition, sigma, fps, *, i2v, layout):
            return self.joint.dit([z], [condition], [sigma], [fps], clean_first=[i2v],
                                  view_layouts=[layout], contexts=[context])[0]

        latent, _ = sample_latents(
            velocity, initial, conditions[0], negative=conditions[1] if len(conditions) > 1 else None,
            fps=cfg["fps"], i2v=image is not None, layout=layout, first=first, cfg=cfg["guidance"],
            steps=cfg["steps"], shift=cfg["shift"], first_policy=cfg["first_policy"],
            sampler=sampler, unipc_backend=cfg["unipc_backend"], seed=seed,
        )
        video = self.vae.decode(latent)
        if video.shape != (1, 3, frames, h, w) or not torch.isfinite(video).all():
            raise ValueError("Invalid decoded video")
        rgb = ((video[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return rgb.permute(1, 2, 3, 0).contiguous().cpu().numpy()
