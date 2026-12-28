"""Local inference exports only. No training repository or remote code required."""
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from .models.mmdit import VideoModel


def config_for(size):
    if size not in ("2b", "8b"):
        raise ValueError("Expected 2b or 8b")
    path = Path(__file__).resolve().parent / "configs" / f"unify_{size}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _has_safetensors(path):
    return (path.is_file() and path.suffix == ".safetensors") or (
        path.is_dir() and any(f.is_file() for f in path.glob("*.safetensors"))
    )


def _has_vlm_config(path):
    return (path / "config.json").is_file()


def _pick_first(candidates, predicate, label):
    for candidate in candidates:
        if predicate(candidate):
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find {label} (checked: {tried})")


def resolve_weight_paths(size, root=None, *, dit=None, vlm=None, vae=None):
    """Resolve DiT, VLM, and VAE paths from a unified root, legacy bundle, or explicit overrides."""
    if size not in ("2b", "8b"):
        raise ValueError("Expected 2b or 8b")
    base = Path(root) if root is not None else None
    layouts = (
        (
            base / "dit" / size,
            base / "vlm" / size,
            (base / "Wan2.2_VAE.pth",),
        ),
        (
            base / "dit",
            base / "vlm",
            (base / "Wan2.2_VAE.pth", base.parent / "Wan2.2_VAE.pth"),
        ),
        (
            base / size / "dit",
            base / size / "vlm",
            (base / "Wan2.2_VAE.pth", base / size / "Wan2.2_VAE.pth"),
        ),
    ) if base is not None else ()

    vae_candidates = None
    if dit is None and vlm is None:
        if base is None:
            raise ValueError("Provide root or explicit dit and vlm paths")
        matched = next(
            (layout for layout in layouts if _has_safetensors(layout[0]) and _has_vlm_config(layout[1])),
            None,
        )
        if matched is None:
            tried = ", ".join(f"({d}, {v})" for d, v, _ in layouts)
            raise FileNotFoundError(f"Could not find matched {size} DiT/VLM layout (checked: {tried})")
        dit_path, vlm_path, vae_candidates = matched
    else:
        if dit is not None:
            dit_path = Path(dit)
            if not _has_safetensors(dit_path):
                raise FileNotFoundError(f"No DiT safetensors at {dit_path}")
        else:
            if base is None:
                raise ValueError("Provide root or explicit dit path")
            dit_path = _pick_first(
                tuple(layout[0] for layout in layouts),
                _has_safetensors,
                f"{size} DiT weights",
            )
            vae_candidates = next(layout[2] for layout in layouts if layout[0] == dit_path)

        if vlm is not None:
            vlm_path = Path(vlm)
            if not _has_vlm_config(vlm_path):
                raise FileNotFoundError(f"No VLM config.json at {vlm_path}")
        else:
            if base is None:
                raise ValueError("Provide root or explicit vlm path")
            vlm_path = _pick_first(
                tuple(layout[1] for layout in layouts),
                _has_vlm_config,
                f"{size} VLM encoder",
            )
            if vae_candidates is None:
                vae_candidates = next(layout[2] for layout in layouts if layout[1] == vlm_path)

    if vae is not None:
        vae_path = Path(vae)
        if vae_path.is_dir():
            vae_path = vae_path / "Wan2.2_VAE.pth"
        if not vae_path.is_file():
            raise FileNotFoundError(f"No Wan2.2_VAE.pth at {vae_path}")
    else:
        if base is None:
            raise ValueError("Provide root or explicit vae path")
        if vae_candidates is None:
            vae_candidates = (base / "Wan2.2_VAE.pth", base / size / "Wan2.2_VAE.pth")
        vae_path = _pick_first(vae_candidates, Path.is_file, "Wan2.2_VAE.pth")

    return dit_path, vlm_path, vae_path


def load_joint(path, network, attention, device="cuda"):
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No DiT safetensors in {path}")
    with torch.device("meta"):
        joint = VideoModel.from_config(network, attention)
    state = {}
    for file in files:
        shard = load_file(str(file), device="cpu")
        overlap = state.keys() & shard.keys()
        if overlap:
            raise ValueError(f"Duplicate parameter in {file.name}: {min(overlap)}")
        state.update(shard)
    joint.load_state_dict(state, strict=True, assign=True)
    # Blocks run in BF16. The adapter, time embedding and I/O stay FP32.
    for name, value in joint.named_parameters():
        if not name.startswith("dit.blocks.") and value.dtype != torch.float32:
            raise ValueError(f"Expected FP32 boundary parameter: {name}")
    joint.dit.blocks.bfloat16()
    return joint.eval().requires_grad_(False).to(device)
