"""Pelican-Unify 2.0 Base: single-request video inference CLI."""
import argparse
from pathlib import Path
import subprocess


def save_video(path, rgb, fps):
    from imageio_ffmpeg import get_ffmpeg_exe

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb.shape[1:3]
    subprocess.run([
        get_ffmpeg_exe(), "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
        "-framerate", str(fps), "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ], input=memoryview(rgb).cast("B"), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["2b", "8b"])
    parser.add_argument("--weights", type=Path, help="Weights root directory (default: weights)")
    parser.add_argument("--dit", type=Path, help="DiT weights directory or .safetensors file (overrides --weights)")
    parser.add_argument("--vlm", type=Path, help="Matched VLM encoder directory (overrides --weights)")
    parser.add_argument("--vae", type=Path, help="Path to Wan2.2_VAE.pth or directory containing it (overrides --weights)")
    parser.add_argument("--image", type=Path, required=True, help="First frame")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompt-file", type=Path, help="UTF-8 text or serialized JSON")
    parser.add_argument("--negative", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampler", choices=["unipc", "euler"], default="unipc")
    parser.add_argument("--attention", choices=["flash2", "sdpa"], default="flash2")
    for name in ("width", "height", "frames", "steps"):
        parser.add_argument("--" + name, type=int)
    for name in ("fps", "guidance", "shift"):
        parser.add_argument("--" + name, type=float)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        parser.error("Choose a new .mp4 output path")
    prompt = args.prompt if args.prompt_file is None else args.prompt_file.read_bytes().decode("utf-8")

    from .pipeline import Pipeline

    root = args.weights if args.weights is not None else (
        None if (args.dit and args.vlm and args.vae) else Path("weights")
    )
    pipe = Pipeline.from_pretrained(
        args.model, root, args.attention, dit=args.dit, vlm=args.vlm, vae=args.vae,
    )
    rgb = pipe.generate(
        prompt, args.image, negative=args.negative, seed=args.seed, width=args.width,
        height=args.height, frames=args.frames, fps=args.fps, steps=args.steps,
        guidance=args.guidance, shift=args.shift, sampler=args.sampler,
    )
    save_video(args.output, rgb, pipe.sampling["fps"] if args.fps is None else args.fps)


if __name__ == "__main__":
    main()
