# Pelican-Unify 2.0 Base

**Open-Source Video Foundation Models for Embodied Intelligence** · X-Humanoid

Use the 2B or 8B model to generate a video from a first frame and an instruction using [`inference.py`](inference.py). Both models accept plain text or a structured prompt.

## Updates

We plan to release updated model weights for Pelican-Unify 2.0 Base soon.

## Choose a model

| Model | Input | Matched encoder | Default video | UniPC steps / CFG / shift |
| --- | --- | --- | --- | --- |
| [2B](pelican_unify/configs/unify_2b.yaml) | Image + text | Fine-tuned Qwen3.5-2B | 848 × 480 · 121 frames · 24 fps | 20 / 6 / 12 |
| [8B](pelican_unify/configs/unify_8b.yaml) | Image + text | Fine-tuned Qwen3-VL-8B | 480 px short edge · 161 frames · 20 fps | 40 / 5 / 10 |

The 2B preset center-crops the first frame to fit the output. The 8B preset resizes it, rounding dimensions to multiples of 16.

Both 8B variants use `--model 8b`. The default weights are **8B SFT** (`8b`). For **8B Base** (`8b_base`), specify the matching DiT and VLM paths as shown below.

## Installation

Use Linux, Python 3.10+ and a BF16-capable NVIDIA GPU. Install the CUDA builds of PyTorch and torchvision matching [requirements.txt](requirements.txt) (pass the PyTorch `--extra-index-url` for your CUDA version, e.g. `https://download.pytorch.org/whl/cu128`, so `pip` does not replace your CUDA build with a default wheel).

```bash
git clone https://github.com/Open-X-Humanoid/pelican-unify-2.0-base.git
cd pelican-unify-2.0-base
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
python inference.py --help
```

The examples use PyTorch SDPA. To use the default FlashAttention 2 backend, install a build compatible with your PyTorch and CUDA versions and omit `--attention sdpa`. For the 2B model (`Qwen3.5-2B`), installing `causal-conv1d` and `fla-core` is recommended to enable fast-path linear-attention kernels; without them, the encoder falls back to slower PyTorch kernels.

## Model weights

Weights are loaded locally and are not included in this repository. Download the Pelican-Unify 2.0 Base weights (`dit/` and `vlm/`) into `weights/`, and download the shared 48-channel `Wan2.2_VAE.pth` separately from [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) into `weights/Wan2.2_VAE.pth`:

```text
weights/
├── dit/
│   ├── 2b/          # 2B joint transformer, projection and view adapter (.safetensors)
│   ├── 8b/          # 8B SFT
│   └── 8b_base/     # 8B Base
├── vlm/
│   ├── 2b/          # Matched fine-tuned Qwen3.5-2B encoder, tokenizer and processor
│   ├── 8b/          # Matched Qwen3-VL-8B encoder for 8B SFT
│   └── 8b_base/     # Matched Qwen3-VL-8B encoder for 8B Base
└── Wan2.2_VAE.pth   # Shared 48-channel video codec (from Wan-AI/Wan2.2-TI2V-5B)
```

Use the fine-tuned encoder and DiT from the same export. Put a single checkpoint or one complete set of non-overlapping shards in `dit/<model>/`. Do not mix EMA and non-EMA weights.

- Pass `--weights <dir>` to load from a different weights root (the legacy per-model layout `<dir>/{dit,vlm,Wan2.2_VAE.pth}` is also supported).
- Or pass `--dit`, `--vlm`, and `--vae` individually to point directly to each component's actual path (for example, `--weights /path/to/pelican-unify-2-base --vae /path/to/Wan2.2_VAE.pth`).

## Inference

Run the commands from the repository root. Replace `first.png` with your first frame and choose a new `.mp4` output path for each run.

### 2B · Image to video

```bash
python inference.py --model 2b --image first.png \
  --prompt "Pick up the cube and place it in the tray." \
  --output outputs/2b-i2v.mp4 --attention sdpa
```

### 8B SFT · Image to video

```bash
python inference.py --model 8b --image first.png \
  --prompt "Pick up the cube and place it in the tray." \
  --output outputs/8b-i2v.mp4 --attention sdpa
```

### 8B Base · Image to video

`8b_base` is a weights directory, not a separate `--model` option.

```bash
python inference.py --model 8b --image first.png \
  --dit weights/dit/8b_base --vlm weights/vlm/8b_base \
  --vae weights/Wan2.2_VAE.pth \
  --prompt "Pick up the cube and place it in the tray." \
  --output outputs/8b-base-i2v.mp4 --attention sdpa
```

### Prompts and sampling

- For either model, replace `--prompt "…"` with `--prompt-file examples/task.json` to use the [structured example](examples/task.json). The file is read as UTF-8 text.
- The negative prompt (`--negative`) defaults to an empty string. Both CFG branches receive the same first frame.
- Use `--seed`, `--steps`, `--guidance`, `--shift` and `--sampler` (`unipc` by default; `euler` is also available) to override sampling.
- Set `--frames` to `4n + 1` with `n ≥ 1`. Set `--fps` for both generation and playback. If overriding resolution, provide both `--width` and `--height` as multiples of 16.

## Tests

```bash
python -m unittest discover -s tests -v
```

These CPU tests check both model configurations, 8B VAE normalization, and sampling with miniature networks. They do not require model weights.

## Weights Download

| Model | Hugging Face | ModelScope |
| --- | :---: | :---: |
| Pelican-Unify 2.0 Base (2B & 8B) | [X-Humanoid/Pelican-Unify-2.0-Base](https://huggingface.co/X-Humanoid/Pelican-Unify-2.0-Base) | [X-Humanoid/Pelican-Unify-2.0-Base](https://modelscope.cn/models/X-Humanoid/Pelican-Unify-2.0-Base) |
| Wan2.2 VAE (`Wan2.2_VAE.pth`) | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | [Wan-AI/Wan2.2-TI2V-5B](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B) |

## Citation

If you find Pelican-Unify 2.0 Base useful for your research, please cite:

```bibtex
@misc{pelican_unify_2_0_base_2026,
  title  = {Pelican-Unify 2.0 Base: Open-Source Video Foundation Models for Embodied Intelligence},
  author = {Beijing Innovation Center of Humanoid Robotics (X-Humanoid)},
  year   = {2026},
  url    = {https://github.com/Open-X-Humanoid/pelican-unify-2.0-base}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). Model weights are distributed separately under their respective model card licenses.
