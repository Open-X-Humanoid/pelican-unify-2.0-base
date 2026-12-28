"""CPU-only contract checks. No checkpoint download."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from safetensors.torch import save_file

from pelican_unify import Pipeline
from pelican_unify.checkpoint import config_for, load_joint, resolve_weight_paths
from pelican_unify.encoders.vae import _Wan8BNorm
from pelican_unify.models.mmdit import VideoModel


class TestInference(unittest.TestCase):
    def test_exports(self):
        for size, count in [("2b", 352), ("8b", 486)]:
            with torch.device("meta"):
                model = VideoModel.from_config(config_for(size)["network"])
            self.assertEqual(len(model.state_dict()), count)
            self.assertEqual(model.dit.config.visual_offset, 0)
            self.assertEqual(model.dit.inputs.io_fp32, size == "2b")
            freq = model.dit.time_embedder.freq
            if size == "8b":
                self.assertEqual(freq.device.type, "cpu")
                self.assertEqual(freq.dtype, torch.float32)
            else:
                self.assertIsNone(freq)

    def test_8b_vae_native_norm(self):
        from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

        for images, shape in [(True, (1, 8, 4, 4)), (False, (1, 8, 2, 4, 4))]:
            layer = WanRMS_norm(8, images=images)
            x = torch.arange(1, 1 + torch.Size(shape).numel(), dtype=torch.bfloat16).reshape(shape)
            expected = torch.nn.functional.normalize(x, dim=1) * layer.scale * layer.gamma
            self.assertTrue(torch.equal(_Wan8BNorm(layer)(x), expected))
            self.assertFalse(torch.equal(layer(x), expected))

    def test_tiny_models(self):
        for size in ("2b", "8b"):
            cfg = config_for(size)
            spec = dict(cfg["network"], hidden_size=32, intermediate_size=64,
                        num_hidden_layers=2, head_dim=16, mrope_section=[4, 2, 2],
                        num_attention_heads=2, num_key_value_heads=1)
            joint = VideoModel.from_config(spec, "sdpa").eval()
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                image = root / "first.png"
                Image.new("RGB", (64, 32), "white").save(image)
                save_file(joint.state_dict(), root / "model.safetensors")
                loaded = load_joint(root, spec, "sdpa", device="cpu").float()
                pipe = Pipeline(size, cfg["sampling"], loaded, DummyEncoder(), DummyVAE())
                args = dict(frames=5, steps=3, width=48, height=32)
                a = pipe.generate("lift", image, **args)
                self.assertEqual(a.shape, (5, 32, 48, 3))
                self.assertEqual(pipe.encoder.prompts, ["lift", ""])
                self.assertEqual(pipe.encoder.image.size, (48, 32))
                self.assertTrue((a == pipe.generate("lift", image, **args)).all())
                if size == "2b":
                    b = pipe.generate("lift", image, sampler="euler", guidance=1, **args)
                    self.assertEqual(b.shape, (5, 32, 48, 3))
                    self.assertEqual(pipe.encoder.prompts, ["lift"])
                with self.assertRaises(ValueError):
                    pipe.generate("lift", **args)
                with self.assertRaises(ValueError):
                    pipe.generate("lift", image, layout={"canvas_wh": [48, 32], "regions": []}, **args)

    def test_qwen35_encodes_individually(self):
        from pelican_unify.encoders.qwen35 import Qwen35

        enc = object.__new__(Qwen35)
        enc.device = "cpu"
        enc.config = SimpleNamespace(
            image_token_id=99, video_token_id=98, vision_start_token_id=97, vision_end_token_id=96,
        )
        seen_batch_sizes = []

        def fake_prepare(prompt, image):
            n = len(prompt) + 2
            return {
                "input_ids": torch.tensor([[97, 99, 96, *range(1, n + 1)]]),
                "attention_mask": torch.ones(1, n + 3, dtype=torch.long),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

        def fake_model(**inputs):
            b, seq = inputs["input_ids"].shape
            seen_batch_sizes.append(b)
            hidden = tuple(torch.ones(b, seq, 8) for _ in range(25))
            return SimpleNamespace(hidden_states=hidden)

        enc.prepare = fake_prepare
        enc.model = fake_model
        feats = enc.encode_batch(["pick up cube", ""], Image.new("RGB", (16, 16), "white"))
        self.assertEqual(seen_batch_sizes, [1, 1])
        self.assertEqual([tuple(f.shape) for f in feats], [(4, 14, 8), (4, 2, 8)])

    def test_resolve_weight_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            # 1. Unified component-first layout: root/dit/<size>, root/vlm/<size>, root/Wan2.2_VAE.pth
            unified = base / "unified"
            for size in ("2b", "8b"):
                (unified / "dit" / size).mkdir(parents=True)
                (unified / "dit" / size / "model.safetensors").write_bytes(b"")
                (unified / "vlm" / size).mkdir(parents=True)
                (unified / "vlm" / size / "config.json").write_text("{}", encoding="utf-8")
            (unified / "Wan2.2_VAE.pth").write_bytes(b"")
            for size in ("2b", "8b"):
                self.assertEqual(
                    resolve_weight_paths(size, unified),
                    (unified / "dit" / size, unified / "vlm" / size, unified / "Wan2.2_VAE.pth"),
                )

            # 2. Legacy per-model layout: root/dit, root/vlm, root/Wan2.2_VAE.pth (and parent root/2b/...)
            legacy_top = base / "legacy"
            legacy_2b = legacy_top / "2b"
            (legacy_2b / "dit").mkdir(parents=True)
            (legacy_2b / "dit" / "0.safetensors").write_bytes(b"")
            (legacy_2b / "vlm").mkdir(parents=True)
            (legacy_2b / "vlm" / "config.json").write_text("{}", encoding="utf-8")
            (legacy_2b / "Wan2.2_VAE.pth").write_bytes(b"")
            expected_legacy = (legacy_2b / "dit", legacy_2b / "vlm", legacy_2b / "Wan2.2_VAE.pth")
            self.assertEqual(resolve_weight_paths("2b", legacy_2b), expected_legacy)
            self.assertEqual(resolve_weight_paths("2b", legacy_top), expected_legacy)

            # 3. Explicit per-component overrides (without root, with file DiT and directory VAE)
            ext_dit = base / "custom_dit.safetensors"
            ext_dit.write_bytes(b"")
            ext_vae_dir = base / "wan_dir"
            ext_vae_dir.mkdir()
            (ext_vae_dir / "Wan2.2_VAE.pth").write_bytes(b"")
            self.assertEqual(
                resolve_weight_paths("8b", None, dit=ext_dit, vlm=unified / "vlm" / "8b", vae=ext_vae_dir),
                (ext_dit, unified / "vlm" / "8b", ext_vae_dir / "Wan2.2_VAE.pth"),
            )

            # 4. Mixed root + explicit --vae override (parent VAE must not be silently picked up for unified layout)
            no_vae_parent = base / "no_vae_parent"
            no_vae = no_vae_parent / "unified"
            (no_vae / "dit" / "2b").mkdir(parents=True)
            (no_vae_parent / "Wan2.2_VAE.pth").write_bytes(b"")
            (no_vae / "dit" / "2b" / "model.safetensors").write_bytes(b"")
            (no_vae / "vlm" / "2b").mkdir(parents=True)
            (no_vae / "vlm" / "2b" / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                resolve_weight_paths("2b", no_vae, vae=ext_vae_dir / "Wan2.2_VAE.pth"),
                (no_vae / "dit" / "2b", no_vae / "vlm" / "2b", ext_vae_dir / "Wan2.2_VAE.pth"),
            )
            with self.assertRaises(FileNotFoundError):
                resolve_weight_paths("2b", no_vae)

            # 5. Incomplete mixed layouts must not silently splice DiT and VLM from different exports
            mixed = base / "mixed"
            (mixed / "dit" / "2b").mkdir(parents=True)
            (mixed / "dit" / "2b" / "model.safetensors").write_bytes(b"")
            (mixed / "2b" / "vlm").mkdir(parents=True)
            (mixed / "2b" / "vlm" / "config.json").write_text("{}", encoding="utf-8")
            (mixed / "Wan2.2_VAE.pth").write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                resolve_weight_paths("2b", mixed)
            # Explicit override still allows cross-layout selection
            self.assertEqual(
                resolve_weight_paths("2b", mixed, vlm=mixed / "2b" / "vlm"),
                (mixed / "dit" / "2b", mixed / "2b" / "vlm", mixed / "Wan2.2_VAE.pth"),
            )

            # 6. Legacy bundle (root/2b/{dit,vlm}) can share parent root/Wan2.2_VAE.pth
            shared_parent = base / "legacy_shared"
            bundle = shared_parent / "2b"
            (bundle / "dit").mkdir(parents=True)
            (bundle / "dit" / "model.safetensors").write_bytes(b"")
            (bundle / "vlm").mkdir(parents=True)
            (bundle / "vlm" / "config.json").write_text("{}", encoding="utf-8")
            (shared_parent / "Wan2.2_VAE.pth").write_bytes(b"")
            self.assertEqual(
                resolve_weight_paths("2b", bundle),
                (bundle / "dit", bundle / "vlm", shared_parent / "Wan2.2_VAE.pth"),
            )

    def test_unipc_high_steps_duplicate_initial_timestep(self):
        from pelican_unify.schedulers import unipc

        for steps, shift, backend in ((92, 12.0, "diffusers"), (113, 10.0, "flow_8b"), (40, 30.0, "flow_8b")):
            solver = unipc.schedule(steps, shift, device="cpu", backend=backend)
            sample = torch.zeros(1, 4, 2, 2, 2)
            for t in solver.timesteps:
                sample = solver.step(torch.zeros_like(sample), t, sample, return_dict=False)[0]
            self.assertEqual(sample.shape, (1, 4, 2, 2, 2))

    def test_cli_requires_image_and_disables_layout(self):
        script = Path(__file__).resolve().parents[1] / "inference.py"
        for extra in (
            ["--model", "2b", "--prompt", "lift", "--output", "out.mp4"],
            ["--model", "2b", "--image", "a.png", "--prompt", "lift", "--layout", "l.json", "--output", "out.mp4"],
        ):
            proc = subprocess.run([sys.executable, str(script), *extra], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)


class DummyEncoder:
    def encode_batch(self, prompts, image):
        self.prompts, self.image = prompts, image
        return [torch.ones(4, len(p) + 1, 32) for p in prompts]


class DummyVAE:
    def encode(self, pixels):
        return torch.ones(1, 48, 1, 2, 3)

    def decode(self, latent):
        return torch.nn.functional.interpolate(latent[:, :3], size=(5, 32, 48))
