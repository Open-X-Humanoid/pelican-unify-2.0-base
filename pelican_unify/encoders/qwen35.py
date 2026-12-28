"""Qwen3.5-2B: native chat template, thinking disabled, text positions only."""
import torch
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration


def visual_ids(config):
    return (
        config.image_token_id,
        config.video_token_id,
        config.vision_start_token_id,
        config.vision_end_token_id,
    )


def text_mask(inputs, config):
    keep = inputs["attention_mask"].bool().clone()
    for token in visual_ids(config):
        keep &= inputs["input_ids"] != token
    return keep


class Qwen35:
    def __init__(self, path, device="cuda"):
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        text = cfg.text_config
        if (cfg.model_type, text.num_hidden_layers, text.hidden_size) != ("qwen3_5", 24, 2048):
            raise ValueError("Expected Qwen3.5-2B 24x2048")
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        model, report = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa",
            use_safetensors=True, local_files_only=True, output_loading_info=True,
        )
        if any(report.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete encoder: {report}")
        self.model = model.model.eval().requires_grad_(False).to(device)
        self.config = cfg
        self.device = device

    def prepare(self, prompt, image):
        content = [{"type": "image"}] if image is not None else []
        content.append({"type": "text", "text": prompt})
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return self.processor(
            text=[text], images=[image] if image is not None else None,
            return_tensors="pt", add_special_tokens=False, padding=False, truncation=False,
        )

    def encode(self, prompt, image):
        row = self.prepare(prompt, image)
        if "image_grid_thw" not in row:
            mask = row["attention_mask"]
            row["position_ids"] = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
        inputs = {k: t.to(self.device) for k, t in row.items()}
        output = self.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        keep = text_mask(inputs, self.config)
        hidden = torch.stack([h[keep] for h in output.hidden_states[-4:]])
        if len(output.hidden_states) != 25 or not hidden.shape[1] or not torch.isfinite(hidden).all():
            raise ValueError("Invalid Qwen3.5 condition")
        return hidden

    def encode_batch(self, prompts, image):
        # Encode one prompt per forward pass to match single-sample BF16 numerics.
        return [self.encode(p, image) for p in prompts]
