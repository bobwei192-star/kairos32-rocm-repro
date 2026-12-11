"""Official-contract text conditioning with Qwen3.5-9B.

Follows upstream kairos/modules/text_encoders/wan_video_text_encoder_qwen3_5.py:
chat template (system + user, add_generation_prompt=True), processor padding
right, final-layer hidden states, then drop the fixed templated prefix
(prompt_template_encode_start_idx, default 97 tokens).  Paper (Kairos 3.2)
describes the same contract as "thinking disabled, discard the chat-template
prefix, pass the 4,096-dimensional token states from the final layer".
"""

from typing import Optional

import torch
from torch import nn

SYSTEM_PROMPT = (
    "Describe the video by detailing the following aspects: "
    "1. The main content and theme of the video. "
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. "
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. "
    "4. background environment, light, style and atmosphere. "
    "5. camera angles, movements, and transitions used in the video:"
)


class QwenTextEncoder(nn.Module):
    """Thin wrapper around Qwen3_5ForConditionalGeneration for Kairos prompts."""

    def __init__(
        self,
        model_dir: str,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        tokenizer_max_length: int = 1024,
        prompt_template_encode_start_idx: int = 97,
    ):
        super().__init__()
        from transformers import (
            AutoProcessor,
            AutoTokenizer,
            Qwen3_5ForConditionalGeneration,
        )

        self.device = device
        self.dtype = dtype
        self.max_length = tokenizer_max_length
        self.start_idx = prompt_template_encode_start_idx
        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=dtype)
            .to(device)
            .eval()
        )
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.processor.tokenizer.padding_side = "right"

    @torch.inference_mode()
    def encode(self, prompts: list[str]) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return (embeds [B,L,4096], mask [B,L] or None when B==1)."""
        chat_texts = []
        for prompt in prompts:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]
            chat_texts.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        inputs = self.processor(
            text=chat_texts,
            images=None,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
        out = self.model(**inputs, output_hidden_states=True)
        hidden = out.hidden_states[-1]
        input_ids = inputs["input_ids"]
        attn = inputs.get("attention_mask", torch.ones_like(input_ids))
        embeds = []
        for i in range(len(prompts)):
            valid_len = int(attn[i].sum().item())
            embeds.append(hidden[i, self.start_idx : valid_len])
        max_len = max(h.shape[0] for h in embeds)
        padded = hidden.new_zeros(len(prompts), max_len, hidden.shape[-1])
        mask = torch.zeros(len(prompts), max_len, dtype=torch.bool, device=self.device)
        for i, h in enumerate(embeds):
            padded[i, : h.shape[0]] = h
            mask[i, : h.shape[0]] = True
        if len(prompts) == 1:
            return padded, None
        return padded, mask
