"""Frozen Vision Transformer (multi-layer extraction) and frozen Qwen2.5 LLM wrappers."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPVisionModel,
    SiglipVisionModel,
)


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(dtype_str: str) -> torch.dtype:
    key = dtype_str.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Choose from {list(DTYPE_MAP.keys())}")
    return DTYPE_MAP[key]


class FrozenVisionEncoder(nn.Module):
    """Frozen SigLIP or CLIP ViT returning patch-only hidden states from selected layers."""

    def __init__(
        self,
        model_name: str,
        layer_indices: Sequence[int] = (4, 8, 12),
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.layer_indices = list(layer_indices)
        self.dtype = dtype

        lower_name = model_name.lower()
        if "siglip" in lower_name:
            self.vision_model = SiglipVisionModel.from_pretrained(model_name, torch_dtype=dtype)
        elif "clip" in lower_name:
            self.vision_model = CLIPVisionModel.from_pretrained(model_name, torch_dtype=dtype)
        else:
            full = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
            self.vision_model = getattr(full, "vision_model", full)

        self.config = self.vision_model.config
        self.hidden_size: int = int(self.config.hidden_size)
        self.num_layers: int = int(self.config.num_hidden_layers)
        self.image_size: int = int(self.config.image_size)
        self.patch_size: int = int(self.config.patch_size)
        self.grid_size: int = self.image_size // self.patch_size
        self.num_patches: int = self.grid_size * self.grid_size

        for idx in self.layer_indices:
            if idx < 1 or idx > self.num_layers:
                raise ValueError(
                    f"Layer index {idx} out of range [1, {self.num_layers}] for {model_name}"
                )

        # Strictly freeze vision backbone
        self.vision_model.requires_grad_(False)
        self.vision_model.eval()

    def train(self, mode: bool = True) -> "FrozenVisionEncoder":
        # Keep frozen backbone strictly in eval mode
        super().train(False)
        self.vision_model.eval()
        return self

    def _strip_cls_if_present(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.shape[1] == self.num_patches + 1:
            return hidden[:, 1:, :]
        if hidden.shape[1] == self.num_patches:
            return hidden
        # Handle unexpected patch count gracefully if resized dynamically
        side = int(math.isqrt(hidden.shape[1]))
        if side * side == hidden.shape[1]:
            return hidden
        if (hidden.shape[1] - 1) > 0:
            side_minus = int(math.isqrt(hidden.shape[1] - 1))
            if side_minus * side_minus == hidden.shape[1] - 1:
                return hidden[:, 1:, :]
        return hidden

    @torch.no_grad()
    def forward(
        self,
        pixel_values: torch.Tensor,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> List[torch.Tensor]:
        """Extract frozen patch features at each requested 1-indexed ViT layer.

        Returns a list of tensors, each of shape (B, N_patches, d_v).
        """
        indices = list(layer_indices) if layer_indices is not None else self.layer_indices
        pixel_values = pixel_values.to(dtype=self.dtype)
        outputs = self.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        # hidden_states[0] is patch embeddings; hidden_states[k] is after block k (1..L).
        # outputs.last_hidden_state has post_layernorm applied for the final layer.
        hidden_states = outputs.hidden_states
        selected: List[torch.Tensor] = []
        for idx in indices:
            if idx == self.num_layers and hasattr(outputs, "last_hidden_state"):
                feat = outputs.last_hidden_state
            else:
                feat = hidden_states[idx]
            selected.append(self._strip_cls_if_present(feat))
        return selected


def load_image_processor(vision_model_name: str):
    return AutoImageProcessor.from_pretrained(vision_model_name)


def load_frozen_llm_and_tokenizer(
    llm_model_name: str,
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = True,
    attn_implementation: str = "sdpa",
):
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        llm_model_name,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
    )
    llm.requires_grad_(False)
    llm.eval()

    if gradient_checkpointing:
        llm.config.use_cache = False
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    return llm, tokenizer
