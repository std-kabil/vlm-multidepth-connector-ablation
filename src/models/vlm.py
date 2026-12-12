"""End-to-end frozen-backbone VLM wrapper (Frozen ViT + Trainable Connector + Frozen LLM)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from src.connectors.connectors import BaseConnector, build_connector
from src.models.backbones import (
    FrozenVisionEncoder,
    load_frozen_llm_and_tokenizer,
    resolve_dtype,
)


class FrozenBackboneVLM(nn.Module):
    """Combines frozen ViT, trainable cross-modal connector, and frozen causal LLM."""

    def __init__(
        self,
        vision_encoder: FrozenVisionEncoder,
        llm: nn.Module,
        tokenizer: Any,
        connector: BaseConnector,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.vision_encoder = vision_encoder
        self.llm = llm
        self.tokenizer = tokenizer
        self.connector = connector
        self.dtype = dtype

        # Ensure backbones remain frozen and connector is trainable
        self.vision_encoder.requires_grad_(False)
        self.vision_encoder.eval()
        self.llm.requires_grad_(False)
        self.llm.eval()
        self.connector.requires_grad_(True)

    @classmethod
    def from_config(
        cls,
        cfg: Dict[str, Any],
        attn_implementation: Optional[str] = None,
        gradient_checkpointing: Optional[bool] = None,
    ) -> "FrozenBackboneVLM":
        model_cfg = cfg["model"]
        dtype = resolve_dtype(model_cfg.get("dtype", "bfloat16"))
        vision_layers = model_cfg.get("vision_layers", [4, 8, 12])
        grad_ckpt = (
            model_cfg.get("gradient_checkpointing", True)
            if gradient_checkpointing is None
            else gradient_checkpointing
        )
        attn_impl = (
            model_cfg.get("attn_implementation", "sdpa")
            if attn_implementation is None
            else attn_implementation
        )

        vision_encoder = FrozenVisionEncoder(
            model_name=model_cfg["vision_model_name"],
            layer_indices=vision_layers,
            dtype=dtype,
        )
        llm, tokenizer = load_frozen_llm_and_tokenizer(
            llm_model_name=model_cfg["llm_model_name"],
            dtype=dtype,
            gradient_checkpointing=grad_ckpt,
            attn_implementation=attn_impl,
        )
        connector = build_connector(
            connector_cfg=cfg["connector"],
            vision_dim=vision_encoder.hidden_size,
            llm_dim=int(llm.config.hidden_size),
        )
        return cls(
            vision_encoder=vision_encoder,
            llm=llm,
            tokenizer=tokenizer,
            connector=connector,
            dtype=dtype,
        )

    def train(self, mode: bool = True) -> "FrozenBackboneVLM":
        """Only put the trainable connector into train mode; keep backbones in eval mode."""
        super().train(mode)
        self.vision_encoder.eval()
        self.llm.eval()
        self.connector.train(mode)
        return self

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        vit_features = self.vision_encoder(pixel_values)
        # Cast features to connector parameter dtype so connector can train in fp32 or bf16 cleanly
        conn_dtype = next(self.connector.parameters()).dtype
        vit_features_cast = [f.to(dtype=conn_dtype) for f in vit_features]

        if self.connector.uses_multidepth:
            conn_in = vit_features_cast
        else:
            conn_in = vit_features_cast[-1]

        if return_aux:
            visual_embeds, aux = self.connector(conn_in, return_aux=True)
            return visual_embeds, aux
        visual_embeds = self.connector(conn_in, return_aux=False)
        return visual_embeds, {}

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_aux: bool = False,
    ):
        """Forward pass for training or teacher-forced analysis.

        Expects right-padded `input_ids` containing `[prompt_tokens, answer_tokens, pad...]`,
        `attention_mask` with 1 on real tokens and 0 on right padding, and `labels` with `-100`
        on prompt and padding positions and token IDs on answer positions.
        """
        visual_embeds, aux = self.encode_images(pixel_values, return_aux=return_aux)
        embed_layer = self.llm.get_input_embeddings()
        text_embeds = embed_layer(input_ids)
        visual_embeds = visual_embeds.to(dtype=text_embeds.dtype)

        bsz, num_vis, _ = visual_embeds.shape
        device = text_embeds.device

        vis_mask = torch.ones((bsz, num_vis), dtype=attention_mask.dtype, device=device)
        inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
        full_attention_mask = torch.cat([vis_mask, attention_mask], dim=1)

        full_labels = None
        if labels is not None:
            vis_labels = torch.full((bsz, num_vis), -100, dtype=labels.dtype, device=device)
            full_labels = torch.cat([vis_labels, labels], dim=1)

        if full_labels is not None and not output_attentions and not output_hidden_states:
            # Memory-exact sparse LM head: only project supervised answer positions (label != -100)
            # into the 151,936-dim Qwen2.5 vocabulary instead of materializing full (B, T, V) fp32 logits.
            base_out = self.llm.model(
                inputs_embeds=inputs_embeds,
                attention_mask=full_attention_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            hidden = base_out.last_hidden_state
            shift_hidden = hidden[:, :-1, :].contiguous()
            shift_labels = full_labels[:, 1:].contiguous()
            valid_mask = shift_labels != -100
            if valid_mask.any():
                sup_hidden = shift_hidden[valid_mask]
                sup_labels = shift_labels[valid_mask]
                sup_logits = self.llm.lm_head(sup_hidden).float()
                loss = F.cross_entropy(sup_logits, sup_labels, reduction="mean")
            else:
                loss = hidden.sum() * 0.0
            outputs = CausalLMOutputWithPast(loss=loss, logits=None)
        else:
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=full_attention_mask,
                labels=full_labels,
                use_cache=False,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
        if return_aux:
            return outputs, aux
        return outputs

    @torch.no_grad()
    def generate_answers(
        self,
        pixel_values: torch.Tensor,
        prompt_input_ids_list: List[List[int]],
        max_new_tokens: int = 32,
    ) -> List[str]:
        """Batched greedy decoding with far-left padding: [pad, visual_embeds, prompt_embeds].

        Aligning visual tokens immediately before prompt tokens (with any batch padding placed
        strictly to the left of the visual tokens) matches training token adjacency and enables
        clean batched generation.
        """
        self.eval()
        prev_use_cache = self.llm.config.use_cache
        self.llm.config.use_cache = True
        try:
            visual_embeds, _ = self.encode_images(pixel_values, return_aux=False)
            embed_layer = self.llm.get_input_embeddings()
            llm_dtype = embed_layer.weight.dtype
            visual_embeds = visual_embeds.to(dtype=llm_dtype)

            bsz, num_vis, hidden = visual_embeds.shape
            device = visual_embeds.device
            max_prompt_len = max(len(ids) for ids in prompt_input_ids_list)
            total_len = num_vis + max_prompt_len

            pad_id = self.tokenizer.pad_token_id
            pad_embed = embed_layer(torch.tensor([pad_id], device=device, dtype=torch.long))[0]

            inputs_embeds = pad_embed.view(1, 1, hidden).expand(bsz, total_len, hidden).clone()
            attention_mask = torch.zeros((bsz, total_len), dtype=torch.long, device=device)

            for i, p_ids in enumerate(prompt_input_ids_list):
                p_len = len(p_ids)
                start = total_len - (num_vis + p_len)
                inputs_embeds[i, start : start + num_vis] = visual_embeds[i]
                p_tensor = torch.tensor(p_ids, device=device, dtype=torch.long)
                inputs_embeds[i, start + num_vis : total_len] = embed_layer(p_tensor)
                attention_mask[i, start:total_len] = 1

            generated_ids = self.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )
            # When inputs_embeds is passed to HF generate(), output contains ONLY the newly generated tokens
            decoded = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            return [text.strip() for text in decoded]
        finally:
            self.llm.config.use_cache = prev_use_cache

    def save_connector(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "connector_state_dict": self.connector.state_dict(),
            "trainable_params": self.connector.count_trainable_parameters(),
        }
        if extra_meta:
            payload["meta"] = extra_meta
        torch.save(payload, path)

    def load_connector(self, path: str, map_location: str = "cpu") -> Dict[str, Any]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        self.connector.load_state_dict(payload["connector_state_dict"])
        return payload
