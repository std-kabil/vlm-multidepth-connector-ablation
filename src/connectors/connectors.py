"""Parameter-matched cross-modal connectors bridging a frozen ViT and frozen LLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseConnector(nn.Module):
    """Base interface for all cross-modal connectors."""

    uses_multidepth: bool = False

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MLP2LayerConnector(BaseConnector):
    """Connector A: 2-Layer MLP projector operating on the final ViT layer."""

    uses_multidepth: bool = False

    def __init__(self, vision_dim: int, llm_dim: int, hidden_dim: int = 3800) -> None:
        super().__init__()
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
        )

    def forward(
        self,
        vision_features: Union[torch.Tensor, Sequence[torch.Tensor]],
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        x = vision_features[-1] if isinstance(vision_features, (list, tuple)) else vision_features
        out = self.net(x)
        if return_aux:
            return out, {}
        return out


class CrossAttentionResamplerConnector(BaseConnector):
    """Connector B: Single-layer Cross-Attention Resampler compressing final ViT features to M queries."""

    uses_multidepth: bool = False

    def __init__(
        self,
        vision_dim: int,
        llm_dim: int,
        num_queries: int = 64,
        embed_dim: int = 832,
        num_heads: int = 8,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.queries = nn.Parameter(torch.randn(1, num_queries, embed_dim) * 0.02)
        self.kv_proj = nn.Linear(vision_dim, embed_dim)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)
        ffn_hidden = int(embed_dim * ffn_mult)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_hidden),
            nn.GELU(),
            nn.Linear(ffn_hidden, llm_dim),
        )

    def forward(
        self,
        vision_features: Union[torch.Tensor, Sequence[torch.Tensor]],
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        x = vision_features[-1] if isinstance(vision_features, (list, tuple)) else vision_features
        bsz = x.shape[0]
        kv = self.norm_kv(self.kv_proj(x))
        q = self.queries.expand(bsz, -1, -1)
        q_norm = self.norm_q(q)

        attn_out, attn_weights = self.cross_attn(
            query=q_norm,
            key=kv,
            value=kv,
            need_weights=return_aux,
            average_attn_weights=False,
        )
        hidden = q + attn_out
        out = self.ffn(self.norm_ffn(hidden))
        if return_aux:
            aux = {"cross_attn_weights": attn_weights}
            return out, aux
        return out


class MultiDepthConnector(BaseConnector):
    """Connector C: Multi-Depth Gated Fusion + Bottleneck MLP across intermediate & final ViT layers.

    Applies a dedicated LayerNorm to each depth, computes a learned per-patch softmax gate
    over depths (initialized uniformly so all depths start with equal weight 1.0 after scaling
    by num_depths), concatenates the gated depth representations along the channel dimension,
    and projects them into the LLM embedding space with a parameter-matched 2-layer MLP.
    """

    uses_multidepth: bool = True

    def __init__(
        self,
        vision_dim: int,
        llm_dim: int,
        num_depths: int = 3,
        hidden_dim: int = 1976,
        use_gating: bool = True,
    ) -> None:
        super().__init__()
        self.vision_dim = vision_dim
        self.llm_dim = llm_dim
        self.num_depths = num_depths
        self.hidden_dim = hidden_dim
        self.use_gating = use_gating

        self.depth_norms = nn.ModuleList([nn.LayerNorm(vision_dim) for _ in range(num_depths)])
        if use_gating:
            self.depth_gate = nn.Linear(num_depths * vision_dim, num_depths)
            nn.init.zeros_(self.depth_gate.weight)
            nn.init.zeros_(self.depth_gate.bias)
        else:
            self.depth_gate = None

        self.proj = nn.Sequential(
            nn.Linear(num_depths * vision_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
        )

    def forward(
        self,
        vision_features: Sequence[torch.Tensor],
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not isinstance(vision_features, (list, tuple)):
            raise ValueError("MultiDepthConnector expects a sequence of multi-depth feature tensors.")
        if len(vision_features) != self.num_depths:
            raise ValueError(
                f"Expected {self.num_depths} depth tensors, got {len(vision_features)}"
            )

        normed = [norm(feat) for norm, feat in zip(self.depth_norms, vision_features)]
        concat = torch.cat(normed, dim=-1)  # (B, N, K * d_v)

        aux: Dict[str, torch.Tensor] = {}
        if self.depth_gate is not None:
            gates = F.softmax(self.depth_gate(concat), dim=-1)  # (B, N, K)
            scaled = [
                normed[k] * (self.num_depths * gates[..., k : k + 1])
                for k in range(self.num_depths)
            ]
            fused = torch.cat(scaled, dim=-1)
            if return_aux:
                aux["depth_gates"] = gates
        else:
            fused = concat

        out = self.proj(fused)
        if return_aux:
            return out, aux
        return out


def build_connector(
    connector_cfg: Dict[str, Any],
    vision_dim: int,
    llm_dim: int,
) -> BaseConnector:
    """Instantiate a connector module from a config dictionary."""
    ctype = connector_cfg["type"]
    if ctype == "mlp_2layer":
        return MLP2LayerConnector(
            vision_dim=vision_dim,
            llm_dim=llm_dim,
            hidden_dim=int(connector_cfg.get("hidden_dim", 3800)),
        )
    if ctype == "xattn_resampler":
        return CrossAttentionResamplerConnector(
            vision_dim=vision_dim,
            llm_dim=llm_dim,
            num_queries=int(connector_cfg.get("num_queries", 64)),
            embed_dim=int(connector_cfg.get("embed_dim", 832)),
            num_heads=int(connector_cfg.get("num_heads", 8)),
            ffn_mult=int(connector_cfg.get("ffn_mult", 2)),
        )
    if ctype == "multidepth_connector":
        return MultiDepthConnector(
            vision_dim=vision_dim,
            llm_dim=llm_dim,
            num_depths=int(connector_cfg.get("num_depths", 3)),
            hidden_dim=int(connector_cfg.get("hidden_dim", 1976)),
            use_gating=bool(connector_cfg.get("use_gating", True)),
        )
    raise ValueError(f"Unknown connector type: {ctype}")
