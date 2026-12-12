"""Extract and overlay visual attention heatmaps across all three trained connectors."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.models.backbones import load_image_processor
from src.models.vlm import FrozenBackboneVLM
from src.training.trainer import load_config


def _load_predictions_map(preds_path: Path) -> Dict[str, Dict[str, Any]]:
    mapping: Dict[str, Dict[str, Any]] = {}
    if not preds_path.exists():
        return mapping
    with open(preds_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            mapping[rec["id"]] = rec
    return mapping


def select_qualitative_examples(
    mlp_preds: Dict[str, Dict[str, Any]],
    resampler_preds: Dict[str, Dict[str, Any]],
    multidepth_preds: Dict[str, Dict[str, Any]],
    num_examples: int = 12,
) -> List[Dict[str, Any]]:
    """Select qualitative test examples prioritizing Fine-Grained cases where Multi-Depth beats MLP."""
    common_ids = [
        sid for sid in multidepth_preds.keys()
        if sid in mlp_preds and sid in resampler_preds
    ]

    # Priority 1: Fine-grained visual where Multi-Depth succeeded and 2-Layer MLP failed
    tier1 = [
        sid for sid in common_ids
        if multidepth_preds[sid]["category"] == "fine_grained_visual"
        and multidepth_preds[sid]["score"] >= 0.99
        and mlp_preds[sid]["score"] < 0.5
    ]
    # Priority 2: High-level reasoning where Multi-Depth succeeded and MLP failed
    tier2 = [
        sid for sid in common_ids
        if multidepth_preds[sid]["category"] == "high_level_reasoning"
        and multidepth_preds[sid]["score"] >= 0.99
        and mlp_preds[sid]["score"] < 0.5
    ]
    # Priority 3: Fine-grained visual where Multi-Depth succeeded (even if MLP also succeeded)
    tier3 = [
        sid for sid in common_ids
        if sid not in tier1
        and multidepth_preds[sid]["category"] == "fine_grained_visual"
        and multidepth_preds[sid]["score"] >= 0.99
    ]
    # Priority 4: Any remaining examples
    tier4 = [sid for sid in common_ids if sid not in tier1 and sid not in tier2 and sid not in tier3]

    # Aim for diversity across sources (gqa/vqav2, textvqa, scienceqa)
    def _diversify(ids: List[str], limit: int) -> List[str]:
        by_src: Dict[str, List[str]] = {}
        for sid in ids:
            src = multidepth_preds[sid].get("source", "unknown")
            by_src.setdefault(src, []).append(sid)
        out: List[str] = []
        while len(out) < limit and any(by_src.values()):
            for src in sorted(by_src.keys()):
                if by_src[src] and len(out) < limit:
                    out.append(by_src[src].pop(0))
        return out

    selected_ids: List[str] = []
    # Take up to 8 from Tier 1, 2 from Tier 2, fill remainder from Tier 3/4
    selected_ids.extend(_diversify(tier1, min(8, num_examples)))
    if len(selected_ids) < num_examples:
        selected_ids.extend(_diversify(tier2, min(2, num_examples - len(selected_ids))))
    if len(selected_ids) < num_examples:
        selected_ids.extend(_diversify(tier3, num_examples - len(selected_ids)))
    if len(selected_ids) < num_examples:
        selected_ids.extend(_diversify(tier4, num_examples - len(selected_ids)))

    examples: List[Dict[str, Any]] = []
    for sid in selected_ids[:num_examples]:
        base = multidepth_preds[sid]
        examples.append(
            {
                "id": sid,
                "source": base.get("source", "unknown"),
                "category": base.get("category", "fine_grained_visual"),
                "image_path": base["image_path"],
                "prompt": base["prompt"],
                "ground_truth": base["ground_truth"],
                "predictions": {
                    "mlp_2layer": {
                        "text": mlp_preds[sid]["prediction"],
                        "score": mlp_preds[sid]["score"],
                    },
                    "xattn_resampler": {
                        "text": resampler_preds[sid]["prediction"],
                        "score": resampler_preds[sid]["score"],
                    },
                    "multidepth_connector": {
                        "text": multidepth_preds[sid]["prediction"],
                        "score": multidepth_preds[sid]["score"],
                    },
                },
            }
        )
    return examples


@torch.no_grad()
def extract_spatial_attention_map(
    vlm: FrozenBackboneVLM,
    image_processor: Any,
    image: Image.Image,
    prompt: str,
    device: torch.device,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute a normalized (H_grid, W_grid) spatial attention map for one image-prompt pair.

    Uses the LLM's self-attention from the last prompt token (which predicts the first answer token)
    back to all visual tokens, averaged across heads and middle-to-late LLM layers.
    For Cross-Attention Resampler (M queries -> N patches), projects query weights through the
    resampler's cross-attention weights to recover an exact spatial patch map.

    Returns (spatial_map_2d, optional_depth_gate_grid).
    """
    pixel_values = image_processor(images=image, return_tensors="pt")["pixel_values"].to(device)
    prompt_ids = vlm.tokenizer.encode(prompt, add_special_tokens=False, truncation=True, max_length=192)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    outputs, aux = vlm(
        pixel_values=pixel_values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=None,
        output_attentions=True,
        return_aux=True,
    )

    num_vis = vlm.vision_encoder.num_patches
    if "cross_attn_weights" in aux and aux["cross_attn_weights"] is not None:
        num_vis = aux["cross_attn_weights"].shape[2]  # (B, heads, M, N_patches)

    # Middle-to-late LLM layers (e.g. layers 12..23 of 24)
    attns = outputs.attentions  # tuple of (B, H, T, T)
    start_layer = len(attns) // 2
    last_pos = -1

    vis_weights_accum = None
    for layer_attn in attns[start_layer:]:
        # Attention from final prompt token to visual tokens [0 : num_vis], averaged over heads
        w = layer_attn[0, :, last_pos, :num_vis].float().mean(dim=0)  # (num_vis,)
        vis_weights_accum = w if vis_weights_accum is None else (vis_weights_accum + w)
    vis_weights = vis_weights_accum / max(len(attns) - start_layer, 1)  # (num_vis,)

    if "cross_attn_weights" in aux and aux["cross_attn_weights"] is not None:
        # aux["cross_attn_weights"]: (1, heads, M, N_patches)
        q_to_patch = aux["cross_attn_weights"][0].float().mean(dim=0)  # (M, N_patches)
        patch_weights = vis_weights @ q_to_patch  # (N_patches,)
    else:
        patch_weights = vis_weights

    grid = int(math.isqrt(patch_weights.numel()))
    spatial = patch_weights[: grid * grid].reshape(grid, grid).cpu().numpy()

    gate_grid = None
    if "depth_gates" in aux and aux["depth_gates"] is not None:
        # (1, N_patches, 3) -> (grid, grid, 3)
        g = aux["depth_gates"][0].float().cpu().numpy()
        gate_grid = g[: grid * grid].reshape(grid, grid, -1)

    return spatial, gate_grid


def _sink_correct_and_normalize(
    raw_maps: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Remove image-invariant attention sink bias and normalize with 98th-percentile clipping."""
    if not raw_maps:
        return {}
    stack = np.stack(list(raw_maps.values()), axis=0)  # (K, G, G)
    mean_sink = stack.mean(axis=0)  # (G, G)
    corrected: Dict[str, np.ndarray] = {}
    for sid, m in raw_maps.items():
        # Subtract image-constant sink bias to isolate query-conditioned spatial focus
        delta = np.maximum(0.0, m - 0.90 * mean_sink)
        hi = float(np.percentile(delta, 98.5))
        if hi > 1e-8:
            norm = np.clip(delta / hi, 0.0, 1.0)
        else:
            m_hi = float(np.percentile(m, 95.0))
            norm = np.clip(m / max(m_hi, 1e-8), 0.0, 1.0)
        corrected[sid] = np.power(norm, 0.75)
    return corrected


def _upsample_heatmap(spatial_grid: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Bilinearly upsample (G, G) attention grid to (H, W)."""
    h, w = target_size
    t = torch.from_numpy(spatial_grid).float().unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
    return np.clip(up, 0.0, 1.0)


def generate_attention_visualizations(
    config_paths: List[str],
    num_examples: int = 12,
    output_dir: str | Path = "outputs/diagnostics/attention_maps",
) -> List[Dict[str, Any]]:
    """Generate per-example attention comparison panels and a summary grid figure."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_map = {load_config(p)["experiment_name"]: load_config(p) for p in config_paths}
    preds_map = {
        name: _load_predictions_map(Path(cfg["training"]["output_dir"]) / "test_predictions.jsonl")
        for name, cfg in cfg_map.items()
    }

    examples = select_qualitative_examples(
        mlp_preds=preds_map["mlp_2layer"],
        resampler_preds=preds_map["xattn_resampler"],
        multidepth_preds=preds_map["multidepth_connector"],
        num_examples=num_examples,
    )
    if not examples:
        print("No common examples found for attention map visualization.")
        return []

    print(f"Extracting eager-attention maps for {len(examples)} qualitative examples across 3 connectors...")
    first_cfg = next(iter(cfg_map.values()))
    image_processor = load_image_processor(first_cfg["model"]["vision_model_name"])

    # Compute heatmaps per model sequentially to keep VRAM usage low
    model_order = ["mlp_2layer", "xattn_resampler", "multidepth_connector"]
    heatmaps: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in model_order}
    depth_gates_maps: Dict[str, np.ndarray] = {}

    for model_name in model_order:
        cfg = cfg_map[model_name]
        ckpt = Path(cfg["training"]["output_dir"]) / "last_connector.pt"
        if not ckpt.exists():
            ckpt = Path(cfg["training"]["output_dir"]) / "best_connector.pt"

        vlm = FrozenBackboneVLM.from_config(
            cfg,
            attn_implementation="eager",
            gradient_checkpointing=False,
        ).to(device)
        vlm.connector.float()
        vlm.load_connector(str(ckpt), map_location=str(device))
        vlm.eval()

        for ex in examples:
            with Image.open(ex["image_path"]) as im:
                img = im.convert("RGB")
            spatial, gate_grid = extract_spatial_attention_map(
                vlm=vlm,
                image_processor=image_processor,
                image=img,
                prompt=ex["prompt"],
                device=device,
            )
            heatmaps[model_name][ex["id"]] = spatial
            if gate_grid is not None:
                depth_gates_maps[ex["id"]] = gate_grid

        del vlm
        torch.cuda.empty_cache()

    # Apply per-model sink-bias correction so query-specific visual grounding is clearly visible
    for model_name in model_order:
        heatmaps[model_name] = _sink_correct_and_normalize(heatmaps[model_name])

    pretty_names = {
        "mlp_2layer": "2-Layer MLP",
        "xattn_resampler": "XAttn Resampler",
        "multidepth_connector": "Multi-Depth (Ours)",
    }

    # Save individual 4-panel figures
    saved_meta: List[Dict[str, Any]] = []
    for idx, ex in enumerate(examples, start=1):
        with Image.open(ex["image_path"]) as im:
            img = im.convert("RGB")
        img_np = np.asarray(img)
        h, w = img_np.shape[:2]

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), dpi=150)
        axes[0].imshow(img_np)
        axes[0].set_title(f"Original ({ex['source']})\nGT: {ex['ground_truth'][:36]}", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        for col, m_name in enumerate(model_order, start=1):
            up = _upsample_heatmap(heatmaps[m_name][ex["id"]], (h, w))
            pred_info = ex["predictions"][m_name]
            mark = "OK" if pred_info["score"] >= 0.99 else "X"
            color = "#1b7837" if mark == "OK" else "#c51b7d"

            axes[col].imshow(img_np)
            axes[col].imshow(up, cmap="jet", alpha=0.48, vmin=0.0, vmax=1.0)
            axes[col].set_title(
                f"{pretty_names[m_name]}\n[{mark}] {pred_info['text'][:32]}",
                fontsize=9.5,
                color=color,
                fontweight="bold",
            )
            axes[col].axis("off")

        # Short question line as suptitle
        q_line = ex["prompt"].splitlines()[0].replace("Question: ", "").strip()
        if len(q_line) > 110:
            q_line = q_line[:107] + "..."
        fig.suptitle(f"[{ex['category']}] Q: {q_line}", fontsize=11, y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.93])

        fname = f"attn_{idx:02d}_{ex['id']}.png"
        fpath = out_dir / fname
        fig.savefig(fpath, bbox_inches="tight")
        plt.close(fig)

        saved_meta.append({**ex, "figure_path": str(fpath)})

    # Also build a compact 4-row showcase figure for README.md
    n_show = min(4, len(examples))
    fig, axes = plt.subplots(n_show, 4, figsize=(15.5, 3.8 * n_show), dpi=160)
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i in range(n_show):
        ex = examples[row_i]
        with Image.open(ex["image_path"]) as im:
            img_np = np.asarray(im.convert("RGB"))
        h, w = img_np.shape[:2]
        q_line = ex["prompt"].splitlines()[0].replace("Question: ", "").strip()
        if len(q_line) > 58:
            q_line = q_line[:55] + "..."

        axes[row_i, 0].imshow(img_np)
        axes[row_i, 0].set_title(f"Q: {q_line}\nGT: {ex['ground_truth'][:30]}", fontsize=8.8, fontweight="bold")
        axes[row_i, 0].axis("off")

        for col, m_name in enumerate(model_order, start=1):
            up = _upsample_heatmap(heatmaps[m_name][ex["id"]], (h, w))
            pred_info = ex["predictions"][m_name]
            mark = "✓" if pred_info["score"] >= 0.99 else "✗"
            color = "#1b7837" if mark == "✓" else "#b2182b"
            axes[row_i, col].imshow(img_np)
            axes[row_i, col].imshow(up, cmap="jet", alpha=0.48, vmin=0.0, vmax=1.0)
            axes[row_i, col].set_title(
                f"{pretty_names[m_name]}: {mark} {pred_info['text'][:24]}",
                fontsize=9.0,
                color=color,
                fontweight="bold",
            )
            axes[row_i, col].axis("off")

    fig.suptitle(
        "Qualitative Cross-Modal Attention Overlays (Sink-Corrected LLM-to-Patch Attention)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    showcase_path = Path("outputs/figures/attention_showcase.png")
    showcase_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(showcase_path, bbox_inches="tight")
    plt.close(fig)

    with open(out_dir / "selected_examples.json", "w", encoding="utf-8") as f:
        json.dump(saved_meta, f, indent=2)

    print(f"Saved {len(saved_meta)} attention panels to {out_dir} and showcase to {showcase_path}")
    return saved_meta
