"""Layer-wise representation alignment diagnostics: Linear CKA, Cosine Similarity, and Depth Gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.dataset import MultimodalVQADataset, VQAEvalCollator
from src.models.backbones import load_image_processor
from src.models.vlm import FrozenBackboneVLM
from src.training.trainer import load_config, set_seed


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute Linear CKA between X (n, d1) and Y (n, d2) with sample-mean centering.

    CKA(X, Y) = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    # Efficient formulation: ||Y^T X||_F^2 = ||X^T Y||_F^2, invariant to d1, d2
    xty = Xc.T @ Yc
    xtx = Xc.T @ Xc
    yty = Yc.T @ Yc

    num = float(np.sum(xty * xty))
    den = float(np.linalg.norm(xtx, ord="fro") * np.linalg.norm(yty, ord="fro"))
    if den < 1e-12:
        return 0.0
    return num / den


def mean_pairwise_cosine(X: np.ndarray, Y: np.ndarray) -> Tuple[float, float]:
    """Compute matched-pair mean cosine similarity and unmatched-pair baseline."""
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
    Y_t = torch.from_numpy(np.asarray(Y, dtype=np.float32))
    X_n = F.normalize(X_t, dim=-1)
    Y_n = F.normalize(Y_t, dim=-1)
    sim_mat = X_n @ Y_n.T  # (n, n)
    n = sim_mat.shape[0]
    matched = float(torch.diag(sim_mat).mean().item())
    if n > 1:
        off_diag_sum = float(sim_mat.sum().item() - torch.diag(sim_mat).sum().item())
        unmatched = off_diag_sum / (n * (n - 1))
    else:
        unmatched = 0.0
    return matched, unmatched


def _select_stratified_indices(dataset: MultimodalVQADataset, n_samples: int, seed: int = 42) -> List[int]:
    rng = np.random.default_rng(seed)
    fg_idx = [i for i, s in enumerate(dataset.samples) if s.get("category") == "fine_grained_visual"]
    hr_idx = [i for i, s in enumerate(dataset.samples) if s.get("category") == "high_level_reasoning"]

    half = n_samples // 2
    n_fg = min(len(fg_idx), half)
    n_hr = min(len(hr_idx), n_samples - n_fg)
    if n_fg + n_hr < n_samples:
        rem = n_samples - (n_fg + n_hr)
        if len(fg_idx) - n_fg >= rem:
            n_fg += rem
        else:
            n_hr = min(len(hr_idx), n_hr + rem)

    chosen_fg = rng.choice(fg_idx, size=n_fg, replace=False).tolist() if n_fg > 0 else []
    chosen_hr = rng.choice(hr_idx, size=n_hr, replace=False).tolist() if n_hr > 0 else []
    chosen = sorted(chosen_fg + chosen_hr)
    return chosen


@torch.no_grad()
def run_cka_diagnostics(
    config_paths: List[str],
    n_samples: int = 500,
    output_path: str | Path = "outputs/diagnostics/cka_metrics.json",
) -> Dict[str, Any]:
    """Compute Linear CKA and Cosine Similarity across ViT layers, connectors, and LLM layers."""
    first_cfg = load_config(config_paths[0])
    set_seed(int(first_cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = first_cfg["data"]
    full_dataset = MultimodalVQADataset(
        manifest_path=data_cfg["test_manifest"],
        data_root=data_cfg.get("data_root", "data"),
    )
    selected_indices = _select_stratified_indices(full_dataset, n_samples=min(n_samples, len(full_dataset)), seed=42)
    subset_samples = [full_dataset.samples[i] for i in selected_indices]
    categories = [s.get("category", "fine_grained_visual") for s in subset_samples]

    # Build a lightweight subset dataset
    subset_ds = MultimodalVQADataset.__new__(MultimodalVQADataset)
    subset_ds.manifest_path = full_dataset.manifest_path
    subset_ds.data_root = full_dataset.data_root
    subset_ds.samples = subset_samples

    image_processor = load_image_processor(first_cfg["model"]["vision_model_name"])
    vlm_base = FrozenBackboneVLM.from_config(first_cfg, gradient_checkpointing=False).to(device)
    vlm_base.eval()

    collator = VQAEvalCollator(
        image_processor=image_processor,
        tokenizer=vlm_base.tokenizer,
        max_prompt_length=int(data_cfg.get("max_prompt_length", 192)),
    )
    loader = DataLoader(subset_ds, batch_size=16, shuffle=False, num_workers=2, collate_fn=collator)

    vision_layers = list(first_cfg["model"].get("vision_layers", [4, 8, 12]))
    n_llm_layers = int(vlm_base.llm.config.num_hidden_layers)
    llm_layer_map = {
        "LLM_L0_Embed": 0,
        f"LLM_L{n_llm_layers // 2}_Mid": n_llm_layers // 2,
        f"LLM_L{n_llm_layers}_Final": n_llm_layers,
    }

    # Step 1: Extract frozen ViT multi-depth features and frozen LLM text representations once
    raw_vit_pooled: Dict[int, List[np.ndarray]] = {l: [] for l in vision_layers}
    llm_text_pooled: Dict[str, List[np.ndarray]] = {k: [] for k in llm_layer_map}

    print(f"Extracting frozen ViT & LLM representations for {len(subset_ds)} paired samples...")
    tokenizer = vlm_base.tokenizer
    for batch in tqdm(loader, desc="Backbone features"):
        pixel_values = batch["pixel_values"].to(device)
        vit_feats = vlm_base.vision_encoder(pixel_values, layer_indices=vision_layers)
        for l_idx, feat in zip(vision_layers, vit_feats):
            pooled = feat.float().mean(dim=1).cpu().numpy()  # (B, d_v)
            raw_vit_pooled[l_idx].append(pooled)

        # Pair text: question + ground-truth answer
        paired_texts = [f"{p} {a}".strip() for p, a in zip(batch["prompts"], batch["answers"])]
        tok = tokenizer(
            paired_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=224,
        ).to(device)
        llm_out = vlm_base.llm(
            input_ids=tok["input_ids"],
            attention_mask=tok["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        mask = tok["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        for label, layer_i in llm_layer_map.items():
            h = llm_out.hidden_states[layer_i].float()
            pooled_txt = ((h * mask).sum(dim=1) / denom).cpu().numpy()
            llm_text_pooled[label].append(pooled_txt)

    vit_mats = {f"ViT_L{l}": np.concatenate(chunks, axis=0) for l, chunks in raw_vit_pooled.items()}
    llm_mats = {k: np.concatenate(chunks, axis=0) for k, chunks in llm_text_pooled.items()}

    # Free base model before iterating connectors
    del vlm_base
    torch.cuda.empty_cache()

    # Step 2: Extract projected visual embeddings for each trained connector
    conn_mats: Dict[str, np.ndarray] = {}
    depth_gate_stats: Dict[str, Any] = {}

    for cfg_path in config_paths:
        cfg = load_config(cfg_path)
        exp_name = cfg["experiment_name"]
        out_dir = Path(cfg["training"]["output_dir"])
        ckpt = out_dir / "last_connector.pt"
        if not ckpt.exists():
            ckpt = out_dir / "best_connector.pt"

        vlm = FrozenBackboneVLM.from_config(cfg, gradient_checkpointing=False).to(device)
        vlm.connector.float()
        vlm.load_connector(str(ckpt), map_location=str(device))
        vlm.eval()

        proj_chunks: List[np.ndarray] = []
        gate_chunks: List[np.ndarray] = []

        for batch in tqdm(loader, desc=f"Connector {exp_name}"):
            pixel_values = batch["pixel_values"].to(device)
            vis_embeds, aux = vlm.encode_images(pixel_values, return_aux=True)
            proj_chunks.append(vis_embeds.float().mean(dim=1).cpu().numpy())
            if "depth_gates" in aux:
                # Mean gate per image across patches -> (B, num_depths)
                gate_chunks.append(aux["depth_gates"].float().mean(dim=1).cpu().numpy())

        conn_mats[exp_name] = np.concatenate(proj_chunks, axis=0)

        if gate_chunks:
            gates_all = np.concatenate(gate_chunks, axis=0)  # (N, 3)
            cat_arr = np.array(categories)
            fg_mask = cat_arr == "fine_grained_visual"
            hr_mask = cat_arr == "high_level_reasoning"
            depth_gate_stats[exp_name] = {
                "layers": vision_layers,
                "overall_mean": gates_all.mean(axis=0).tolist(),
                "overall_std": gates_all.std(axis=0).tolist(),
                "fine_grained_mean": gates_all[fg_mask].mean(axis=0).tolist() if fg_mask.any() else [],
                "high_level_reasoning_mean": gates_all[hr_mask].mean(axis=0).tolist() if hr_mask.any() else [],
            }

        del vlm
        torch.cuda.empty_cache()

    # Step 3: Compute Linear CKA matrices & Cosine Similarity
    all_visual_sources: Dict[str, np.ndarray] = {}
    all_visual_sources.update(vit_mats)
    all_visual_sources.update(conn_mats)

    cka_vis_to_llm: Dict[str, Dict[str, float]] = {}
    for v_name, v_mat in all_visual_sources.items():
        cka_vis_to_llm[v_name] = {}
        for t_name, t_mat in llm_mats.items():
            cka_vis_to_llm[v_name][t_name] = round(linear_cka(v_mat, t_mat), 5)

    # Connector retention of early/mid/final ViT layers
    cka_vit_to_conn: Dict[str, Dict[str, float]] = {}
    for c_name, c_mat in conn_mats.items():
        cka_vit_to_conn[c_name] = {}
        for v_name, v_mat in vit_mats.items():
            cka_vit_to_conn[c_name][v_name] = round(linear_cka(c_mat, v_mat), 5)

    # Split CKA by bucket (Fine-Grained vs High-Level Reasoning) for Connector -> LLM
    cat_arr = np.array(categories)
    cka_by_bucket: Dict[str, Dict[str, Dict[str, float]]] = {}
    for bucket in ("fine_grained_visual", "high_level_reasoning"):
        mask = cat_arr == bucket
        if mask.sum() < 10:
            continue
        cka_by_bucket[bucket] = {}
        for c_name, c_mat in conn_mats.items():
            cka_by_bucket[bucket][c_name] = {
                t_name: round(linear_cka(c_mat[mask], t_mat[mask]), 5)
                for t_name, t_mat in llm_mats.items()
            }

    # Cosine similarity between mean-pooled projected visual tokens and LLM input text embeddings (L0)
    llm_l0 = llm_mats["LLM_L0_Embed"]
    cosine_sim: Dict[str, Dict[str, float]] = {}
    for c_name, c_mat in conn_mats.items():
        matched, unmatched = mean_pairwise_cosine(c_mat, llm_l0)
        cosine_sim[c_name] = {
            "matched_cosine": round(matched, 5),
            "unmatched_cosine": round(unmatched, 5),
            "alignment_gap": round(matched - unmatched, 5),
        }

    results = {
        "n_samples": len(subset_ds),
        "n_fine_grained": int((cat_arr == "fine_grained_visual").sum()),
        "n_high_level_reasoning": int((cat_arr == "high_level_reasoning").sum()),
        "vision_layers": vision_layers,
        "llm_layers": list(llm_layer_map.keys()),
        "cka_visual_to_llm": cka_vis_to_llm,
        "cka_vit_to_connector": cka_vit_to_conn,
        "cka_by_bucket": cka_by_bucket,
        "cosine_similarity_to_llm_l0": cosine_sim,
        "multidepth_gate_stats": depth_gate_stats,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved CKA & cosine alignment metrics to {out_path}")
    return results
