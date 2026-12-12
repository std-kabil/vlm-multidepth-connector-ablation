"""Generate comparison plots: training curves, split accuracy bars, and CKA/cosine heatmaps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


MODEL_ORDER = ["mlp_2layer", "xattn_resampler", "multidepth_connector"]
PRETTY_NAMES = {
    "mlp_2layer": "2-Layer MLP",
    "xattn_resampler": "XAttn Resampler",
    "multidepth_connector": "Multi-Depth (Ours)",
}
PALETTE = {
    "mlp_2layer": "#4c72b0",
    "xattn_resampler": "#dd8452",
    "multidepth_connector": "#2ca02c",
}


def plot_training_curves(
    outputs_root: str | Path = "outputs",
    save_path: str | Path = "outputs/figures/training_curves.png",
) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)

    for m_name in MODEL_ORDER:
        hist_path = Path(outputs_root) / m_name / "history.json"
        if not hist_path.exists():
            continue
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)

        t_steps = [e["step"] for e in hist["train_log"]]
        t_loss = [e["train_loss"] for e in hist["train_log"]]
        # Use full-validation points at epoch boundaries (consistent across ScienceQA + VQAv2 + TextVQA)
        full_vals = [e for e in hist["val_log"] if e.get("full_val")]
        if full_vals:
            v_steps = [e["step"] for e in full_vals]
            v_loss = [e["val_loss"] for e in full_vals]
        else:
            v_steps = [e["step"] for e in hist["val_log"]]
            v_loss = [e["val_loss"] for e in hist["val_log"]]

        label = f"{PRETTY_NAMES[m_name]} ({hist['trainable_params'] / 1e6:.2f}M)"
        axes[0].plot(t_steps, t_loss, label=label, color=PALETTE[m_name], linewidth=2.0)
        axes[1].plot(v_steps, v_loss, marker="o", markersize=6.0, label=label, color=PALETTE[m_name], linewidth=2.2)

    axes[0].set_title("Training Loss vs. Optimizer Steps", fontweight="bold")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(frameon=True)

    axes[1].set_title("Full Validation Loss (End of Epochs 1–3)", fontweight="bold")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Validation Cross-Entropy Loss")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves to {save_path}")


def plot_accuracy_comparison(
    eval_summary_path: str | Path = "outputs/eval_summary.json",
    save_path: str | Path = "outputs/figures/accuracy_comparison.png",
) -> None:
    with open(eval_summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    splits = ["Fine-Grained Visual", "High-Level Reasoning", "Overall"]
    x = np.arange(len(splits))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=160)
    for i, m_name in enumerate(MODEL_ORDER):
        if m_name not in summary:
            continue
        res = summary[m_name]
        vals = [
            res["buckets"].get("fine_grained_visual", {}).get("accuracy", 0.0) * 100.0,
            res["buckets"].get("high_level_reasoning", {}).get("accuracy", 0.0) * 100.0,
            res["overall"]["accuracy"] * 100.0,
        ]
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=f"{PRETTY_NAMES[m_name]} ({res['trainable_params'] / 1e6:.2f}M)",
            color=PALETTE[m_name],
            edgecolor="black",
            linewidth=0.6,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, min(100, max(75, ax.get_ylim()[1] + 8)))
    ax.set_title("Parameter-Matched Connector Ablation: Split VQA Accuracy", fontweight="bold")
    ax.legend(frameon=True, loc="upper left")

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved accuracy comparison chart to {save_path}")


def plot_cka_and_alignment(
    cka_path: str | Path = "outputs/diagnostics/cka_metrics.json",
    save_path: str | Path = "outputs/figures/cka_alignment_heatmap.png",
) -> None:
    with open(cka_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    sns.set_theme(style="white", context="paper", font_scale=1.1)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18.5, 5.6),
        dpi=160,
        gridspec_kw={"width_ratios": [1.25, 1.15, 1.05]},
    )

    # Panel A: Visual/Connector -> LLM Layers Linear CKA
    llm_cols = data["llm_layers"]
    row_keys = list(data["cka_visual_to_llm"].keys())
    row_labels = [PRETTY_NAMES.get(k, k.replace("_", " ")) for k in row_keys]
    col_labels = [c.replace("_", "\n") for c in llm_cols]
    mat_a = np.array([[data["cka_visual_to_llm"][r][c] for c in llm_cols] for r in row_keys])

    sns.heatmap(
        mat_a,
        ax=axes[0],
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=col_labels,
        yticklabels=row_labels,
        vmin=0.0,
        vmax=max(0.75, float(mat_a.max()) + 0.03),
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.85},
    )
    axes[0].set_yticklabels(row_labels, rotation=0, fontsize=10)
    axes[0].set_xticklabels(col_labels, rotation=0, fontsize=9.5)
    axes[0].set_title("(a) Linear CKA: Vision / Connector vs. LLM", fontweight="bold", fontsize=11.5, pad=10)

    # Panel B: ViT Depth Preservation (Connector -> ViT {4, 8, 12})
    vit_cols = [f"ViT_L{l}" for l in data["vision_layers"]]
    conn_keys = [m for m in MODEL_ORDER if m in data["cka_vit_to_connector"]]
    conn_labels = [PRETTY_NAMES[k] for k in conn_keys]
    mat_b = np.array([[data["cka_vit_to_connector"][c][v] for v in vit_cols] for c in conn_keys])

    sns.heatmap(
        mat_b,
        ax=axes[1],
        annot=True,
        fmt=".3f",
        cmap="magma",
        xticklabels=[v.replace("_", " ") for v in vit_cols],
        yticklabels=conn_labels,
        vmin=0.2,
        vmax=0.9,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.85},
    )
    axes[1].set_yticklabels(conn_labels, rotation=0, fontsize=10)
    axes[1].set_xticklabels([v.replace("_", " ") for v in vit_cols], rotation=0, fontsize=10)
    axes[1].set_title("(b) Linear CKA: Connector vs. ViT Depths", fontweight="bold", fontsize=11.5, pad=10)

    # Panel C: Bucket-Split CKA to LLM Final Layer (Fine-Grained vs High-Level Reasoning)
    cka_bucket = data.get("cka_by_bucket", {})
    final_llm_key = llm_cols[-1]
    c_names = [m for m in MODEL_ORDER if m in cka_bucket.get("fine_grained_visual", {})]
    x = np.arange(len(c_names))
    fg_vals = [cka_bucket["fine_grained_visual"][m][final_llm_key] for m in c_names]
    hr_vals = [cka_bucket["high_level_reasoning"][m][final_llm_key] for m in c_names]
    w = 0.34

    b1 = axes[2].bar(
        x - w / 2, fg_vals, w, label="Fine-Grained Visual", color="#2ca02c", edgecolor="black", linewidth=0.6
    )
    b2 = axes[2].bar(
        x + w / 2, hr_vals, w, label="High-Level Reasoning", color="#4c72b0", edgecolor="black", linewidth=0.6
    )
    for bar, val in zip(list(b1) + list(b2), fg_vals + hr_vals):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.015,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([PRETTY_NAMES[m] for m in c_names], rotation=12, ha="right", fontsize=10)
    axes[2].set_ylabel(f"Linear CKA to {final_llm_key.replace('_', ' ')}")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("(c) Bucket-Split CKA to LLM Final Layer", fontweight="bold", fontsize=11.5, pad=10)
    axes[2].legend(frameon=True, fontsize=9.0, loc="upper right")
    axes[2].grid(axis="y", alpha=0.35)

    fig.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.18, wspace=0.45)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved CKA & alignment figure to {save_path}")


def generate_all_plots(outputs_root: str | Path = "outputs") -> None:
    root = Path(outputs_root)
    plot_training_curves(root, root / "figures" / "training_curves.png")
    if (root / "eval_summary.json").exists():
        plot_accuracy_comparison(root / "eval_summary.json", root / "figures" / "accuracy_comparison.png")
    if (root / "diagnostics" / "cka_metrics.json").exists():
        plot_cka_and_alignment(root / "diagnostics" / "cka_metrics.json", root / "figures" / "cka_alignment_heatmap.png")
