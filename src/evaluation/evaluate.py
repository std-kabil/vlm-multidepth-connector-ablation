"""Evaluation script: greedy decoding & Fine-Grained Visual vs. High-Level Reasoning accuracy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.dataset import MultimodalVQADataset, VQAEvalCollator
from src.datasets.eval_buckets import score_prediction, summarize_bucket_metrics
from src.models.backbones import load_image_processor
from src.models.vlm import FrozenBackboneVLM
from src.training.trainer import load_config, set_seed


def evaluate_connector(
    config_path: str | Path,
    checkpoint_path: Optional[str | Path] = None,
    manifest_override: Optional[str | Path] = None,
    max_samples: Optional[int] = None,
    output_dir_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run greedy generation on held-out test set and compute split accuracies."""
    cfg = load_config(config_path)
    exp_name = cfg["experiment_name"]
    set_seed(int(cfg.get("seed", 42)))

    out_dir = Path(output_dir_override or cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(checkpoint_path) if checkpoint_path else (out_dir / "last_connector.pt")
    if not ckpt.exists():
        ckpt = out_dir / "best_connector.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"No connector checkpoint found at {ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Evaluating {exp_name} using {ckpt} on {device} ===")

    vlm = FrozenBackboneVLM.from_config(cfg, gradient_checkpointing=False).to(device)
    vlm.connector.float()
    vlm.load_connector(str(ckpt), map_location=str(device))
    vlm.eval()

    image_processor = load_image_processor(cfg["model"]["vision_model_name"])
    data_cfg = cfg["data"]
    eval_cfg = cfg.get("evaluation", {})
    manifest = manifest_override or data_cfg["test_manifest"]

    dataset = MultimodalVQADataset(
        manifest_path=manifest,
        data_root=data_cfg.get("data_root", "data"),
        max_samples=max_samples,
    )
    collator = VQAEvalCollator(
        image_processor=image_processor,
        tokenizer=vlm.tokenizer,
        max_prompt_length=int(data_cfg.get("max_prompt_length", 192)),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(eval_cfg.get("batch_size", 16)),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=True,
        collate_fn=collator,
    )

    max_new_tokens = int(eval_cfg.get("max_new_tokens", 32))
    predictions: List[Dict[str, Any]] = []

    for batch in tqdm(loader, desc=f"Eval {exp_name}"):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        preds = vlm.generate_answers(
            pixel_values=pixel_values,
            prompt_input_ids_list=batch["prompt_input_ids_list"],
            max_new_tokens=max_new_tokens,
        )
        for i, pred_text in enumerate(preds):
            gt = batch["answers"][i]
            aliases = batch["answer_aliases"][i]
            ans_type = batch["answer_types"][i]
            score = score_prediction(
                prediction=pred_text,
                ground_truth=gt,
                answer_type=ans_type,
                answer_aliases=aliases,
            )
            predictions.append(
                {
                    "id": batch["ids"][i],
                    "source": batch["sources"][i],
                    "category": batch["categories"][i],
                    "answer_type": ans_type,
                    "image_path": batch["image_paths"][i],
                    "prompt": batch["prompts"][i],
                    "ground_truth": gt,
                    "answer_aliases": aliases,
                    "prediction": pred_text,
                    "score": score,
                }
            )

    summary = summarize_bucket_metrics(predictions)
    summary["experiment_name"] = exp_name
    summary["checkpoint"] = str(ckpt)
    summary["trainable_params"] = vlm.connector.count_trainable_parameters()

    preds_path = out_dir / "test_predictions.jsonl"
    with open(preds_path, "w", encoding="utf-8") as f:
        for rec in predictions:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    metrics_path = out_dir / "eval_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fg = summary["buckets"].get("fine_grained_visual", {"accuracy": 0.0, "count": 0})
    hr = summary["buckets"].get("high_level_reasoning", {"accuracy": 0.0, "count": 0})
    ov = summary["overall"]
    print(
        f"[{exp_name}] Overall: {ov['accuracy'] * 100:.2f}% (n={ov['count']}) | "
        f"Fine-Grained Visual: {fg['accuracy'] * 100:.2f}% (n={fg['count']}) | "
        f"High-Level Reasoning: {hr['accuracy'] * 100:.2f}% (n={hr['count']})"
    )
    return summary
