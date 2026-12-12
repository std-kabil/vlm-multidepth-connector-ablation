"""Bridge-only training loop and 1-batch overfit sanity check for frozen-backbone VLMs."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from src.datasets.dataset import MultimodalVQADataset, VQATrainCollator
from src.models.backbones import load_image_processor
from src.models.vlm import FrozenBackboneVLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate_val_loss(
    vlm: FrozenBackboneVLM,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> float:
    vlm.eval()
    total_loss = 0.0
    total_tokens = 0

    for step, batch in enumerate(val_loader):
        if max_batches is not None and step >= max_batches:
            break
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        outputs = vlm(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        # Weight batch loss by number of supervised answer tokens
        n_sup = int((labels != -100).sum().item())
        if n_sup > 0:
            total_loss += float(outputs.loss.item()) * n_sup
            total_tokens += n_sup

    vlm.train()
    return total_loss / max(total_tokens, 1)


def run_overfit_sanity_check(
    config_path: str | Path,
    batch_size: int = 8,
    steps: int = 80,
    lr: Optional[float] = None,
) -> Dict[str, Any]:
    """Fit a small batch and verify that only the connector receives gradients."""
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vlm = FrozenBackboneVLM.from_config(cfg).to(device)
    # Keep trainable connector master weights in fp32 for clean optimizer precision
    vlm.connector.float()
    vlm.train()

    image_processor = load_image_processor(cfg["model"]["vision_model_name"])
    data_cfg = cfg["data"]
    dataset = MultimodalVQADataset(
        manifest_path=data_cfg["train_manifest"],
        data_root=data_cfg.get("data_root", "data"),
        max_samples=batch_size,
    )
    collator = VQATrainCollator(
        image_processor=image_processor,
        tokenizer=vlm.tokenizer,
        max_prompt_length=int(data_cfg.get("max_prompt_length", 192)),
        max_answer_length=int(data_cfg.get("max_answer_length", 48)),
    )
    batch = collator([dataset[i] for i in range(len(dataset))])

    # Verify -100 masking on prompt and padding tokens
    labels = batch["labels"]
    attention_mask = batch["attention_mask"]
    n_masked = int((labels == -100).sum().item())
    n_supervised = int((labels != -100).sum().item())
    assert n_masked > 0 and n_supervised > 0, "Invalid label masking: expected both masked and supervised tokens."
    assert torch.all(labels[attention_mask == 0] == -100), "Padding tokens must have label -100!"

    pixel_values = batch["pixel_values"].to(device)
    input_ids = batch["input_ids"].to(device)
    attention_mask = attention_mask.to(device)
    labels = labels.to(device)

    use_lr = lr if lr is not None else float(cfg["training"]["learning_rate"])
    optimizer = torch.optim.AdamW(
        vlm.connector.parameters(),
        lr=use_lr,
        betas=tuple(cfg["training"].get("betas", [0.9, 0.999])),
        weight_decay=0.0,
    )

    losses: List[float] = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        outputs = vlm(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        loss.backward()

        if step == 1:
            # Verify gradients flow ONLY to connector and NOT to frozen ViT/LLM
            conn_grads = [p.grad for p in vlm.connector.parameters() if p.grad is not None]
            assert len(conn_grads) == sum(1 for _ in vlm.connector.parameters()), (
                "Not all connector parameters received gradients!"
            )
            conn_grad_norm = math.sqrt(sum(float(g.detach().float().pow(2).sum().item()) for g in conn_grads))
            assert conn_grad_norm > 0.0, "Connector gradient norm is zero!"
            for p in vlm.vision_encoder.parameters():
                assert p.grad is None, "Frozen vision encoder unexpectedly received gradients!"
            for p in vlm.llm.parameters():
                assert p.grad is None, "Frozen LLM unexpectedly received gradients!"

        torch.nn.utils.clip_grad_norm_(vlm.connector.parameters(), 1.0)
        optimizer.step()

        loss_val = float(loss.item())
        losses.append(loss_val)
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"[Overfit {cfg['experiment_name']}] step {step:3d}/{steps} | loss = {loss_val:.4f}")

    result = {
        "experiment_name": cfg["experiment_name"],
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "n_masked_tokens": n_masked,
        "n_supervised_tokens": n_supervised,
        "passed": losses[-1] < 0.15,
    }
    print(f"Sanity check summary: {json.dumps(result, indent=2)}")
    del vlm, optimizer, pixel_values, input_ids, attention_mask, labels
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert result["passed"], f"Overfit check failed: final loss {losses[-1]:.4f} >= 0.15"
    return result


def train_connector(
    config_path: str | Path,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Train a single connector variant with frozen ViT and frozen Qwen2.5 LLM."""
    cfg = load_config(config_path)
    exp_name = cfg["experiment_name"]
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save a copy of the exact config used
    with open(output_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training {exp_name} on {device} (seed={seed}) ===")

    vlm = FrozenBackboneVLM.from_config(cfg).to(device)
    # Train connector in fp32 master weights while ViT + LLM stay in bfloat16
    vlm.connector.float()
    vlm.train()

    trainable_params = vlm.connector.count_trainable_parameters()
    total_params = sum(p.numel() for p in vlm.parameters())
    print(f"Total params: {total_params:,d} | Trainable connector params: {trainable_params:,d}")

    image_processor = load_image_processor(cfg["model"]["vision_model_name"])
    train_dataset = MultimodalVQADataset(
        manifest_path=data_cfg["train_manifest"],
        data_root=data_cfg.get("data_root", "data"),
        max_samples=max_train_samples,
    )
    val_dataset = MultimodalVQADataset(
        manifest_path=data_cfg["val_manifest"],
        data_root=data_cfg.get("data_root", "data"),
        max_samples=max_val_samples,
    )

    collator = VQATrainCollator(
        image_processor=image_processor,
        tokenizer=vlm.tokenizer,
        max_prompt_length=int(data_cfg.get("max_prompt_length", 192)),
        max_answer_length=int(data_cfg.get("max_answer_length", 48)),
    )

    batch_size = int(train_cfg["per_device_batch_size"])
    grad_accum = int(train_cfg["grad_accum_steps"])
    num_workers = int(data_cfg.get("num_workers", 4))

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=collator,
        generator=g,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        collate_fn=collator,
        drop_last=False,
    )

    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = int(float(train_cfg.get("warmup_ratio", 0.05)) * total_opt_steps)

    optimizer = torch.optim.AdamW(
        vlm.connector.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    log_steps = int(train_cfg.get("log_steps", 25))
    eval_steps = int(train_cfg.get("eval_steps", 200))

    print(
        f"Train samples: {len(train_dataset):,d} | Val samples: {len(val_dataset):,d} | "
        f"Eff batch: {batch_size * grad_accum} | Epochs: {epochs} | Opt steps: {total_opt_steps} (warmup {warmup_steps})"
    )

    history: Dict[str, Any] = {
        "experiment_name": exp_name,
        "trainable_params": trainable_params,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "epochs": epochs,
        "total_opt_steps": total_opt_steps,
        "train_log": [],
        "val_log": [],
    }

    # Initial validation loss before training (step 0)
    init_val_loss = evaluate_val_loss(vlm, val_loader, device, max_batches=40)
    history["val_log"].append({"step": 0, "epoch": 0.0, "val_loss": init_val_loss})
    print(f"[{exp_name}] step    0 | initial val_loss = {init_val_loss:.4f}")

    best_val_loss = float("inf")
    global_step = 0
    running_loss = 0.0
    running_count = 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        vlm.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_micro = 0

        pbar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"{exp_name} Ep {epoch}/{epochs}",
            leave=True,
        )

        for micro_step, batch in pbar:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            outputs = vlm(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            # Account for potentially smaller last accumulation window
            is_last_batch = micro_step == len(train_loader)
            is_step_boundary = (micro_step % grad_accum == 0) or is_last_batch

            denom = grad_accum
            if is_last_batch and (len(train_loader) % grad_accum != 0):
                denom = len(train_loader) % grad_accum

            (loss / denom).backward()
            accum_loss += float(loss.item())
            accum_micro += 1

            if is_step_boundary:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(vlm.connector.parameters(), max_grad_norm).item()
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_loss = accum_loss / max(accum_micro, 1)
                running_loss += step_loss
                running_count += 1
                accum_loss = 0.0
                accum_micro = 0

                lr_now = float(scheduler.get_last_lr()[0])
                pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{lr_now:.2e}")

                if global_step % log_steps == 0 or global_step == 1 or global_step == total_opt_steps:
                    avg_loss = running_loss / max(running_count, 1)
                    elapsed = time.time() - start_time
                    epoch_frac = (epoch - 1) + micro_step / len(train_loader)
                    entry = {
                        "step": global_step,
                        "epoch": round(epoch_frac, 4),
                        "train_loss": round(avg_loss, 5),
                        "lr": lr_now,
                        "grad_norm": round(grad_norm, 4),
                        "elapsed_sec": round(elapsed, 1),
                    }
                    history["train_log"].append(entry)
                    running_loss = 0.0
                    running_count = 0

                if eval_steps > 0 and global_step % eval_steps == 0 and global_step < total_opt_steps:
                    val_loss = evaluate_val_loss(vlm, val_loader, device, max_batches=50)
                    epoch_frac = (epoch - 1) + micro_step / len(train_loader)
                    history["val_log"].append(
                        {"step": global_step, "epoch": round(epoch_frac, 4), "val_loss": round(val_loss, 5)}
                    )
                    print(f"\n[{exp_name}] step {global_step:4d} | val_slice_loss = {val_loss:.4f}")

        # Full validation at end of each epoch
        epoch_val_loss = evaluate_val_loss(vlm, val_loader, device, max_batches=None)
        history["val_log"].append(
            {"step": global_step, "epoch": float(epoch), "val_loss": round(epoch_val_loss, 5), "full_val": True}
        )
        print(f"[{exp_name}] End of epoch {epoch}/{epochs} | full val_loss = {epoch_val_loss:.4f}")
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            vlm.save_connector(
                str(output_dir / "best_connector.pt"),
                extra_meta={"step": global_step, "epoch": float(epoch), "val_loss": epoch_val_loss},
            )

        # Persist history after every epoch
        with open(output_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    total_time = time.time() - start_time
    history["best_val_loss"] = best_val_loss
    history["total_train_sec"] = round(total_time, 1)

    vlm.save_connector(
        str(output_dir / "last_connector.pt"),
        extra_meta={"step": global_step, "epoch": float(epochs), "best_val_loss": best_val_loss},
    )
    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"=== Finished {exp_name} in {total_time / 60:.2f} min | best_val_loss = {best_val_loss:.4f} ===")
    return history
