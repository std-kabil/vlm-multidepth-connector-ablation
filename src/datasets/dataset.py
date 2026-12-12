"""PyTorch Dataset and DataCollator with strict -100 label masking on visual & prompt tokens."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


class MultimodalVQADataset(Dataset):
    """Loads unified JSONL VQA manifests and local images."""

    def __init__(
        self,
        manifest_path: str | Path,
        data_root: str | Path = "data",
        max_samples: Optional[int] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.samples: List[Dict[str, Any]] = []

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.samples.append(json.loads(line))
                if max_samples is not None and len(self.samples) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        img_path = self.data_root / rec["image_path"]
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        return {
            "id": rec["id"],
            "source": rec.get("source", "unknown"),
            "category": rec.get("category", "fine_grained_visual"),
            "answer_type": rec.get("answer_type", "open"),
            "image": image,
            "image_path": str(img_path),
            "prompt": rec["prompt"],
            "answer": rec["answer"],
            "answer_aliases": rec.get("answer_aliases", []),
        }


class VQATrainCollator:
    """Collates multimodal batches with exact -100 masking on prompt and padding tokens.

    Visual token -100 masking is prepended inside FrozenBackboneVLM.forward() because
    the number of visual tokens V depends on the connector (196 for MLP/MultiDepth, 64 for Resampler).
    """

    def __init__(
        self,
        image_processor: Any,
        tokenizer: Any,
        max_prompt_length: int = 192,
        max_answer_length: int = 48,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.max_answer_length = max_answer_length
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [item["image"] for item in batch]
        pixel_values = self.image_processor(images=images, return_tensors="pt")["pixel_values"]

        seq_ids_list: List[List[int]] = []
        seq_labels_list: List[List[int]] = []

        for item in batch:
            prompt_ids = self.tokenizer.encode(
                item["prompt"],
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_prompt_length,
            )
            # Leading space ensures clean BPE separation after "Answer:"
            answer_text = " " + item["answer"].strip()
            answer_ids = self.tokenizer.encode(
                answer_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_answer_length - 1,
            )
            answer_ids = answer_ids + [self.eos_token_id]

            full_ids = prompt_ids + answer_ids
            full_labels = ([-100] * len(prompt_ids)) + answer_ids

            seq_ids_list.append(full_ids)
            seq_labels_list.append(full_labels)

        max_len = max(len(s) for s in seq_ids_list)
        bsz = len(batch)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, (ids, labs) in enumerate(zip(seq_ids_list, seq_labels_list)):
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(labs, dtype=torch.long)

        return {
            "ids": [item["id"] for item in batch],
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class VQAEvalCollator:
    """Collates multimodal evaluation batches for batched greedy generation."""

    def __init__(
        self,
        image_processor: Any,
        tokenizer: Any,
        max_prompt_length: int = 192,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [item["image"] for item in batch]
        pixel_values = self.image_processor(images=images, return_tensors="pt")["pixel_values"]

        prompt_input_ids_list: List[List[int]] = []
        for item in batch:
            p_ids = self.tokenizer.encode(
                item["prompt"],
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_prompt_length,
            )
            prompt_input_ids_list.append(p_ids)

        return {
            "ids": [item["id"] for item in batch],
            "sources": [item["source"] for item in batch],
            "categories": [item["category"] for item in batch],
            "answer_types": [item["answer_type"] for item in batch],
            "prompts": [item["prompt"] for item in batch],
            "answers": [item["answer"] for item in batch],
            "answer_aliases": [item["answer_aliases"] for item in batch],
            "image_paths": [item["image_path"] for item in batch],
            "pixel_values": pixel_values,
            "prompt_input_ids_list": prompt_input_ids_list,
        }
