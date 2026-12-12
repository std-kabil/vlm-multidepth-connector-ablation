"""Download, filter, normalize, and bucket ScienceQA (image subset) + 10k multimodal VQA subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from src.datasets.eval_buckets import classify_sample_bucket, normalize_answer


CHOICE_LETTERS = ["A", "B", "C", "D", "E", "F"]


def _save_image(image: Image.Image, dest: Path, max_side: int = 512) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = image.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BICUBIC)
    img.save(dest, format="JPEG", quality=90)


def _hash_bucket(key: str, mod: int) -> int:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % mod


def _format_scienceqa_prompt(question: str, choices: List[str], hint: str = "") -> str:
    choice_parts = [f"({CHOICE_LETTERS[i]}) {c}" for i, c in enumerate(choices)]
    choices_str = " ".join(choice_parts)
    hint_clean = (hint or "").strip()
    if hint_clean:
        return f"Context: {hint_clean}\nQuestion: {question.strip()}\nChoices: {choices_str}\nAnswer:"
    return f"Question: {question.strip()}\nChoices: {choices_str}\nAnswer:"


def prepare_scienceqa(data_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Download ScienceQA and filter strictly for examples with non-null images."""
    print("[1/3] Loading derek-thomas/ScienceQA (image subset)...")
    ds = load_dataset("derek-thomas/ScienceQA")
    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}

    for hf_split in ("train", "validation", "test"):
        out_split = "val" if hf_split == "validation" else hf_split
        img_dir = data_root / "images" / "scienceqa" / out_split
        img_dir.mkdir(parents=True, exist_ok=True)

        kept = 0
        for idx, row in enumerate(tqdm(ds[hf_split], desc=f"ScienceQA {hf_split}")):
            img = row.get("image")
            if img is None:
                continue
            choices = row.get("choices") or []
            ans_idx = row.get("answer")
            if not choices or ans_idx is None or ans_idx < 0 or ans_idx >= len(choices):
                continue

            sample_id = f"sqa_{out_split}_{idx:05d}"
            rel_img_path = f"images/scienceqa/{out_split}/{sample_id}.jpg"
            _save_image(img, data_root / rel_img_path)

            letter = CHOICE_LETTERS[ans_idx]
            ans_text = str(choices[ans_idx]).strip()
            canonical_answer = f"({letter}) {ans_text}"
            prompt = _format_scienceqa_prompt(row["question"], choices, row.get("hint", ""))

            meta = {
                "subject": row.get("subject", ""),
                "topic": row.get("topic", ""),
                "skill": row.get("skill", ""),
                "sqa_category": row.get("category", ""),
                "grade": row.get("grade", ""),
            }
            bucket = classify_sample_bucket("scienceqa", question=row["question"], metadata=meta)

            split_records[hf_split].append(
                {
                    "id": sample_id,
                    "source": "scienceqa",
                    "split": out_split,
                    "image_path": rel_img_path,
                    "prompt": prompt,
                    "answer": canonical_answer,
                    "answer_aliases": [canonical_answer, letter, ans_text],
                    "answer_type": "mcq",
                    "category": bucket,
                    "metadata": meta,
                }
            )
            kept += 1
        print(f"  ScienceQA {hf_split}: kept {kept:,d} image samples")

    return split_records["train"], split_records["validation"], split_records["test"]


def prepare_vqav2_subset(
    data_root: Path,
    n_train: int = 5000,
    n_val: int = 500,
    n_test: int = 500,
    max_per_image: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stream lmms-lab/VQAv2 validation split and partition cleanly by disjoint image_id."""
    print(f"[2/3] Streaming lmms-lab/VQAv2 ({n_train} train / {n_val} val / {n_test} test, disjoint image_ids)...")
    stream = load_dataset("lmms-lab/VQAv2", split="validation", streaming=True)

    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    test_recs: List[Dict[str, Any]] = []
    targets = {"train": n_train, "val": n_val, "test": n_test}
    buckets = {"train": train_recs, "val": val_recs, "test": test_recs}
    per_image_count: Dict[str, int] = defaultdict(int)

    pbar = tqdm(total=n_train + n_val + n_test, desc="VQAv2 subset")
    for row in stream:
        if all(len(buckets[k]) >= targets[k] for k in targets):
            break

        img = row.get("image")
        if img is None:
            continue
        img_id = str(row["image_id"])
        if per_image_count[img_id] >= max_per_image:
            continue

        # Assign split strictly by image_id hash so no image ever leaks across splits
        h = _hash_bucket(f"vqav2_{img_id}", 12)
        if h == 0:
            split = "val"
        elif h == 1:
            split = "test"
        else:
            split = "train"

        if len(buckets[split]) >= targets[split]:
            continue

        mc_ans = str(row.get("multiple_choice_answer") or "").strip()
        raw_answers = row.get("answers") or []
        aliases = [str(a["answer"]).strip() for a in raw_answers if isinstance(a, dict) and a.get("answer")]
        if not mc_ans and aliases:
            mc_ans = Counter(aliases).most_common(1)[0][0]
        if not mc_ans:
            continue

        q_id = str(row["question_id"])
        sample_id = f"vqav2_{q_id}"
        rel_img_path = f"images/vqav2/{img_id}.jpg"
        _save_image(img, data_root / rel_img_path)

        question = str(row["question"]).strip()
        prompt = f"Question: {question}\nAnswer:"

        buckets[split].append(
            {
                "id": sample_id,
                "source": "vqav2",
                "split": split,
                "image_path": rel_img_path,
                "prompt": prompt,
                "answer": mc_ans,
                "answer_aliases": aliases if aliases else [mc_ans],
                "answer_type": "open",
                "category": "fine_grained_visual",
                "metadata": {
                    "image_id": img_id,
                    "question_type": row.get("question_type", ""),
                    "vqa_answer_type": row.get("answer_type", ""),
                },
            }
        )
        per_image_count[img_id] += 1
        pbar.update(1)
    pbar.close()

    print(f"  VQAv2 collected: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")
    return train_recs, val_recs, test_recs


def _majority_answer(answers: List[str]) -> Optional[str]:
    clean = [str(a).strip() for a in answers if a and str(a).strip()]
    if not clean:
        return None
    norm_to_orig: Dict[str, str] = {}
    counts: Counter = Counter()
    for a in clean:
        na = normalize_answer(a)
        if not na:
            continue
        counts[na] += 1
        norm_to_orig.setdefault(na, a)
    if not counts:
        return None
    top_norm, _ = counts.most_common(1)[0]
    if top_norm in ("unanswerable", "unknown", "none", "cant tell", "cannot tell"):
        return None
    return norm_to_orig[top_norm]


def prepare_textvqa_subset(
    data_root: Path,
    n_train: int = 5000,
    n_val: int = 500,
    n_test: int = 500,
    max_per_image: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stream lmms-lab/textvqa train & validation splits (disjoint images)."""
    print(f"[3/3] Streaming lmms-lab/textvqa ({n_train} train / {n_val} val / {n_test} test)...")

    train_recs: List[Dict[str, Any]] = []
    per_img_train: Dict[str, int] = defaultdict(int)
    train_img_ids = set()

    train_stream = load_dataset("lmms-lab/textvqa", split="train", streaming=True)
    pbar = tqdm(total=n_train, desc="TextVQA train")
    for row in train_stream:
        if len(train_recs) >= n_train:
            break
        img = row.get("image")
        if img is None:
            continue
        img_id = str(row["image_id"])
        if per_img_train[img_id] >= max_per_image:
            continue
        answers = row.get("answers") or []
        canonical = _majority_answer(answers)
        if not canonical:
            continue

        q_id = str(row["question_id"])
        sample_id = f"textvqa_tr_{q_id}"
        rel_img_path = f"images/textvqa/{img_id}.jpg"
        _save_image(img, data_root / rel_img_path)

        question = str(row["question"]).strip()
        prompt = f"Question: {question}\nAnswer:"

        train_recs.append(
            {
                "id": sample_id,
                "source": "textvqa",
                "split": "train",
                "image_path": rel_img_path,
                "prompt": prompt,
                "answer": canonical,
                "answer_aliases": [str(a).strip() for a in answers if a is not None],
                "answer_type": "open",
                "category": "fine_grained_visual",
                "metadata": {"image_id": img_id},
            }
        )
        per_img_train[img_id] += 1
        train_img_ids.add(img_id)
        pbar.update(1)
    pbar.close()

    # Split TextVQA validation cleanly into val and test by disjoint image_id
    val_recs: List[Dict[str, Any]] = []
    test_recs: List[Dict[str, Any]] = []
    per_img_eval: Dict[str, int] = defaultdict(int)

    val_stream = load_dataset("lmms-lab/textvqa", split="validation", streaming=True)
    pbar = tqdm(total=n_val + n_test, desc="TextVQA val/test")
    for row in val_stream:
        if len(val_recs) >= n_val and len(test_recs) >= n_test:
            break
        img = row.get("image")
        if img is None:
            continue
        img_id = str(row["image_id"])
        if img_id in train_img_ids or per_img_eval[img_id] >= max_per_image:
            continue

        split = "val" if _hash_bucket(f"textvqa_{img_id}", 2) == 0 else "test"
        target_list = val_recs if split == "val" else test_recs
        target_limit = n_val if split == "val" else n_test
        if len(target_list) >= target_limit:
            continue

        answers = row.get("answers") or []
        canonical = _majority_answer(answers)
        if not canonical:
            continue

        q_id = str(row["question_id"])
        sample_id = f"textvqa_{split}_{q_id}"
        rel_img_path = f"images/textvqa/{img_id}.jpg"
        _save_image(img, data_root / rel_img_path)

        question = str(row["question"]).strip()
        prompt = f"Question: {question}\nAnswer:"

        target_list.append(
            {
                "id": sample_id,
                "source": "textvqa",
                "split": split,
                "image_path": rel_img_path,
                "prompt": prompt,
                "answer": canonical,
                "answer_aliases": [str(a).strip() for a in answers if a is not None],
                "answer_type": "open",
                "category": "fine_grained_visual",
                "metadata": {"image_id": img_id},
            }
        )
        per_img_eval[img_id] += 1
        pbar.update(1)
    pbar.close()

    print(f"  TextVQA collected: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")
    return train_recs, val_recs, test_recs


def _write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _split_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "total": len(records),
        "by_source": dict(Counter(r["source"] for r in records)),
        "by_category": dict(Counter(r["category"] for r in records)),
    }


def prepare_all_datasets(
    data_root: str | Path = "data",
    vqav2_train: int = 5000,
    textvqa_train: int = 5000,
    eval_per_vqa_split: int = 500,
) -> Dict[str, Any]:
    root = Path(data_root)
    manifests_dir = root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    sqa_tr, sqa_va, sqa_te = prepare_scienceqa(root)
    vqa_tr, vqa_va, vqa_te = prepare_vqav2_subset(
        root, n_train=vqav2_train, n_val=eval_per_vqa_split, n_test=eval_per_vqa_split
    )
    txt_tr, txt_va, txt_te = prepare_textvqa_subset(
        root, n_train=textvqa_train, n_val=eval_per_vqa_split, n_test=eval_per_vqa_split
    )

    train_all = sqa_tr + vqa_tr + txt_tr
    val_all = sqa_va + vqa_va + txt_va
    test_all = sqa_te + vqa_te + txt_te

    _write_jsonl(train_all, manifests_dir / "train.jsonl")
    _write_jsonl(val_all, manifests_dir / "val.jsonl")
    _write_jsonl(test_all, manifests_dir / "test.jsonl")

    stats = {
        "train": _split_stats(train_all),
        "val": _split_stats(val_all),
        "test": _split_stats(test_all),
    }
    with open(manifests_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n=== Dataset Preparation Complete ===")
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ScienceQA + 10k VQA multimodal dataset.")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--vqav2-train", type=int, default=5000)
    parser.add_argument("--textvqa-train", type=int, default=5000)
    parser.add_argument("--eval-per-vqa-split", type=int, default=500)
    args = parser.parse_args()
    prepare_all_datasets(
        data_root=args.data_root,
        vqav2_train=args.vqav2_train,
        textvqa_train=args.textvqa_train,
        eval_per_vqa_split=args.eval_per_vqa_split,
    )


if __name__ == "__main__":
    main()
