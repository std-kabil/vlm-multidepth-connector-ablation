"""Evaluation split bucketing (Fine-Grained Visual vs. High-Level Reasoning) and accuracy metrics."""

from __future__ import annotations

import re
import string
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple


FINE_GRAINED_KEYWORDS = (
    "color",
    "colour",
    "how many",
    "count",
    "left of",
    "right of",
    "above",
    "below",
    "next to",
    "behind",
    "in front of",
    "top",
    "bottom",
    "what does the sign",
    "what is written",
    "read",
    "text",
    "word",
    "letter",
    "number on",
    "shape",
    "size",
    "wearing",
    "holding",
    "map",
    "identify",
    "which state",
    "which country",
    "which continent",
    "which ocean",
    "select the",
    "look at the",
    "label",
    "highlighted",
    "shown in the picture",
    "shown in the image",
)

REASONING_KEYWORDS = (
    "why",
    "cause",
    "effect",
    "because",
    "predict",
    "infer",
    "conclude",
    "hypothesis",
    "experiment",
    "force",
    "energy",
    "gravity",
    "photosynthesis",
    "ecosystem",
    "food web",
    "food chain",
    "adaptation",
    "heredity",
    "genetics",
    "chemical",
    "physical change",
    "thermal",
    "temperature",
    "kinetic",
    "potential",
    "circuit",
    "magnet",
    "compare",
    "likely",
    "most likely",
    "best explains",
    "result of",
    "change in",
    "increase",
    "decrease",
)

FINE_GRAINED_SQA_SKILLS = (
    "identify",
    "map",
    "state",
    "country",
    "continent",
    "ocean",
    "region",
    "count",
    "read a",
    "interpret a",
    "use a",
    "select",
    "name the",
)

REASONING_SQA_TOPICS = (
    "physics",
    "chemistry",
    "biology",
    "science-and-engineering-practices",
    "earth-science",
    "economics",
    "civics",
)


def classify_scienceqa_bucket(
    question: str,
    subject: str = "",
    topic: str = "",
    skill: str = "",
    category: str = "",
) -> str:
    """Classify a ScienceQA image question into 'fine_grained_visual' or 'high_level_reasoning'.

    Visual-lookup questions (geography maps, direct visual identification, reading labels/charts)
    are assigned to 'fine_grained_visual'. Conceptual science, cause-and-effect, and diagram
    inference questions are assigned to 'high_level_reasoning'.
    """
    q_low = (question or "").lower()
    skill_low = (skill or "").lower()
    topic_low = (topic or "").lower()
    cat_low = (category or "").lower()
    subj_low = (subject or "").lower()

    # Explicit reasoning cues take precedence when asking conceptual / causal questions
    if any(kw in q_low for kw in REASONING_KEYWORDS):
        return "high_level_reasoning"

    # Geography map lookup & direct visual identification skills -> fine-grained visual
    if topic_low == "geography" or "geography" in cat_low or "map" in skill_low:
        return "fine_grained_visual"

    if any(kw in q_low for kw in FINE_GRAINED_KEYWORDS):
        # Unless it is clearly a conceptual physics/chemistry/biology reasoning item
        if topic_low not in ("physics", "chemistry", "biology"):
            return "fine_grained_visual"

    if any(kw in skill_low for kw in FINE_GRAINED_SQA_SKILLS) and subj_low != "natural science":
        return "fine_grained_visual"

    # Natural science (physics, chemistry, biology, earth science) & conceptual questions -> reasoning
    if topic_low in REASONING_SQA_TOPICS or subj_low == "natural science":
        return "high_level_reasoning"

    return "high_level_reasoning"


def classify_sample_bucket(source: str, question: str = "", metadata: Optional[Dict[str, Any]] = None) -> str:
    """Assign any unified sample to 'fine_grained_visual' or 'high_level_reasoning'."""
    src = source.lower()
    if src in ("gqa", "textvqa", "vqav2", "ocrvqa"):
        return "fine_grained_visual"
    if src == "scienceqa":
        meta = metadata or {}
        return classify_scienceqa_bucket(
            question=question,
            subject=meta.get("subject", ""),
            topic=meta.get("topic", ""),
            skill=meta.get("skill", ""),
            category=meta.get("sqa_category", ""),
        )
    q_low = question.lower()
    if any(kw in q_low for kw in FINE_GRAINED_KEYWORDS):
        return "fine_grained_visual"
    return "high_level_reasoning"


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_MCQ_LETTER_RE = re.compile(r"^\s*\(?([A-Fa-f])\)?(?:\s|$|[:.)])")


def normalize_answer(text: str) -> str:
    """Normalize short VQA answers (lowercase, strip articles/punctuation/extra spaces)."""
    if text is None:
        return ""
    s = str(text).strip().lower()
    # Keep only first line if the model emitted extra lines
    if "\n" in s:
        s = s.splitlines()[0].strip()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    s = " ".join(s.split())
    return s


def extract_mcq_letter(text: str) -> Optional[str]:
    """Extract leading choice letter A-F from strings like '(B) photosynthesis' or 'B'."""
    if not text:
        return None
    m = _MCQ_LETTER_RE.match(text.strip())
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\(([A-Fa-f])\)", text)
    if m2:
        return m2.group(1).upper()
    return None


def score_prediction(
    prediction: str,
    ground_truth: str,
    answer_type: str = "open",
    answer_aliases: Optional[Sequence[str]] = None,
) -> float:
    """Compute sample accuracy in [0.0, 1.0].

    - For 'mcq': matches extracted choice letter OR normalized choice text.
    - For 'open': normalized exact match against canonical answer or any annotator alias;
      for multi-annotator VQA lists (>=3 aliases), computes standard VQA soft score
      min(matches / 3, 1.0) if the list contains duplicate annotator votes, else exact match.
    """
    pred_raw = (prediction or "").strip()
    pred_norm = normalize_answer(pred_raw)

    if answer_type == "mcq":
        gt_letter = extract_mcq_letter(ground_truth)
        pred_letter = extract_mcq_letter(pred_raw)
        if gt_letter and pred_letter:
            return 1.0 if pred_letter == gt_letter else 0.0
        # Fallback: match normalized choice text
        gt_text_only = re.sub(r"^\s*\([A-Fa-f]\)\s*", "", ground_truth).strip()
        gt_norm = normalize_answer(gt_text_only)
        if gt_norm and (pred_norm == gt_norm or gt_norm in pred_norm):
            return 1.0
        return 0.0

    # Open-ended VQA (GQA / TextVQA / VQAv2)
    gt_norm = normalize_answer(ground_truth)
    if not pred_norm:
        return 0.0

    if answer_aliases and len(answer_aliases) >= 3:
        # Standard VQA soft accuracy when 10 annotator answers are provided
        norm_aliases = [normalize_answer(a) for a in answer_aliases if a is not None]
        matches = sum(1 for a in norm_aliases if a == pred_norm)
        if matches > 0:
            return min(matches / 3.0, 1.0)
        # Also allow strict exact match to canonical ground truth
        return 1.0 if pred_norm == gt_norm else 0.0

    candidates = {gt_norm}
    if answer_aliases:
        for a in answer_aliases:
            na = normalize_answer(a)
            if na:
                candidates.add(na)

    if pred_norm in candidates:
        return 1.0
    # Handle cases like "the answer is blue" -> check if first token/phrase matches exact single word
    if len(gt_norm) >= 2 and pred_norm.startswith(gt_norm + " "):
        return 1.0
    return 0.0


def summarize_bucket_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate accuracy overall, by evaluation bucket, and by source dataset."""
    by_bucket: Dict[str, List[float]] = defaultdict(list)
    by_source: Dict[str, List[float]] = defaultdict(list)
    all_scores: List[float] = []

    for r in records:
        s = float(r["score"])
        all_scores.append(s)
        by_bucket[r["category"]].append(s)
        by_source[r.get("source", "unknown")].append(s)

    def _mean(xs: List[float]) -> float:
        return (sum(xs) / len(xs)) if xs else 0.0

    summary = {
        "overall": {
            "accuracy": _mean(all_scores),
            "count": len(all_scores),
        },
        "buckets": {
            bucket: {"accuracy": _mean(scores), "count": len(scores)}
            for bucket, scores in sorted(by_bucket.items())
        },
        "sources": {
            src: {"accuracy": _mean(scores), "count": len(scores)}
            for src, scores in sorted(by_source.items())
        },
    }
    return summary
