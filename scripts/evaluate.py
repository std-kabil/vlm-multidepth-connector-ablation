#!/usr/bin/env python3
"""CLI entry point for evaluating one or more trained cross-modal connectors."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate import evaluate_connector


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained cross-modal connectors.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "configs/mlp_2layer.yaml",
            "configs/xattn_resampler.yaml",
            "configs/multidepth_connector.yaml",
        ],
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    all_results = {}
    for cfg_path in args.configs:
        res = evaluate_connector(
            config_path=cfg_path,
            checkpoint_path=args.checkpoint,
            manifest_override=args.manifest,
            max_samples=args.max_samples,
        )
        all_results[res["experiment_name"]] = res

    summary_path = Path("outputs/eval_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved combined evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
