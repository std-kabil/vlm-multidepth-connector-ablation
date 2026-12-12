#!/usr/bin/env python3
"""Run representation diagnostics and generate figures."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.attention_maps import generate_attention_visualizations
from src.evaluation.cka import run_cka_diagnostics
from src.evaluation.plot_results import generate_all_plots


DEFAULT_CONFIGS = [
    "configs/mlp_2layer.yaml",
    "configs/xattn_resampler.yaml",
    "configs/multidepth_connector.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run representation diagnostics and generate plots.")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--cka-samples", type=int, default=500)
    parser.add_argument("--attn-examples", type=int, default=12)
    parser.add_argument("--skip-cka", action="store_true")
    parser.add_argument("--skip-attn", action="store_true")
    args = parser.parse_args()

    if not args.skip_cka:
        run_cka_diagnostics(config_paths=args.configs, n_samples=args.cka_samples)
    if not args.skip_attn:
        generate_attention_visualizations(config_paths=args.configs, num_examples=args.attn_examples)
    generate_all_plots()


if __name__ == "__main__":
    main()
