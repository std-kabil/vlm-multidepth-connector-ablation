#!/usr/bin/env python3
"""Check that the connectors can overfit a small batch."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.trainer import run_overfit_sanity_check


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1-batch overfit sanity check.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "configs/mlp_2layer.yaml",
            "configs/xattn_resampler.yaml",
            "configs/multidepth_connector.yaml",
        ],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()

    for cfg_path in args.configs:
        run_overfit_sanity_check(cfg_path, batch_size=args.batch_size, steps=args.steps)


if __name__ == "__main__":
    main()
