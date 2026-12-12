"""Verify that all three connectors have matched trainable parameter counts within tolerance."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import yaml

from src.connectors.connectors import build_connector


DEFAULT_CONFIGS = [
    "configs/mlp_2layer.yaml",
    "configs/xattn_resampler.yaml",
    "configs/multidepth_connector.yaml",
]


def verify_connector_params(
    config_paths: List[str] = DEFAULT_CONFIGS,
    vision_dim: int = 768,
    llm_dim: int = 896,
    max_rel_diff: float = 0.02,
) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    print(f"Checking parameter matching for vision_dim={vision_dim}, llm_dim={llm_dim}:")
    print("-" * 72)
    for path in config_paths:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        name = cfg.get("experiment_name", Path(path).stem)
        conn = build_connector(cfg["connector"], vision_dim=vision_dim, llm_dim=llm_dim)
        n_params = conn.count_trainable_parameters()
        counts[name] = n_params
        print(f"  {name:<24s} | {n_params:>10,d} params ({n_params / 1e6:.4f}M)")
    print("-" * 72)

    min_p = min(counts.values())
    max_p = max(counts.values())
    rel_spread = (max_p - min_p) / min_p
    print(f"Min: {min_p:,d} | Max: {max_p:,d} | Relative spread: {rel_spread * 100:.3f}% (limit: {max_rel_diff * 100:.1f}%)")
    assert rel_spread <= max_rel_diff, (
        f"Connector parameter counts differ by {rel_spread * 100:.2f}%, exceeding {max_rel_diff * 100:.1f}%!"
    )
    print("PASS: All 3 connectors are parameter-matched within tolerance.")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify connector parameter parity.")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--vision-dim", type=int, default=768)
    parser.add_argument("--llm-dim", type=int, default=896)
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args()
    verify_connector_params(
        config_paths=args.configs,
        vision_dim=args.vision_dim,
        llm_dim=args.llm_dim,
        max_rel_diff=args.tolerance,
    )


if __name__ == "__main__":
    main()
