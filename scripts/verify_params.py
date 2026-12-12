#!/usr/bin/env python3
"""CLI wrapper to verify parameter parity across all connector configurations."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.verify_params import main

if __name__ == "__main__":
    main()
