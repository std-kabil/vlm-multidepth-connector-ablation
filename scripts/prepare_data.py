#!/usr/bin/env python3
"""CLI entry point to download and prepare ScienceQA + 10k VQA datasets."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.prepare_datasets import main

if __name__ == "__main__":
    main()
