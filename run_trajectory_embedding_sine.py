#!/usr/bin/env python3
"""Thin entry point; implementation lives in ``trajectory_embedding/run_sine_embedding.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from trajectory_embedding.run_sine_embedding import main

if __name__ == "__main__":
    main()
