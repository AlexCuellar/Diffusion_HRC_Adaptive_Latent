#!/usr/bin/env python3
"""Entry point for fetch 2D trajectory diffusion (see ``trajectory_diffusion.run_fetch``)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from trajectory_diffusion.run_fetch import main

if __name__ == "__main__":
    main()
