"""Compatibility wrapper to collect robot teleop with the current fetch workflow."""

from __future__ import annotations

import click
import os
import sys


_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envs.fetch_teleop_record import run_teleop


@click.command()
@click.option("-o", "--output", required=True, help="Output zarr path.")
@click.option("-hz", "--control_hz", default=10, type=int, show_default=True)
def main(output: str, control_hz: int) -> None:
    """
    Collect robot teleoperation episodes using the shared fetch recorder.

    This preserves the same controls and save/discard flow as `envs/fetch_teleop_record.py`
    while keeping this script path for backwards compatibility.
    """
    dt = 1.0 / float(max(1, control_hz))
    out_path = os.path.expanduser(output)
    run_teleop(role="robot", out_path=out_path, dt=dt)


if __name__ == "__main__":
    main()