#!/usr/bin/env python3
"""Zero-install entrypoint: run `python3 clamp_steer.py ...` without pip install."""

from clamp_steer.cli import cli_entry

if __name__ == "__main__":
    raise SystemExit(cli_entry())
