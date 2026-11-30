#!/usr/bin/env python3
"""Zero-install entrypoint: run `python3 clamp_steer.py ...` without pip install."""

from clamp_steer.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
