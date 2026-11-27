#!/usr/bin/env python3
"""Convenience entry point for one-shot open-weight model evaluation."""

import os
import subprocess
import sys


def main():
    base_script = os.path.join(os.path.dirname(__file__), "03_open_models_zero_shot.py")
    command = [sys.executable, base_script, *sys.argv[1:], "--shots", "1"]
    raise SystemExit(subprocess.run(command, check=False).returncode)


if __name__ == "__main__":
    main()
