#!/usr/bin/env python3
"""Convenience entry point for GPT one-shot evaluation."""

import os
import subprocess
import sys


base_script = os.path.join(os.path.dirname(__file__), "01_gpt_zero_shot.py")
raise SystemExit(subprocess.run([sys.executable, base_script, *sys.argv[1:], "--shots", "1"]).returncode)
