#!/usr/bin/env python3
"""
Backstory Consistency Detection - One-Click Runner
==================================================
Just run: python run.py

Reads test.csv and generates results.csv automatically.
"""

import subprocess
import sys


if __name__ == "__main__":
    print("=" * 60)
    print("BACKSTORY CONSISTENCY DETECTION")
    print("=" * 60)
    print("\nGenerating predictions...")

    result = subprocess.run(
        [
            sys.executable,
            "main.py",
            "--mode=predict",
            "--data_dir=.",
            "--model=consistency_model.pkl",
            "--checkpoint=narrative_bdh_21ep_backup.pt",
            "--output=results.csv",
        ],
        capture_output=False,
    )

    if result.returncode == 0:
        print("\nDone! Results saved to results.csv")
    else:
        print("\nError occurred")
        sys.exit(1)
