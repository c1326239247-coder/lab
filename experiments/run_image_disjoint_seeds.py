# -*- coding: utf-8 -*-
"""Seed repeats for the image-disjoint GQA comparison."""

import os
import subprocess
import sys

PY = sys.executable
SCRIPT = os.path.join("experiments", "run_vqa.py")
BASE = [
    "--dataset", "GQA-spatial",
    "--train-size", "3000",
    "--eval-size", "2000",
    "--steps", "1500",
    "--batch-size", "8",
    "--lr", "1e-3",
    "--image-disjoint",
    "--skip-controls",
]


def main():
    for system in ("bridge", "caption"):
        for seed in (1, 2):
            tag = "GQA_image_disjoint_%s_seed%d" % (system, seed)
            path = os.path.join("results", "run_%s.json" % tag)
            if os.path.exists(path):
                print("=== %s (already present, skipped) ===" % tag, flush=True)
                continue
            print("=== %s ===" % tag, flush=True)
            subprocess.run(
                [PY, SCRIPT] + BASE
                + ["--system", system, "--seed", str(seed),
                   "--tag", tag],
                check=True)
    print("IMAGE-DISJOINT SEEDS DONE", flush=True)


if __name__ == "__main__":
    main()
