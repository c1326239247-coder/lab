# -*- coding: utf-8 -*-
"""Rerun the core comparison with no image shared across partitions."""

import os
import subprocess
import sys

PY = sys.executable
SCRIPT = os.path.join("experiments", "run_vqa.py")

DATASETS = [
    ("GQA-spatial", "GQA_image_disjoint"),
    ("VQAv2", "VQAv2_image_disjoint"),
    ("OK-VQA", "OKVQA_image_disjoint"),
]
SYSTEMS = ["blind", "caption", "bridge"]

BASE = [
    "--train-size", "3000",
    "--eval-size", "2000",
    "--steps", "1500",
    "--batch-size", "8",
    "--lr", "1e-3",
    "--image-disjoint",
    "--skip-controls",
]


def main():
    for dataset, prefix in DATASETS:
        for system in SYSTEMS:
            tag = "%s_%s" % (prefix, system)
            path = os.path.join("results", "run_%s.json" % tag)
            if os.path.exists(path):
                print("=== %s (already present, skipped) ===" % tag, flush=True)
                continue
            print("=== %s ===" % tag, flush=True)
            subprocess.run(
                [PY, SCRIPT] + BASE
                + ["--dataset", dataset, "--system", system,
                   "--tag", tag],
                check=True)
    print("IMAGE-DISJOINT MAIN RUNS DONE", flush=True)


if __name__ == "__main__":
    main()
