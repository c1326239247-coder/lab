# -*- coding: utf-8 -*-
"""Matched-prefix-length comparison on GQA-spatial.

The CLI's `n_visual` is per level for the bridge and total for the
caption baseline.  The runner therefore passes total/4 to the bridge and
the requested total to the caption baseline.  Each run records the tensor
length actually used so the two quantities cannot silently diverge again.
"""

import os
import subprocess
import sys

PY = sys.executable
SCRIPT = os.path.join("experiments", "run_vqa.py")

BASE = ["--dataset", "GQA-spatial", "--train-size", "3000",
        "--eval-size", "2000", "--steps", "800", "--batch-size", "8",
        "--lr", "1e-3", "--skip-controls"]


def main():
    for total_tokens in (24, 36, 72, 144):
        for system in ("bridge", "caption"):
            n_visual = (total_tokens // 4 if system == "bridge"
                        else total_tokens)
            tag = "prefix_total%s_%s" % (total_tokens, system)
            if os.path.exists(os.path.join("results", "run_%s.json" % tag)):
                print("=== %s (already present, skipped) ===" % tag, flush=True)
                continue
            print("=== %s ===" % tag, flush=True)
            memory_args = []
            if system == "caption" and total_tokens == 144:
                # The 144-token embedding prefix cannot fit batch 8 on a
                # 16 GB card.  Two micro-batches preserve the 8-sample
                # effective batch and the same number of optimiser steps.
                memory_args = ["--batch-size", "4", "--grad-accum", "2"]
            subprocess.run([PY, SCRIPT] + BASE + memory_args
                           + ["--system", system, "--n-visual", str(n_visual),
                              "--tag", tag], check=True)
    print("PREFIX SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
