# -*- coding: utf-8 -*-
"""Run only the second-revision diagnostics not already on disk."""

import os
import subprocess
import sys
import time

PY = sys.executable

STAGES = [
    ("OK-VQA bridge diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "OK-VQA",
      "--checkpoint", "checkpoints/OKVQA_image_disjoint_bridge.pt",
      "--tag", "OKVQA_image_disjoint_bridge"],
     "results/diagnostics_OKVQA_image_disjoint_bridge.json"),
    ("OK-VQA caption diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "OK-VQA",
      "--checkpoint", "checkpoints/OKVQA_image_disjoint_caption.pt",
      "--tag", "OKVQA_image_disjoint_caption"],
     "results/diagnostics_OKVQA_image_disjoint_caption.json"),
    ("OK-VQA blind diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "OK-VQA",
      "--checkpoint", "checkpoints/OKVQA_image_disjoint_blind.pt",
      "--tag", "OKVQA_image_disjoint_blind"],
     "results/diagnostics_OKVQA_image_disjoint_blind.json"),
    ("Mistral bridge diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "GQA-spatial",
      "--checkpoint", "checkpoints/Mistral7B_GQA_bridge.pt",
      "--tag", "Mistral7B_GQA_bridge",
      "--llm-id", "models/mistral-7b-instruct-v0.2-bnb-4bit"],
     "results/diagnostics_Mistral7B_GQA_bridge.json"),
    ("Mistral caption diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "GQA-spatial",
      "--checkpoint", "checkpoints/Mistral7B_GQA_caption.pt",
      "--tag", "Mistral7B_GQA_caption",
      "--llm-id", "models/mistral-7b-instruct-v0.2-bnb-4bit"],
     "results/diagnostics_Mistral7B_GQA_caption.json"),
    ("Mistral blind diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "GQA-spatial",
      "--checkpoint", "checkpoints/Mistral7B_GQA_blind.pt",
      "--tag", "Mistral7B_GQA_blind",
      "--llm-id", "models/mistral-7b-instruct-v0.2-bnb-4bit"],
     "results/diagnostics_Mistral7B_GQA_blind.json"),
    ("counterfactual grounding controls",
     [PY, os.path.join("experiments", "run_grounding_controls.py")],
     "results/grounding_controls.json"),
    ("image-cluster interval backfill",
     [PY, os.path.join("experiments", "add_cluster_intervals.py")],
     None),
    ("paired comparisons",
     [PY, os.path.join("experiments", "compare_systems.py")],
     None),
]


def main():
    for name, command, output in STAGES:
        if output and os.path.exists(output):
            print("skipping %s: %s already exists" % (name, output),
                  flush=True)
            continue
        print("########## %s ##########" % name, flush=True)
        start = time.time()
        result = subprocess.run(command)
        if result.returncode != 0:
            print("STAGE FAILED: %s" % name, flush=True)
            return result.returncode
        print("%s finished in %.1f min"
              % (name, (time.time() - start) / 60.0), flush=True)
    print("REMAINING REVISION EXPERIMENTS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
