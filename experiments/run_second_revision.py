# -*- coding: utf-8 -*-
"""Run the experiments added in the second revision, in dependency order."""

import os
import subprocess
import sys
import time

PY = sys.executable

STAGES = [
    ("real prefix-length audit",
     [PY, os.path.join("experiments", "audit_prefix_lengths.py")]),
    ("image-disjoint main comparison",
     [PY, os.path.join("experiments", "run_image_disjoint_main.py")]),
    ("image-disjoint seed repeats",
     [PY, os.path.join("experiments", "run_image_disjoint_seeds.py")]),
    ("image-disjoint bridge attention probe",
     [PY, os.path.join("experiments", "probe.py"),
      "--checkpoint", "checkpoints/GQA_image_disjoint_bridge.pt",
      "--tag", "GQA_image_disjoint_bridge"]),
    ("image-disjoint caption attention probe",
     [PY, os.path.join("experiments", "probe.py"),
      "--checkpoint", "checkpoints/GQA_image_disjoint_caption.pt",
      "--tag", "GQA_image_disjoint_caption"]),
    ("fixed-weight mechanism controls",
     [PY, os.path.join("experiments", "run_mechanism_controls.py")]),
    ("OK-VQA bridge diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "OK-VQA",
      "--checkpoint", "checkpoints/OKVQA_image_disjoint_bridge.pt",
      "--tag", "OKVQA_image_disjoint_bridge"]),
    ("OK-VQA caption diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "OK-VQA",
      "--checkpoint", "checkpoints/OKVQA_image_disjoint_caption.pt",
      "--tag", "OKVQA_image_disjoint_caption"]),
    ("OK-VQA blind diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "OK-VQA",
      "--checkpoint", "checkpoints/OKVQA_image_disjoint_blind.pt",
      "--tag", "OKVQA_image_disjoint_blind"]),
    ("Mistral bridge diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "GQA-spatial",
      "--checkpoint", "checkpoints/Mistral7B_GQA_bridge.pt",
      "--tag", "Mistral7B_GQA_bridge",
      "--llm-id", "models/mistral-7b-instruct-v0.2-bnb-4bit"]),
    ("Mistral caption diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "GQA-spatial",
      "--checkpoint", "checkpoints/Mistral7B_GQA_caption.pt",
      "--tag", "Mistral7B_GQA_caption",
      "--llm-id", "models/mistral-7b-instruct-v0.2-bnb-4bit"]),
    ("Mistral blind diagnostics",
     [PY, os.path.join("experiments", "run_decoding_diagnostics.py"),
      "--dataset", "GQA-spatial",
      "--checkpoint", "checkpoints/Mistral7B_GQA_blind.pt",
      "--tag", "Mistral7B_GQA_blind",
      "--llm-id", "models/mistral-7b-instruct-v0.2-bnb-4bit"]),
    ("counterfactual grounding controls",
     [PY, os.path.join("experiments", "run_grounding_controls.py")]),
]


def main():
    for name, command in STAGES:
        print("########## %s ##########" % name, flush=True)
        start = time.time()
        result = subprocess.run(command)
        if result.returncode != 0:
            print("STAGE FAILED: %s" % name, flush=True)
            return result.returncode
        print("%s finished in %.1f min"
              % (name, (time.time() - start) / 60.0), flush=True)
    print("SECOND REVISION EXPERIMENTS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
