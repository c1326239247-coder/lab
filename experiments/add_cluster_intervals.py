# -*- coding: utf-8 -*-
"""Add image-cluster accuracy intervals to every saved run."""

import glob
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common


def main():
    updated = 0
    skipped = 0
    for path in sorted(glob.glob(
            os.path.join(common.RESULTS_DIR, "run_*.json"))):
        with io.open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        scores = payload.get("per_question_scores")
        image_ids = payload.get("eval_image_ids")
        if not scores or not image_ids or len(scores) != len(image_ids):
            skipped += 1
            continue
        payload["accuracy_cluster_ci95"] = common.cluster_bootstrap_ci(
            scores, image_ids)
        with io.open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        updated += 1
    print("updated %d run files; skipped %d" % (updated, skipped))


if __name__ == "__main__":
    main()
