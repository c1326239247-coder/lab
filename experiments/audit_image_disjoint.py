# -*- coding: utf-8 -*-
"""Record the exact image-disjoint partitions used by the new main runs."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common


def main():
    common.setup_env()
    report = {}
    for name, loader in common.DATASETS.items():
        rows = loader(5000)
        _, _, audit = common.image_disjoint_split(
            rows, train_size=3000, eval_size=2000, seed=0)
        report[name] = audit
        print(name, audit, flush=True)
    path = common.save_json("image_disjoint_audit.json", report)
    print("saved ->", path, flush=True)


if __name__ == "__main__":
    main()
