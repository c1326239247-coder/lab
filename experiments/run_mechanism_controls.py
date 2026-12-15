# -*- coding: utf-8 -*-
"""Separate attention allocation from visual-value magnitude.

All conditions reuse the same trained bridge checkpoint.  Key-only
scaling changes attention allocation while holding values fixed; value-only
scaling changes the magnitude of the attended signal while leaving the
attention computation unchanged.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import model as M
import probe as P
import run_vqa as R


CONDITIONS = [
    ("reference", 1.0, 1.0),
    ("keys_0.5", 0.5, 1.0),
    ("keys_2.0", 2.0, 1.0),
    ("values_0.5", 1.0, 0.5),
    ("values_2.0", 1.0, 2.0),
    ("both_0.5", 0.5, 0.5),
    ("both_2.0", 2.0, 2.0),
]


def load_system(checkpoint, clip, llm):
    import torch

    blob = torch.load(os.path.join(common.REPO_ROOT, checkpoint),
                      map_location="cpu", weights_only=False)
    args = blob["config"]
    cfg = M.BridgeCfg(clip, llm, rank=args["rank"],
                      n_visual=args["n_visual"])
    kwargs = {
        "inject_mode": args["inject_mode"],
        "use_geometry": not args["no_geometry"],
        "use_gate": not args["no_gate"],
        "gate_mode": args["gate_mode"],
        "layer_mask": ([float(x) for x in args["layer_mask"].split(",")]
                       if args.get("layer_mask") else None),
        "keep_ratio": args["keep_ratio"],
        "per_layer_scale": args.get("per_layer_scale", False),
        "bridge_kv_scale": args.get("bridge_kv_scale", 1.0),
    }
    system = R.build_system("bridge", clip, llm, cfg, **kwargs)
    missing, unexpected = system.load_state_dict(blob["state"], strict=False)
    missing_trained = [key for key in blob["state"] if key in missing]
    if missing_trained or unexpected:
        raise P.ProbeError(
            "checkpoint/state mismatch: missing %s, unexpected %s"
            % (missing_trained, list(unexpected)))
    system.eval()
    return system, blob, args


def main():
    common.set_seed(0)
    checkpoint = "checkpoints/GQA_image_disjoint_bridge.pt"
    rows = common.DATASETS["GQA-spatial"](5000)
    _, eval_rows, split_audit = common.image_disjoint_split(
        rows, train_size=3000, eval_size=2000, seed=0)
    image_ids = [common.image_fingerprint(row) for row in eval_rows]

    clip, llm, tok, proc = R.load_backbones()
    batcher = R.Batcher(tok, proc)
    system, blob, args = load_system(checkpoint, clip, llm)

    conditions = []
    reference = None
    for name, key_scale, value_scale in CONDITIONS:
        system.bridge_k_scale = key_scale
        system.bridge_v_scale = value_scale
        llm.set_attn_implementation("sdpa")
        accuracy, _, scores = R.evaluate(
            system, batcher, eval_rows, tok, max_new_tokens=6)
        llm.set_attn_implementation("eager")
        attention = P.attention_mass(
            system, llm, batcher, eval_rows, max_batches=25)
        ci = common.cluster_bootstrap_ci(scores, image_ids)
        block = {
            "name": name,
            "key_scale": key_scale,
            "value_scale": value_scale,
            "accuracy": round(accuracy, 2),
            "accuracy_ci95": ci,
            "attention_mass": attention["overall_mean"],
            "attention_chance": attention["chance_level"],
            "attention_ratio": round(
                attention["overall_mean"] / attention["chance_level"], 3),
            "per_question_scores": scores,
            "eval_image_ids": image_ids,
        }
        if reference is None:
            reference = block
            block["delta_vs_reference"] = {
                "delta": 0.0, "low": 0.0, "high": 0.0,
                "significant": False,
            }
        else:
            block["delta_vs_reference"] = (
                common.paired_cluster_delta_ci(
                    scores, reference["per_question_scores"], image_ids))
            block["attention_delta"] = round(
                block["attention_mass"] - reference["attention_mass"], 5)
        conditions.append(block)
        print("%s: acc %.2f, attention %.4f (%.2fx chance), delta %+0.2f"
              % (name, accuracy, attention["overall_mean"],
                 block["attention_ratio"],
                 block["delta_vs_reference"]["delta"]), flush=True)

    payload = {
        "checkpoint": checkpoint,
        "checkpoint_config": args,
        "dataset": "GQA-spatial",
        "eval_size": len(eval_rows),
        "split_audit": split_audit,
        "statistical_unit": "image cluster",
        "design": "fixed trained weights; key-only and value-only "
                  "evaluation-time scaling",
        "conditions": conditions,
        "device": common.device_report(),
    }
    path = common.save_json("mechanism_controls.json", payload)
    print("saved ->", path, flush=True)


if __name__ == "__main__":
    main()
