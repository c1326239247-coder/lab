# -*- coding: utf-8 -*-
"""Answer-type and decoding diagnostics for trained checkpoints."""

import argparse
import io
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import model as M
import run_vqa as R


COLORS = {
    "black", "blue", "brown", "gray", "green", "grey", "orange",
    "pink", "purple", "red", "white", "yellow",
}
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "twenty", "hundred",
}
YES_NO = {"yes", "no"}


def answer_type(answer):
    value = common.normalize_answer(answer)
    if value in YES_NO:
        return "yes/no"
    if value in COLORS:
        return "color"
    if re.fullmatch(r"[0-9]+", value) or value in NUMBER_WORDS:
        return "number"
    return "entity/other"


def load_checkpoint(checkpoint, clip, llm):
    blob = torch.load(os.path.join(common.REPO_ROOT, checkpoint),
                      map_location="cpu", weights_only=False)
    args = blob["config"]
    kind = args["system"]
    cfg = M.BridgeCfg(clip, llm, rank=args["rank"],
                      n_visual=args["n_visual"])
    kwargs = {}
    if kind not in ("caption", "blind"):
        if args.get("layer_mask"):
            layer_mask = [float(x) for x in args["layer_mask"].split(",")]
        else:
            layer_mask = None
        kwargs = {
            "inject_mode": args["inject_mode"],
            "use_geometry": not args["no_geometry"],
            "use_gate": not args["no_gate"],
            "gate_mode": args["gate_mode"],
            "layer_mask": layer_mask,
            "keep_ratio": args["keep_ratio"],
            "per_layer_scale": args.get("per_layer_scale", False),
            "bridge_kv_scale": args.get("bridge_kv_scale", 1.0),
        }
    system = R.build_system(kind, clip, llm, cfg, **kwargs)
    missing, unexpected = system.load_state_dict(blob["state"], strict=False)
    missing_trained = [key for key in blob["state"] if key in missing]
    if missing_trained or unexpected:
        raise RuntimeError("checkpoint/state mismatch: missing %s, unexpected %s"
                           % (missing_trained, list(unexpected)))
    system.eval()
    return system, args


@torch.no_grad()
def predict_rows(system, batcher, tok, rows, batch_size=8,
                 max_new_tokens=6, image_source=None):
    records = []
    images = image_source if image_source is not None else rows
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        pixel_values, input_ids, attention_mask = batcher.eval_batch(chunk)
        if image_source is not None:
            pixel_values = batcher.pixels(images[start:start + batch_size])
        generated = system.generate(
            pixel_values, input_ids, attention_mask,
            max_new_tokens=max_new_tokens)
        decoded = tok.batch_decode(generated, skip_special_tokens=True)
        for row, raw in zip(chunk, decoded):
            prediction = raw.strip().split("\n")[0].strip()
            prediction = prediction.split(".")[0].split(",")[0].strip()
            records.append({
                "question": row["question"],
                "prediction_raw": raw,
                "prediction": prediction,
                "gold": row["answers"][0],
                "answer_type": answer_type(row["answers"][0]),
                "semantic_str": row.get("semantic_str", ""),
                "question_types": row.get("question_types"),
                "score": common.vqa_accuracy(prediction, row["answers"]),
                "image_id": common.image_fingerprint(row),
            })
    return records


def summarize(records):
    groups = {}
    for record in records:
        groups.setdefault(record["answer_type"], []).append(record)
    type_rows = []
    for name in ("yes/no", "number", "color", "entity/other"):
        bucket = groups.get(name, [])
        if not bucket:
            type_rows.append({"answer_type": name, "n": 0,
                              "accuracy": None})
            continue
        scores = [item["score"] for item in bucket]
        type_rows.append({
            "answer_type": name,
            "n": len(bucket),
            "accuracy": round(100.0 * sum(scores) / len(scores), 2),
            "ci95": common.cluster_bootstrap_ci(
                scores, [item["image_id"] for item in bucket]),
        })

    question_tokens = []
    for record in records:
        q = set(common.normalize_answer(record["question"]).split())
        p = common.normalize_answer(record["prediction"]).split()
        question_tokens.append((q, p))

    no_tokens = [not p for _, p in question_tokens]
    copied = [bool(p) and len(p) <= 3
              and all(token in q for token in p)
              for q, p in question_tokens]
    repeated = []
    for _, p in question_tokens:
        repeated.append(bool(p) and (
            any(p[i] == p[i - 1] for i in range(1, len(p))
                if p[i] not in YES_NO)
            or len(p) > 3 and len(set(p)) / len(p) < 0.5))
    lengths = [len(raw.strip().split()) for raw in
               [record["prediction_raw"] for record in records]]
    return {
        "n": len(records),
        "accuracy": round(100.0 * sum(r["score"] for r in records)
                          / max(1, len(records)), 2),
        "accuracy_ci95": common.cluster_bootstrap_ci(
            [r["score"] for r in records],
            [r["image_id"] for r in records]),
        "answer_types": type_rows,
        "decoding": {
            "empty_rate": round(100.0 * sum(no_tokens) / max(1, len(records)),
                                2),
            "question_copy_rate": round(
                100.0 * sum(copied) / max(1, len(records)), 2),
            "repetition_rate": round(
                100.0 * sum(repeated) / max(1, len(records)), 2),
            "mean_generated_words": round(
                sum(lengths) / max(1, len(lengths)), 2),
            "max_generated_words": int(max(lengths) if lengths else 0),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="OK-VQA")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--eval-size", type=int, default=2000)
    parser.add_argument("--llm-id", default=common.LLM_ID)
    args = parser.parse_args()

    common.set_seed(0)
    common.LLM_ID = args.llm_id
    config_path = os.path.join(args.llm_id, "config.json")
    if os.path.isfile(config_path):
        common.LLM_CONFIG = json.load(io.open(config_path, encoding="utf-8"))
    else:
        common.LLM_CONFIG = {}

    rows = common.DATASETS[args.dataset](5000)
    clip, llm, tok, proc = R.load_backbones()
    batcher = R.Batcher(tok, proc)
    system, checkpoint_args = load_checkpoint(args.checkpoint, clip, llm)
    if checkpoint_args.get("image_disjoint"):
        _, eval_rows, _ = common.image_disjoint_split(
            rows, checkpoint_args["train_size"], args.eval_size,
            seed=checkpoint_args.get("seed", 0))
    else:
        eval_rows = rows[:args.eval_size]
    records = predict_rows(system, batcher, tok, eval_rows)
    summary = summarize(records)
    summary.update({
        "checkpoint": args.checkpoint,
        "checkpoint_config": checkpoint_args,
        "dataset": args.dataset,
        "llm_id": args.llm_id,
        "device": common.device_report(),
        "predictions": records,
    })
    tag = args.tag or os.path.splitext(os.path.basename(args.checkpoint))[0]
    path = common.save_json("diagnostics_%s.json" % tag, summary)
    print(json.dumps({key: value for key, value in summary.items()
                      if key != "predictions"}, indent=2), flush=True)
    print("saved ->", path, flush=True)


if __name__ == "__main__":
    main()
