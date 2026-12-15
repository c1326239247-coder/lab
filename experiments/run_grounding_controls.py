# -*- coding: utf-8 -*-
"""Counterfactual image-swap controls for answer grounding."""

import io
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import run_decoding_diagnostics as D
import run_vqa as R


SYSTEMS = [
    ("GQA_image_disjoint_bridge", "checkpoints/GQA_image_disjoint_bridge.pt"),
    ("GQA_image_disjoint_caption", "checkpoints/GQA_image_disjoint_caption.pt"),
    ("GQA_image_disjoint_blind", "checkpoints/GQA_image_disjoint_blind.pt"),
]


def answer_changing_source(rows):
    source = []
    paired_answers = []
    for index, row in enumerate(rows):
        gold = common.normalize_answer(row["answers"][0])
        row_type = D.answer_type(row["answers"][0])
        chosen = None
        for offset in range(1, len(rows)):
            candidate = rows[(index + offset) % len(rows)]
            candidate_gold = common.normalize_answer(candidate["answers"][0])
            if candidate_gold == gold:
                continue
            if D.answer_type(candidate["answers"][0]) == row_type:
                chosen = candidate
                break
        if chosen is None:
            for offset in range(1, len(rows)):
                candidate = rows[(index + offset) % len(rows)]
                if (common.normalize_answer(candidate["answers"][0])
                        != gold):
                    chosen = candidate
                    break
        if chosen is None:
            chosen = row
        source.append({"image": chosen["image"]})
        paired_answers.append(chosen["answers"])
    return source, paired_answers


def blank_source(rows):
    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), (255, 255, 255)).save(
        buffer, format="PNG")
    payload = buffer.getvalue()
    return [{"image": payload} for _ in rows]


def prediction_flip_rate(reference, other):
    if reference is None:
        return 0.0
    count = sum(
        common.normalize_answer(left["prediction"])
        != common.normalize_answer(right["prediction"])
        for left, right in zip(reference, other))
    return round(100.0 * count / max(1, len(reference)), 2)


def summarize_condition(records, reference, image_ids,
                        alternate_answers=None):
    scores = [record["score"] for record in records]
    block = {
        "n": len(records),
        "accuracy": round(100.0 * sum(scores) / max(1, len(scores)), 2),
        "accuracy_ci95": common.cluster_bootstrap_ci(scores, image_ids),
        "prediction_flip_rate": prediction_flip_rate(reference, records),
    }
    if reference is not None:
        block["delta_vs_correct"] = common.paired_cluster_delta_ci(
            scores, [record["score"] for record in reference], image_ids)
    if alternate_answers is not None:
        alternate_scores = [
            common.vqa_accuracy(record["prediction"], answers)
            for record, answers in zip(records, alternate_answers)]
        block["swapped_image_gold_accuracy"] = round(
            100.0 * sum(alternate_scores) / max(1, len(alternate_scores)), 2)
        block["swapped_image_gold_ci95"] = common.cluster_bootstrap_ci(
            alternate_scores, image_ids)
    return block


def main():
    common.set_seed(0)
    rows = common.DATASETS["GQA-spatial"](5000)
    _, eval_rows, split_audit = common.image_disjoint_split(
        rows, train_size=3000, eval_size=2000, seed=0)
    image_ids = [common.image_fingerprint(row) for row in eval_rows]
    cyclic_rows = eval_rows[1:] + eval_rows[:1]
    changing_rows, changing_answers = answer_changing_source(eval_rows)
    blanks = blank_source(eval_rows)

    clip, llm, tok, proc = R.load_backbones()
    batcher = R.Batcher(tok, proc)
    payload = {
        "dataset": "GQA-spatial",
        "eval_size": len(eval_rows),
        "split_audit": split_audit,
        "statistical_unit": "image cluster",
        "systems": {},
        "device": common.device_report(),
    }
    for tag, checkpoint in SYSTEMS:
        system, checkpoint_args = D.load_checkpoint(checkpoint, clip, llm)
        correct = D.predict_rows(system, batcher, tok, eval_rows)
        cyclic = D.predict_rows(
            system, batcher, tok, eval_rows, image_source=cyclic_rows)
        changing = D.predict_rows(
            system, batcher, tok, eval_rows, image_source=changing_rows)
        blank = D.predict_rows(
            system, batcher, tok, eval_rows, image_source=blanks)
        payload["systems"][tag] = {
            "checkpoint": checkpoint,
            "checkpoint_config": checkpoint_args,
            "correct_image": summarize_condition(
                correct, None, image_ids),
            "cyclic_mismatch": summarize_condition(
                cyclic, correct, image_ids),
            "answer_changing_swap": summarize_condition(
                changing, correct, image_ids,
                alternate_answers=changing_answers),
            "blank_image": summarize_condition(
                blank, correct, image_ids),
        }
        system_row = payload["systems"][tag]
        print("%s: correct %.2f, cyclic %.2f, changed-gold %.2f, blank %.2f"
              % (tag,
                 system_row["correct_image"]["accuracy"],
                 system_row["cyclic_mismatch"]["accuracy"],
                 system_row["answer_changing_swap"][
                     "swapped_image_gold_accuracy"],
                 system_row["blank_image"]["accuracy"]), flush=True)

    path = common.save_json("grounding_controls.json", payload)
    print("saved ->", path, flush=True)


if __name__ == "__main__":
    main()
