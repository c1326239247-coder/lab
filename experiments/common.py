# -*- coding: utf-8 -*-
"""Shared experiment utilities: environment, data loading, VQA scoring.

All experiments in this directory run on a single consumer GPU
(NVIDIA GeForce RTX 5070 Ti, 16 GB) with CLIP-ViT-L/14 as the frozen
vision encoder and TinyLlama-1.1B-Chat as the frozen language model.
"""

import io
import hashlib
import json
import os
import random
import re
import time

import numpy as np
import torch

CLIP_ID = "openai/clip-vit-large-patch14"
LLM_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def setup_env():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", os.path.join(REPO_ROOT, ".hf"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def set_seed(seed, deterministic=True):
    """Seed every RNG and, by default, force deterministic kernels.

    Without this the 2D pooling in the bridge has a non-deterministic CUDA
    backward and an identical configuration does not reproduce; with it the
    same seed gives the same number on the same machine.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # The fused attention kernels have a non-deterministic backward.
        # Sequences here are short (a few dozen tokens), so the math
        # kernel costs little and makes training bit-for-bit repeatable.
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def device_report():
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    return {
        "gpu": name,
        "compute_capability": "%d.%d" % cap,
        "vram_gb": round(total, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


# ---------------------------------------------------------------- data

def _pil_from_bytes(raw):
    from PIL import Image
    return Image.open(io.BytesIO(raw)).convert("RGB")


def load_okvqa(limit):
    """Real OK-VQA validation split (lmms-lab/OK-VQA)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    rows = []
    for shard in ["data/val2014-00000-of-00002.parquet",
                  "data/val2014-00001-of-00002.parquet"]:
        path = hf_hub_download("lmms-lab/OK-VQA", shard, repo_type="dataset")
        table = pq.read_table(path, columns=["question", "answers", "image"])
        data = table.to_pylist()
        for record in data:
            rows.append({
                "question": record["question"],
                "answers": list(record["answers"]),
                "image": record["image"]["bytes"],
            })
        if len(rows) >= limit:
            break
    random.Random(0).shuffle(rows)
    return rows[:limit]


def load_vqav2(limit):
    """Real VQAv2 validation subset (merve/vqav2-small).

    The split is sharded; shards are pulled in order until `limit` rows
    are available, so the evaluation set can be enlarged without changing
    the sampling procedure. This source provides only the majority answer,
    so the VQA-style score below reduces to normalised exact match.
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    rows = []
    for shard in range(7):
        name = "data/validation-0000%d-of-00007.parquet" % shard
        try:
            path = hf_hub_download("merve/vqav2-small", name,
                                   repo_type="dataset")
        except Exception:
            # Shards beyond the ones already fetched are optional; stop
            # early rather than fail when the hub is unreachable.
            break
        table = pq.read_table(
            path, columns=["question", "multiple_choice_answer", "image"])
        for record in table.to_pylist():
            rows.append({
                "question": record["question"],
                "answers": [record["multiple_choice_answer"]] * 10,
                "image": record["image"]["bytes"],
            })
        if len(rows) >= limit:
            break
    random.Random(0).shuffle(rows)
    return rows[:limit]


def load_gqa(limit, spatial_only=True):
    """Real GQA testdev-balanced split (lmms-lab/GQA).

    GQA ships questions and images in separate parquet files, joined on
    the image id.  When `spatial_only` is set we keep only the questions
    whose semantic annotation involves a relational or positional step,
    which is the spatial subset used for the relation analysis.
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    q_path = hf_hub_download(
        "lmms-lab/GQA",
        "testdev_balanced_instructions/testdev-00000-of-00001.parquet",
        repo_type="dataset")
    i_path = hf_hub_download(
        "lmms-lab/GQA",
        "testdev_balanced_images/testdev-00000-of-00001.parquet",
        repo_type="dataset")

    images = {}
    for record in pq.read_table(i_path).to_pylist():
        images[record["id"]] = record["image"]["bytes"]

    questions = pq.read_table(
        q_path, columns=["imageId", "question", "answer", "types", "semanticStr"]
    ).to_pylist()

    rows = []
    for record in questions:
        img = images.get(record["imageId"])
        if img is None:
            continue
        if spatial_only:
            types = record.get("types") or {}
            semantic = (record.get("semanticStr") or "").lower()
            detailed = str(types.get("detailed", "")).lower()
            is_spatial = ("relation" in detailed or "rel" in semantic
                          or "position" in semantic)
            if not is_spatial:
                continue
        rows.append({
            "question": record["question"],
            "answers": [record["answer"]] * 10,
            "image": img,
            "gqa_image_id": record["imageId"],
            "semantic_str": record.get("semanticStr") or "",
            "question_types": record.get("types") or {},
        })
    random.Random(0).shuffle(rows)
    return rows[:limit]


DATASETS = {
    "VQAv2": load_vqav2,
    "OK-VQA": load_okvqa,
    "GQA-spatial": load_gqa,
}


# -------------------------------------------------------------- metric

_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(r"[^a-z0-9 ]")


def normalize_answer(text):
    """The standard VQA answer normalisation (lowercase, strip articles
    and punctuation, collapse whitespace)."""
    text = text.lower().strip()
    text = _PUNCT.sub(" ", text)
    tokens = [t for t in text.split() if t and t not in _ARTICLES]
    return " ".join(tokens)


def vqa_accuracy(prediction, ground_truths):
    """VQA-style soft score: min(#matching references / 3, 1).

    With the single-reference VQAv2 and GQA loaders this is exact match after
    normalisation; OK-VQA retains its ten human references.
    """
    pred = normalize_answer(prediction)
    if not pred:
        return 0.0
    golds = [normalize_answer(g) for g in ground_truths]
    matches = sum(1 for g in golds if g == pred)
    return min(matches / 3.0, 1.0)


def bootstrap_ci(scores, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval for a mean VQA score.

    `scores` are the per-question VQA scores in [0, 1].  Returned values
    are in percent, matching the accuracies reported elsewhere.
    """
    if not scores:
        return None
    data = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(data), size=(n_boot, len(data)))
    means = data[idx].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": round(100.0 * float(data.mean()), 2),
            "low": round(100.0 * float(low), 2),
            "high": round(100.0 * float(high), 2),
            "half_width": round(100.0 * float(high - low) / 2.0, 2),
            "n": int(len(data))}


def paired_delta_ci(scores_a, scores_b, n_boot=10000, alpha=0.05, seed=0):
    """Bootstrap CI for the paired difference mean(a) - mean(b).

    The two conditions are scored on the same questions with the same
    weights, so pairing removes the question-difficulty variance and gives
    a much tighter interval than comparing two independent intervals.
    """
    if not scores_a or not scores_b or len(scores_a) != len(scores_b):
        return None
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta": round(100.0 * float(diff.mean()), 2),
            "low": round(100.0 * float(low), 2),
            "high": round(100.0 * float(high), 2),
            "significant": bool(low > 0 or high < 0),
            "n": int(len(diff))}


def image_fingerprint(row):
    """Stable image identifier without retaining a second copy of the image."""
    return hashlib.sha256(row["image"]).hexdigest()


def image_disjoint_split(rows, train_size, eval_size, seed=0):
    """Split by image so the same image cannot enter both partitions.

    Images are assigned as indivisible groups.  Extra questions from images
    selected for evaluation are discarded rather than moved into training.
    """
    needed = train_size + eval_size
    if len(rows) < needed:
        raise ValueError("need %d rows, only %d available" % (needed, len(rows)))

    groups = {}
    for index, row in enumerate(rows):
        key = image_fingerprint(row)
        groups.setdefault(key, []).append(index)

    def order_key(item):
        image_id, _ = item
        return hashlib.sha256(("%d:%s" % (seed, image_id)).encode("ascii")).hexdigest()

    ordered = sorted(groups.items(), key=order_key)
    weights = [len(indices) for _, indices in ordered]

    # Select whole images whose question counts sum exactly to eval_size.
    # A bitset dynamic program keeps this deterministic and avoids leaking
    # surplus questions from evaluation images into training.
    limit_mask = (1 << (eval_size + 1)) - 1
    reachable = 1
    prefixes = [1]
    for weight in weights:
        reachable = (reachable | (reachable << weight)) & limit_mask
        prefixes.append(reachable)
    if (reachable >> eval_size) & 1:
        goal = eval_size
    else:
        goal = reachable.bit_length() - 1
    if goal <= 0:
        raise ValueError("no non-empty image group fits the evaluation budget")

    selected_groups = []
    remaining = goal
    for position in range(len(ordered), 0, -1):
        image_id, indices = ordered[position - 1]
        weight = len(indices)
        if remaining < weight:
            continue
        if (prefixes[position - 1] >> (remaining - weight)) & 1:
            selected_groups.append((image_id, indices))
            remaining -= weight
    if remaining != 0:
        raise ValueError("could not reconstruct the image split")

    eval_image_ids = {image_id for image_id, _ in selected_groups}
    eval_indices = [i for _, indices in selected_groups for i in indices]
    train_indices = [i for image_id, indices in ordered
                     if image_id not in eval_image_ids for i in indices]
    if len(eval_indices) < eval_size:
        raise ValueError("image split produced %d evaluation questions, "
                         "fewer than %d" % (len(eval_indices), eval_size))
    if len(train_indices) < train_size:
        raise ValueError("image split produced %d training questions, "
                         "fewer than %d" % (len(train_indices), train_size))

    rng = random.Random(seed + 991)
    rng.shuffle(eval_indices)
    rng.shuffle(train_indices)
    eval_rows = [rows[i] for i in eval_indices[:eval_size]]
    train_rows = [rows[i] for i in train_indices[:train_size]]
    audit = {
        "strategy": "image_disjoint",
        "seed": seed,
        "source_questions": len(rows),
        "source_unique_images": len(groups),
        "evaluation_questions": len(eval_rows),
        "training_questions": len(train_rows),
        "evaluation_unique_images": len({image_fingerprint(r) for r in eval_rows}),
        "training_unique_images": len({image_fingerprint(r) for r in train_rows}),
        "shared_images": len({image_fingerprint(r) for r in eval_rows}
                             & {image_fingerprint(r) for r in train_rows}),
        "discarded_questions": len(rows) - len(eval_rows) - len(train_rows),
    }
    return train_rows, eval_rows, audit


def _cluster_aggregates(scores, cluster_ids):
    """Return per-cluster score sums and question counts."""
    grouped = {}
    if len(scores) != len(cluster_ids):
        raise ValueError("scores and cluster ids differ in length")
    for score, cluster in zip(scores, cluster_ids):
        total, count = grouped.get(str(cluster), (0.0, 0))
        grouped[str(cluster)] = (total + float(score), count + 1)
    keys = sorted(grouped)
    sums = np.asarray([grouped[k][0] for k in keys], dtype=np.float64)
    counts = np.asarray([grouped[k][1] for k in keys], dtype=np.float64)
    return keys, sums, counts


def cluster_bootstrap_ci(scores, cluster_ids, n_boot=10000, alpha=0.05,
                         seed=0):
    """Percentile bootstrap that resamples independent image clusters."""
    if not scores:
        return None
    keys, sums, counts = _cluster_aggregates(scores, cluster_ids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    sampled_sums = sums[idx].sum(axis=1)
    sampled_counts = counts[idx].sum(axis=1)
    means = sampled_sums / sampled_counts
    observed = float(np.asarray(scores, dtype=np.float64).mean())
    low, high = np.percentile(means, [100 * alpha / 2,
                                      100 * (1 - alpha / 2)])
    return {"mean": round(100.0 * observed, 2),
            "low": round(100.0 * float(low), 2),
            "high": round(100.0 * float(high), 2),
            "half_width": round(100.0 * float(high - low) / 2.0, 2),
            "n": int(len(scores)),
            "clusters": int(len(keys)),
            "unit": "image"}


def paired_cluster_delta_ci(scores_a, scores_b, cluster_ids,
                            n_boot=10000, alpha=0.05, seed=0):
    """Paired interval for a difference, resampling image clusters."""
    if not scores_a or not scores_b or len(scores_a) != len(scores_b):
        return None
    if len(cluster_ids) != len(scores_a):
        raise ValueError("cluster ids do not match the paired scores")
    diff = (np.asarray(scores_a, dtype=np.float64)
            - np.asarray(scores_b, dtype=np.float64))
    keys, sums, counts = _cluster_aggregates(diff, cluster_ids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    sampled_sums = sums[idx].sum(axis=1)
    sampled_counts = counts[idx].sum(axis=1)
    means = sampled_sums / sampled_counts
    observed = float(diff.mean())
    low, high = np.percentile(means, [100 * alpha / 2,
                                      100 * (1 - alpha / 2)])
    return {"delta": round(100.0 * observed, 2),
            "low": round(100.0 * float(low), 2),
            "high": round(100.0 * float(high), 2),
            "significant": bool(low > 0 or high < 0),
            "n": int(len(diff)),
            "clusters": int(len(keys)),
            "unit": "image"}


def save_json(name, payload):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with io.open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


class Timer(object):
    def __enter__(self):
        torch.cuda.synchronize()
        self.start = time.time()
        return self

    def __exit__(self, *args):
        torch.cuda.synchronize()
        self.elapsed = time.time() - self.start
