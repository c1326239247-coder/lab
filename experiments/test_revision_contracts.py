# -*- coding: utf-8 -*-
"""Regression contracts for the second-round revision.

These tests target the exact failures identified in review: rectangular
token pooling, genuinely matched prefix lengths, image-disjoint splitting,
and clustered uncertainty estimation.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import model as M


def test_rectangular_pooling_and_matched_lengths():
    grid = 16
    values = torch.arange(grid * grid, dtype=torch.float32)
    hidden = values.view(1, grid * grid, 1).expand(-1, -1, 4)
    coords = torch.stack([
        torch.arange(grid).repeat_interleave(grid),
        torch.arange(grid).repeat(grid),
    ], dim=1).float().unsqueeze(0)

    bridge_totals = [24, 36, 72, 144]
    for total in bridge_totals:
        level_tokens = total // 4
        assert M.factor_grid(level_tokens, grid) == {
            6: (2, 3), 9: (3, 3), 18: (3, 6), 36: (6, 6)
        }[level_tokens]
        pooled = M.HierarchicalCacheExtractor._pool2d(
            hidden, grid, level_tokens)
        pooled_coords = M.HierarchicalCacheExtractor._pool_coords(
            coords, grid, level_tokens)
        assert pooled.shape[1] == level_tokens
        assert pooled_coords.shape[1] == level_tokens
        assert 4 * pooled.shape[1] == total

    for total in bridge_totals:
        caption = M.HierarchicalCacheExtractor._pool2d(hidden, grid, total)
        assert caption.shape[1] == total


def test_image_disjoint_split():
    rows = []
    for image in range(20):
        for question in range(3):
            rows.append({
                "image": ("image-%d" % image).encode("ascii"),
                "question": "q%d-%d" % (image, question),
            })
    train, evaluation, audit = common.image_disjoint_split(
        rows, train_size=28, eval_size=18, seed=7)
    assert len(train) == 28
    assert len(evaluation) == 18
    assert audit["shared_images"] == 0
    assert set(common.image_fingerprint(r) for r in train).isdisjoint(
        set(common.image_fingerprint(r) for r in evaluation))


def test_image_cluster_bootstrap_uses_image_units():
    scores = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    clusters = ["a", "a", "b", "b", "c", "d"]
    block = common.cluster_bootstrap_ci(
        scores, clusters, n_boot=500, seed=3)
    assert block["n"] == 6
    assert block["clusters"] == 4
    assert block["unit"] == "image"
    paired = common.paired_cluster_delta_ci(
        scores, [0.0] * len(scores), clusters, n_boot=500, seed=3)
    assert paired["clusters"] == 4


def main():
    tests = [
        test_rectangular_pooling_and_matched_lengths,
        test_image_disjoint_split,
        test_image_cluster_bootstrap_uses_image_units,
    ]
    for test in tests:
        test()
        print("PASS:", test.__name__)
    print("%d / %d revision contracts passed" % (len(tests), len(tests)))


if __name__ == "__main__":
    main()
