# -*- coding: utf-8 -*-
"""Measure actual prefix tensor lengths from the released pooling code."""

import os
import sys
from types import SimpleNamespace

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import model as M

common.setup_env()

from transformers import AutoConfig, CLIPImageProcessor, CLIPVisionModel


def main():
    common.set_seed(0)
    clip = CLIPVisionModel.from_pretrained(
        common.CLIP_ID, dtype=torch.bfloat16).cuda().eval()
    text_config = AutoConfig.from_pretrained(common.LLM_ID)
    llm_stub = SimpleNamespace(config=text_config)
    processor = CLIPImageProcessor.from_pretrained(common.CLIP_ID)
    batch_size = 2
    images = [Image.new("RGB", (224, 224), (128, 128, 128))
              for _ in range(batch_size)]
    pixel_values = processor(images=images, return_tensors="pt")[
        "pixel_values"].cuda().to(torch.bfloat16)

    results = {}
    legacy = {}
    for n_visual in (6, 9, 18, 36):
        side = int(n_visual ** 0.5)
        actual = side * side
        legacy[str(n_visual)] = {
            "configured_n_visual": n_visual,
            "legacy_pool_side": side,
            "legacy_caption_length": actual,
            "legacy_bridge_total_length": 4 * actual,
            "reported_as_matched_total": 4 * n_visual,
            "actually_matched": 4 * actual == 4 * n_visual,
        }
    for total in (24, 36, 72, 144):
        level_tokens = total // 4
        caption_tokens = total
        cfg = M.BridgeCfg(clip, llm_stub, rank=64,
                          n_visual=level_tokens)
        extractor = M.HierarchicalCacheExtractor(cfg, clip).cuda().eval()
        with torch.no_grad():
            cache, coords = extractor(pixel_values)
        bridge_level = int(cache[M.LAYER_NAMES[0]]["K"].shape[1])
        bridge_total = bridge_level * len(M.LAYER_NAMES)
        hidden = torch.zeros(
            batch_size, cfg.grid * cfg.grid, cfg.vision_dim,
            dtype=torch.bfloat16, device="cuda")
        caption_prefix = M.HierarchicalCacheExtractor._pool2d(
            hidden, cfg.grid, caption_tokens)
        full_coords = torch.stack([
            torch.arange(cfg.grid).repeat_interleave(cfg.grid),
            torch.arange(cfg.grid).repeat(cfg.grid),
        ], dim=1).float().unsqueeze(0).expand(batch_size, -1, -1)
        coordinate_prefix = M.HierarchicalCacheExtractor._pool_coords(
            full_coords, cfg.grid, caption_tokens)
        results[str(total)] = {
            "requested_total_prefix": total,
            "bridge_tokens_per_level": level_tokens,
            "bridge_level_tensor_length": bridge_level,
            "bridge_total_tensor_length": bridge_total,
            "bridge_pool_grid": list(M.factor_grid(level_tokens, cfg.grid)),
            "caption_tensor_length": int(caption_prefix.shape[1]),
            "caption_coordinate_length": int(coordinate_prefix.shape[1]),
            "caption_pool_grid": list(M.factor_grid(caption_tokens, cfg.grid)),
            "matched": bridge_total == caption_prefix.shape[1] == total,
        }
        print(total, results[str(total)], flush=True)

    path = common.save_json("prefix_length_audit.json", {
        "source": "actual CLIP patch tensors through released pooling code",
        "batch_size": batch_size,
        "device": common.device_report(),
        "lengths": results,
        "legacy_square_pooling_audit": legacy,
    })
    print("saved ->", path, flush=True)


if __name__ == "__main__":
    main()
