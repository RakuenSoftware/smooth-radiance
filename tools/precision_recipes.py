#!/usr/bin/env python3
"""Empirical layer/tensor quantization sensitivity recipes & F16->BF16/F32 vision projector
normalization rules (distilled from Neroued/ninfer official_recipes.py and Basalt
docs/precision/{qwen38-27b,qwen38-flash-next,qwen4-35b-a3b,inkling2}.md & pack_vision.py).

Use to validate or generate smooth-radiance conversion recipes without hitting perplexity collapse
on sensitive layers/tensors.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Dict, List


MODEL_RECIPES: Dict[str, List[dict]] = {
    "qwen3.6-27b-nvfp4": [
        {"pattern": r"layers\.([0-9]|1[0-9]|2[0-3])\.self_attn\.[qkv]_proj", "dtype": "BF16",
         "reason": "Attention Q/K/V in layers < 24 collapse under NVFP4"},
        {"pattern": r"layers\.(3|7)\.self_attn\.o_proj", "dtype": "BF16",
         "reason": "attention/output in layers 3, 7 require BF16"},
        {"pattern": r"layers\.4\.gdn\.o_proj", "dtype": "BF16",
         "reason": "gdn/output in layer 4 requires BF16"},
        {"pattern": r"gdn\.[ab]_proj", "dtype": "BF16",
         "reason": "All GDN decay/update projections must remain unquantized"},
        {"pattern": r"lm_head|embed_tokens", "dtype": "Q8_0",
         "reason": "Preserve embedding/LM head precision"},
        {"pattern": r".*", "dtype": "NVFP4", "reason": "Default linear weight format"},
    ],
    "qwen3.8-27b-nvfp4": [
        {"pattern": r"layers\.([5][6-9]|[6-9][0-9])\.mlp\.", "dtype": "FP8",
         "reason": "MLP layers 56+ must stay FP8"},
        {"pattern": r"self_attn\.|gdn\.|lm_head", "dtype": "FP8",
         "reason": "Attention, GDN, and LM head stay FP8 (NVFP4 head costs +0.0058 KLD / -1.0% top-1)"},
        {"pattern": r"layers\.([0-9]|[1-4][0-9]|5[0-5])\.mlp\.", "dtype": "NVFP4",
         "reason": "MLP layers < 56 safe at NVFP4"},
        {"pattern": r".*", "dtype": "FP8", "reason": "Fallback precision"},
    ],
    "qwen3.6-35b-a3b": [
        {"pattern": r"gdn\.[ab]_proj|router|shared_score", "dtype": "BF16",
         "reason": "GDN a/b, MoE router, and shared_score must stay unquantized"},
        {"pattern": r"layers\.(34|38|39)\.mlp\.experts\..*\.down_proj", "dtype": "Q6_K",
         "reason": "MoE down_proj in layers 34, 38, 39 requires Q6"},
        {"pattern": r"mlp\.experts\..*\.down_proj", "dtype": "Q5_K",
         "reason": "MoE down_proj needs Q5"},
        {"pattern": r"mlp\.experts\.", "dtype": "Q4_K",
         "reason": "Routed gate/up projections"},
        {"pattern": r".*", "dtype": "Q8_0",
         "reason": "Non-expert projections stay Q8"},
    ],
    "qwen3.8-flash-next": [
        {"pattern": r"router|gdn\.[ab]_proj|indexer|ple\.[kv]", "dtype": "BF16",
         "reason": "Router, GDN a/b, indexer, and PLE K/V must stay BF16"},
        {"pattern": r"self_attn\.|shared_expert|lm_head", "dtype": "Q8_0",
         "reason": "Q6_K vs Q8_0 dense projections causes 0.0059 of total 0.009 KLD gap"},
        {"pattern": r"mlp\.experts\.", "dtype": "HC8",
         "reason": "HC8 is statistically lossless (dKLD -0.0002) for routed experts"},
        {"pattern": r".*", "dtype": "Q8_0", "reason": "Default dense precision"},
    ],
    "inkling-2-mini": [
        {"pattern": r"layers\.(20|21|22|23)\.mlp\.experts\.", "dtype": "MXFP8",
         "reason": "Layers 20-23 routed experts must stay MXFP8/Q8_0 (NVFP4 raises KLD 0.00265->0.00431)"},
        {"pattern": r"w\.proj|w\.out", "dtype": "Q8_0",
         "reason": "w.proj/w.out must stay Q8_0 (MXFP8 causes 4.9x L2 error and raises KLD to 0.00421)"},
        {"pattern": r"mlp\.experts\.", "dtype": "NVFP4",
         "reason": "Earlier routed experts safe at NVFP4 (prefer two-term FP4 activations)"},
        {"pattern": r".*", "dtype": "Q8_0", "reason": "Dense/attention weights"},
    ],
    "vision-tower": [
        {"pattern": r"patch_embedding", "dtype": "Q6_K", "reason": "Patch embedding sensitivity"},
        {"pattern": r"merger\.", "dtype": "Q8_0", "reason": "Vision-language merger stays Q8"},
        {"pattern": r"attn\.o_proj|mlp\.fc2", "dtype": "Q5_K", "reason": "Output projections need Q5"},
        {"pattern": r"attn\.[qkv]_proj|mlp\.fc1", "dtype": "Q4_K", "reason": "Input projections safe at Q4"},
        {"pattern": r".*", "dtype": "BF16", "reason": "Norms/biases stay BF16/F32"},
    ],
    "dflash2-drafter": [
        {"pattern": r"(attention_conv|mlp_conv)\.kernel_projection|candidate_selector\.hidden_projection",
         "dtype": "BF16", "reason": "Conv kernel & selector hidden projections stay BF16/FP32"},
        {"pattern": r"codebook|proj|linear", "dtype": "Q8_0",
         "reason": "Linear projections & predecessor/successor codebooks safe at Q8_G32_FP16"},
        {"pattern": r".*", "dtype": "BF16", "reason": "Default drafter precision"},
    ],
}


def resolve_tensor_dtype(recipe_name: str, tensor_name: str) -> dict:
    """Resolve the empirically validated target dtype for `tensor_name` under `recipe_name`."""
    rules = MODEL_RECIPES[recipe_name]
    for rule in rules:
        if re.search(rule["pattern"], tensor_name):
            return {"tensor": tensor_name, "dtype": rule["dtype"], "reason": rule["reason"]}
    return {"tensor": tensor_name, "dtype": "BF16", "reason": "fallback"}


def normalize_mmproj_tensor_dtype(tensor_name: str, arch: str = "qwen") -> str:
    """Basalt pack_vision.py F16->BF16/F32 projector normalization rules."""
    if tensor_name.endswith(".bias") or "norm" in tensor_name or "ln_" in tensor_name:
        return "F32"
    if tensor_name.startswith("mm.") and tensor_name.endswith(".weight"):
        return "F32" if arch == "hy_v4_flash" else "BF16"
    if tensor_name.startswith("v.blk.") and tensor_name.endswith(".weight"):
        return "BF16"
    return "BF16"


def main() -> int:
    ap = argparse.ArgumentParser(description="Empirical layer/tensor precision recipe resolver")
    ap.add_argument("--list", action="store_true", help="List available precision recipes")
    ap.add_argument("--recipe", type=str, help="Recipe name")
    ap.add_argument("--tensor", type=str, help="Single tensor name to classify")
    args = ap.parse_args()
    if args.list:
        print(json.dumps(sorted(MODEL_RECIPES.keys()), indent=2))
        return 0
    if args.recipe:
        if args.recipe not in MODEL_RECIPES:
            print(f"unknown recipe: {args.recipe}", file=sys.stderr)
            return 2
        if args.tensor:
            print(json.dumps(resolve_tensor_dtype(args.recipe, args.tensor), indent=2))
        else:
            print(json.dumps(MODEL_RECIPES[args.recipe], indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
