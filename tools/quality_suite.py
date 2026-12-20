#!/usr/bin/env python3
"""Whole-conversation bootstrap paired quality suite & strided sliding-window perplexity evaluator
(ported from Basalt docs/precision/quality-suite.md & Neroued/ninfer apps/perplexity/evaluation.cpp).

Fixes the 3-5x standard-error underestimate of naive per-token SE by resampling whole
conversations when computing paired A/B KLD / NLL / top-1 confidence intervals, and provides
strided sliding-window perplexity scoring over [previous_end, end) with full preceding context.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from typing import List, Sequence, Tuple


def plan_strided_windows(n_tokens: int, context: int, stride: int) -> List[Tuple[int, int, int]]:
    """Plan strided sliding windows returning `(win_start, score_start, win_end)` tuples.

    Scores only each window's suffix `[score_start, win_end)` while conditioning on the full
    preceding context `[win_start, win_end)`, eliminating independent-chunk boundary inflation.
    """
    if n_tokens <= 1 or context <= 1 or stride <= 0:
        return []
    eff_stride = min(stride, context - 1)
    windows: List[Tuple[int, int, int]] = []
    prev_end = 0
    end = min(n_tokens, context)
    while end <= n_tokens:
        start = max(0, end - context)
        score_start = 1 if prev_end == 0 else prev_end
        if score_start < end:
            windows.append((start, score_start, end))
        if end == n_tokens:
            break
        prev_end = end
        end = min(n_tokens, end + eff_stride)
    return windows


def strided_perplexity(token_nlls: Sequence[float]) -> float:
    """Compute perplexity exp(mean(NLL)) over scored token negative log-likelihoods."""
    if not token_nlls:
        return float("nan")
    mean_nll = sum(token_nlls) / float(len(token_nlls))
    return math.exp(mean_nll)


def paired_conversation_bootstrap(
    conv_a_kld: Sequence[float],
    conv_b_kld: Sequence[float],
    conv_weights: Sequence[int] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired A/B delta (B - A) with whole-conversation bootstrap 95% CI and standard error.

    Each element represents one whole conversation's assistant-row-only mean KLD (or NLL),
    optionally weighted by each conversation's assistant token count `conv_weights`.
    """
    n = min(len(conv_a_kld), len(conv_b_kld))
    if n == 0:
        return {"n_conversations": 0, "delta_mean": 0.0, "se": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    weights = [1] * n if conv_weights is None else [max(1, int(w)) for w in conv_weights[:n]]
    diffs = [float(conv_b_kld[i]) - float(conv_a_kld[i]) for i in range(n)]

    total_w = float(sum(weights))
    obs_delta = sum(diffs[i] * weights[i] for i in range(n)) / total_w

    rng = random.Random(seed)
    boot_vals: List[float] = []
    for _ in range(max(100, n_boot)):
        num = 0.0
        den = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            w = float(weights[idx])
            num += diffs[idx] * w
            den += w
        boot_vals.append(num / den)
    boot_vals.sort()
    mean_b = sum(boot_vals) / len(boot_vals)
    var_b = sum((x - mean_b) ** 2 for x in boot_vals) / max(1, len(boot_vals) - 1)
    se = math.sqrt(var_b)
    lo = boot_vals[int(0.025 * len(boot_vals))]
    hi = boot_vals[min(len(boot_vals) - 1, int(0.975 * len(boot_vals)))]
    return {
        "n_conversations": n,
        "delta_mean": obs_delta,
        "se": se,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "significant_regression": lo > 0.0,
        "significant_improvement": hi < 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Paired conversation-bootstrap quality & strided PPL tool")
    ap.add_argument("--plan-windows", nargs=3, type=int, metavar=("N_TOKENS", "CTX", "STRIDE"),
                    help="Print strided perplexity window schedule")
    args = ap.parse_args()
    if args.plan_windows:
        n_tok, ctx, stride = args.plan_windows
        print(json.dumps(plan_strided_windows(n_tok, ctx, stride)))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
