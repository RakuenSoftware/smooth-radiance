#!/usr/bin/env python3
"""Frozen-manifest standard benchmark protocol & accidental prefix-cache contamination detector
(ported from Strata docs/BENCHMARK_PROTOCOL.md).

Verifies fixture SHA-256 hashes before benchmarking and automatically flags any benchmark run
as nonconforming if unexpected prefix-cache reuse occurs
(`cached_tokens > max_shared_prefix_tokens + 8`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from typing import Any, Dict, List


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_manifest(manifest: Dict[str, Any], fixtures: Dict[str, str]) -> List[str]:
    """Verify every fixture in `manifest['fixtures']` matches its frozen SHA-256 digest."""
    errors: List[str] = []
    for name, expected_sha in manifest.get("fixtures", {}).items():
        if name not in fixtures:
            errors.append(f"missing fixture: {name}")
            continue
        actual = sha256_text(fixtures[name])
        if actual != expected_sha:
            errors.append(f"fixture {name} hash mismatch: expected {expected_sha}, got {actual}")
    return errors


def check_prefix_contamination(
    cached_tokens: int,
    max_shared_prefix_tokens: int = 0,
    tolerance: int = 8,
) -> Dict[str, Any]:
    """Flag nonconforming benchmark runs where unexpected prefix-cache hits inflate TTFT/prefill."""
    limit = max(0, int(max_shared_prefix_tokens)) + max(0, int(tolerance))
    contaminated = int(cached_tokens) > limit
    return {
        "conforming": not contaminated,
        "cached_tokens": int(cached_tokens),
        "allowed_max_cached_tokens": limit,
        "reason": (
            f"unexpected prefix-cache reuse ({cached_tokens} > {limit})"
            if contaminated
            else "ok"
        ),
    }


def summarize_benchmark_runs(
    prefill_tps: List[float],
    decode_tps: List[float],
    cached_tokens_list: List[int],
    max_shared_prefix_tokens: int = 0,
) -> Dict[str, Any]:
    checks = [check_prefix_contamination(c, max_shared_prefix_tokens) for c in cached_tokens_list]
    conforming = all(c["conforming"] for c in checks)

    def _median(vals: List[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])

    return {
        "conforming": conforming,
        "runs": len(decode_tps),
        "median_prefill_tps": _median(prefill_tps),
        "median_decode_tps": _median(decode_tps),
        "contamination_checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen-manifest benchmark conformance checker")
    ap.add_argument("--cached", type=int, default=0, help="Observed cached tokens")
    ap.add_argument("--max-shared", type=int, default=0, help="Allowed shared prefix tokens")
    args = ap.parse_args()
    res = check_prefix_contamination(args.cached, args.max_shared)
    print(json.dumps(res, indent=2))
    return 0 if res["conforming"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
