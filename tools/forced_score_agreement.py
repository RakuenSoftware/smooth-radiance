#!/usr/bin/env python3
"""Teacher-forced distribution & corruption agreement checker (ported from Basalt
tools/distribution_agreement.py & tools/forced_score_agreement.py).

Compares two JSONL traces of per-position top-K logprobs/logits (build A vs build B) to
distinguish benign floating-point tie-flips (<0.05 nats, tiny top-2 margin) from real kernel
or memory-race regressions (>=1.0 nat divergence).
"""
import argparse
import json
import math
import sys


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def kl_sparse(pa, pb, eps=1e-12):
    keys = set(pa.keys()) | set(pb.keys())
    kl = 0.0
    for k in keys:
        a = max(eps, float(pa.get(k, 0.0)))
        b = max(eps, float(pb.get(k, 0.0)))
        kl += a * math.log(a / b)
    return kl


def main():
    ap = argparse.ArgumentParser(description="Compare teacher-forced A/B logit distributions")
    ap.add_argument("trace_a", help="Reference JSONL trace (each line: {top_probs:{tok:p}, forced_logp:float})")
    ap.add_argument("trace_b", help="Candidate JSONL trace")
    ap.add_argument("--noise-nat", type=float, default=0.05, help="Benign numeric noise threshold (nats)")
    ap.add_argument("--corrupt-nat", type=float, default=1.0, help="Hard corruption threshold (nats)")
    args = ap.parse_args()

    ra, rb = load_jsonl(args.trace_a), load_jsonl(args.trace_b)
    n = min(len(ra), len(rb))
    if n == 0:
        print("No comparable positions found.", file=sys.stderr)
        return 1

    max_kl = 0.0
    sum_kl = 0.0
    max_dnll = 0.0
    tie_flips = 0
    hard_flips = 0
    corrupt_positions = 0

    for i in range(n):
        pa = ra[i].get("top_probs", {})
        pb = rb[i].get("top_probs", {})
        kl = kl_sparse(pa, pb)
        sum_kl += kl
        max_kl = max(max_kl, kl)

        if "forced_logp" in ra[i] and "forced_logp" in rb[i]:
            dnll = abs(float(ra[i]["forced_logp"]) - float(rb[i]["forced_logp"]))
            max_dnll = max(max_dnll, dnll)
            if dnll >= args.corrupt_nat:
                corrupt_positions += 1

        sa = sorted(pa.items(), key=lambda kv: -float(kv[1]))
        sb = sorted(pb.items(), key=lambda kv: -float(kv[1]))
        if sa and sb and sa[0][0] != sb[0][0]:
            margin = float(sa[0][1]) - (float(sa[1][1]) if len(sa) > 1 else 0.0)
            if margin < 0.02:
                tie_flips += 1
            else:
                hard_flips += 1

    report = {
        "positions": n,
        "mean_kl_nats": sum_kl / n,
        "max_kl_nats": max_kl,
        "max_forced_dnll_nats": max_dnll,
        "benign_tie_flips": tie_flips,
        "hard_top1_flips": hard_flips,
        "corrupt_positions_ge_1nat": corrupt_positions,
        "verdict": "CORRUPT" if corrupt_positions > 0 else (
            "REGRESSION" if max_kl > args.noise_nat * 4 else "OK"
        ),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["verdict"] == "OK" else 2


if __name__ == "__main__":
    sys.exit(main())
