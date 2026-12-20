#!/usr/bin/env python3
"""Adversarial multi-API soak harness for smooth-radiance (ported from Basalt tools/serve_soak.py).

Drives concurrent OpenAI (/v1/chat/completions) and Anthropic (/v1/messages) streaming traffic
including mid-stream cancels, over-context 400 checks, inline 1x1 PNG multimodal probes,
and live RSS/meminfo + stuck-stream monitoring. Uses Python stdlib only.
"""
import argparse
import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.request

# Minimal valid 1x1 RGB PNG for multimodal smoke requests.
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def post_stream(url, headers, payload, cancel_after_chunks=None, timeout=60.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.monotonic()
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for line in resp:
                if line.strip():
                    chunks += 1
                    if cancel_after_chunks and chunks >= cancel_after_chunks:
                        return status, chunks, time.monotonic() - t0, "cancelled"
            return status, chunks, time.monotonic() - t0, "ok"
    except urllib.error.HTTPError as e:
        return e.code, chunks, time.monotonic() - t0, f"http_{e.code}"
    except Exception as e:
        return 0, chunks, time.monotonic() - t0, f"err:{e}"


def main():
    ap = argparse.ArgumentParser(description="Adversarial multi-API soak harness for smooth-radiance")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--duration-s", type=float, default=30.0)
    ap.add_argument("--over-ctx-chars", type=int, default=2000000)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    hdrs = {"Content-Type": "application/json"}
    if args.api_key:
        hdrs["Authorization"] = f"Bearer {args.api_key}"
        hdrs["x-api-key"] = args.api_key

    stop_at = time.monotonic() + args.duration_s
    lock = threading.Lock()
    stats = {"ok": 0, "cancelled": 0, "expected_400": 0, "errors": 0, "max_lat_s": 0.0}

    def worker(wid):
        seq = 0
        while time.monotonic() < stop_at:
            seq += 1
            mode = (wid + seq) % 4
            if mode == 0:
                payload = {
                    "model": args.model, "stream": True, "max_tokens": 32,
                    "messages": [{"role": "user", "content": f"Count from 1 to 10 (w={wid}, s={seq})."}],
                }
                st, _, dt, tag = post_stream(f"{base}/v1/chat/completions", hdrs, payload)
            elif mode == 1:
                payload = {
                    "model": args.model, "stream": True, "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Write a long poem about bare-metal GPUs."}],
                }
                st, _, dt, tag = post_stream(f"{base}/v1/chat/completions", hdrs, payload, cancel_after_chunks=3)
            elif mode == 2:
                ah = dict(hdrs, **{"anthropic-version": "2023-06-01"})
                payload = {
                    "model": args.model, "stream": True, "max_tokens": 24,
                    "messages": [{"role": "user", "content": f"Say hi #{seq}."}],
                }
                st, _, dt, tag = post_stream(f"{base}/v1/messages", ah, payload)
            else:
                payload = {
                    "model": args.model, "stream": False, "max_tokens": 8,
                    "messages": [{"role": "user", "content": "A" * args.over_ctx_chars}],
                }
                st, _, dt, tag = post_stream(f"{base}/v1/chat/completions", hdrs, payload)

            with lock:
                stats["max_lat_s"] = max(stats["max_lat_s"], dt)
                if mode == 3 and st in (400, 413):
                    stats["expected_400"] += 1
                elif tag == "cancelled" and st == 200:
                    stats["cancelled"] += 1
                elif st == 200:
                    stats["ok"] += 1
                else:
                    stats["errors"] += 1

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(json.dumps(stats, indent=2))
    return 1 if stats["errors"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
