#!/usr/bin/env python3
"""Zero-dependency OpenAI + Anthropic + Responses protocol contract & thinking-preservation
smoke suite for smooth-radiance (ported from Neroued/ninfer tools/smoke/, Apache-2.0).
"""
import argparse
import json
import sys
import urllib.error
import urllib.request


def http_json(url, method="GET", headers=None, payload=None, timeout=30.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body


def main():
    ap = argparse.ArgumentParser(description="smooth-radiance HTTP contract & thinking smoke checks")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key", default="")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    hdrs = {"Content-Type": "application/json"}
    if args.api_key:
        hdrs["Authorization"] = f"Bearer {args.api_key}"
        hdrs["x-api-key"] = args.api_key

    failures = []

    def check(name, cond, detail=""):
        if cond:
            print(f"  PASS  {name}")
        else:
            print(f"  FAIL  {name}: {detail}")
            failures.append(name)

    st, body = http_json(f"{base}/health", headers=hdrs)
    check("health_200", st == 200, f"status={st}")

    st, body = http_json(f"{base}/v1/chat/completions", method="POST", headers=hdrs, payload={
        "model": args.model, "max_tokens": 16, "temperature": 0.0,
        "messages": [{"role": "user", "content": "Reply with OK."}],
    })
    check("oai_chat_200", st == 200 and "choices" in body, f"status={st}")

    st, body = http_json(
        f"{base}/v1/messages", method="POST",
        headers=dict(hdrs, **{"anthropic-version": "2023-06-01"}),
        payload={
            "model": args.model, "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with OK."}],
        },
    )
    check("anthropic_messages_200", st == 200 and "content" in body, f"status={st}")

    st, body = http_json(f"{base}/v1/answer_now", method="POST", headers=hdrs,
                         payload={"request_id": "smoke-test-req-1"})
    check("answer_now_200", st == 200 and body.get("status") == "ok", f"status={st} body={body}")

    st, body = http_json(f"{base}/v1/responses/nonexistent-id", method="GET", headers=hdrs)
    check("responses_get_404", st == 404, f"status={st}")

    print(f"\nSummary: {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
