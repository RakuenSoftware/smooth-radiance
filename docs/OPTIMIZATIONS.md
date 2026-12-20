# Smooth-Radiance Optimizations, KV Cache Formats & Serving Features

This guide documents the KV cache format trade-offs (especially **`i6r` / `i8` / `fp8` vs `k8v4` / `k8v5`** on AMD RDNA3/RDNA4), live serving/API features, scheduler/offload tuning knobs, and diagnostic/evaluation tools added in Smooth-Radiance.

---

## 1. KV Cache Formats & Real-World Speed (`--kv-cache-dtype`)

### Choosing a KV Cache Format on AMD RDNA3 (`gfx1100`) & RDNA4 (`gfx1201`)

| Format (`kv-cache-dtype`) | Status in Smooth-Radiance | VRAM vs `bf16` | Quality vs `bf16` | Short/Med Context & Prefill Speed | Long-Context Decode (≥64K–256K) | Recommendation |
|---|---|---:|---|---|---|---|
| **`bf16`** (default) | Live GPU (`libr3d`/`libr4d`/`libcuda`) | 100% | Reference | Fastest (baseline) | HBM-bandwidth-bound | Use when VRAM is plentiful |
| **`fp8`** / **`i8`** | **Live GPU** (`libr3d`/`libr4d`) | ~52% | Virtually lossless | **Fastest compressed** (1-byte aligned loads, WMMA/FP8-friendly) | **~1.7–1.9× faster than `bf16`** | **Best default for speed + quality** |
| **`i6r`** (Hadamard-rotated 6-bit) | **Live GPU** (`libr3d`/`libr4d`) | **~40%** | Near-lossless | Fast (planar coalesced loads, 1 FP16 scale/head, no `min` offset) | **~2.0–2.3× faster than `bf16`** | **Best sub-8-bit format on AMD RDNA3/4** |
| **`i4r`** (Hadamard-rotated 4-bit) | **Live GPU** (`libr3d`/`libr4d`) | **~27%** | Slight KLD increase | Moderate | Highest context capacity | Use only when `i6r` does not fit |
| `k8v5` (Hadamard `Q8_0` K + `Q5_1` V) | Host codec/reference (`core/mem/kv_k8v5_had.h`) | 45.3% | Statistically lossless (`+0.00008` to `+0.0004` dKLD) | **Slower than `i8`/`fp8`/`i6r`** (per-32 `Q5_1` bit-unpacking ALU bottleneck) | ~1.7–2.0× vs `bf16` (~1.05–1.12× vs `i8` only if planar SoA) | Prefer **`i6r`** on AMD RDNA3/4 (smaller VRAM *and* faster) |
| `k8v4` (`Q8` K + 4-bit V) | Host codec/reference (`core/mem/kv_k8v4_fp.h`) | ~39–41% | Worse than `k8v5` by `+0.0051` KLD | **Slow** (VALU dequant + uncoalesced sub-byte loads) | Slower than `i6r` / `i4r` | Prefer **`i6r`** or **`i4r`** |

### Why Is `k8v4` So Slow — and What Speed Does Hadamard `k8v5` Actually Get?

1. **The Hadamard rotation itself is NOT the bottleneck.**
   - Fast Walsh-Hadamard Transform (FWHT) runs **once on `Q` at load** and **once on the attention output `O` at the final merge** (`O(D log D)` register/DPP shuffles, ~15–20 instructions per head). It does **not** run inside the `N`-token KV scan loop, so its runtime cost is negligible (<1–2%).
2. **Why `k8v4` is dog slow:**
   - **VALU bit-unpacking inside the inner loop:** Every single KV token in the attention loop has to unpack sub-byte nibbles, load per-group FP16 scale (and `min`), convert to FP32, and run scalar/VALU FMAs instead of matrix/WMMA instructions. At short/medium contexts (≤32K), prefill, or speculative verify (`M ≥ 4`), VALU instruction overhead completely overshadows HBM bandwidth savings.
   - **Unaligned block strides:** Interleaved GGUF-style blocks (`Q8_0` = 34 B/32 elems, `Q5_1` = 24 B/32 elems) break 16-byte/32-byte GPU memory coalescing unless split into planar Structure-of-Arrays (SoA) buffers.
   - **Missing batched/segment kernels (in Basalt):** Basalt's `k8v4` lacked a batched multi-slot segment-attention kernel and serialized slots one-by-one, making multi-user/speculative workloads dramatically slower than `int8` or `k8v5`.
3. **What speed `k8v5` actually delivers:**
   - `Q5_1` requires loading **two** packed bitstreams per 32 elements (`qs[16]` low nibbles + `qh[4]` high bits) plus both `d` (scale) and `m` (min), so `k8v5`'s per-token V dequant is actually **more ALU work than `k8v4`** and far more than `i8`/`fp8`.
   - At **very long single-stream decode (≥64K–128K+, strictly HBM-bandwidth-bound)** with a planar GPU kernel, `k8v5` reads 45.3% of `bf16` bytes (~1.14× less than `i8`), giving roughly **~1.7–2.0× faster attention than `bf16`** and only **~1.05–1.12× over `i8`**.
   - At **short/medium contexts (≤32K), prefill, or batched/speculative verify**, `k8v5` is **slower than `i8`/`fp8` and slower than `i6r`**.
4. **Why `--kv-cache-dtype i6r` wins on AMD RDNA3/4:**
   - `smooth-radiance` already ships native, hand-tuned Hadamard-rotated **`i6r`** and **`i4r`** GPU kernels in `libr3d` (`r3d_attn_prefill_h256.hip`, `r3d_rows.cpp`) and `libr4d` (`r4d_model_bf16.hip`).
   - `i6r` uses **one FP16 scale per head** (no per-32 `min` offset), fully coalesced planar layout, uses **less VRAM than `k8v5`** (~40% vs 45.3%), and already has full prefill + paged-decode GPU support.

```yaml
# Recommended KV cache config in radiance.yaml:
models:
  my-model:
    model: /srv/models/my-model.rad
    kv-cache-dtype: i8    # fastest compressed (use `i6r` for ~40% VRAM at very long context)
```

---

## 2. Live HTTP / API Features

### Live Mid-Stream Thinking Control (`POST /v1/answer_now` & `answer_room`)
- **`POST /v1/answer_now`**: Immediately force-closes an active `<think>` block and transitions the model to its final answer. Identify the in-flight request via `X-Request-Id`, `x-client-request-id`, or JSON `{"request_id": "..."}` / `{"session_id": "..."}`.
  ```sh
  curl -X POST http://localhost:8000/v1/answer_now \
    -H 'Content-Type: application/json' \
    -d '{"request_id": "req-123"}'
  ```
- **Automatic repeat-loop breaker (`ThinkingLoopGuard`)**: Automatically breaks out of `<think>` if the model repeats the exact same token 32 consecutive times inside reasoning.
- **Automatic answer-room reservation (`answer_room`)**: Pass `"answer_room": 512` (or `0` to auto-reserve `min(max(512, max_tokens/4), max_tokens/2)`) on `/v1/chat/completions` to compute `thinking_budget = max_tokens - reserve - 16` automatically so reasoning never starves the final answer.

### Stateful OpenAI Responses API (`/v1/responses`)
- **`previous_response_id` & `store`**: Multi-turn agent chains persist in an in-memory shared-parent DAG store (`store: true` by default; pass `"store": false` to opt out), with call-graph normalization and `preserve_thinking` inheritance.
- **Inspection & deletion endpoints**:
  - `GET /v1/responses/:id` — retrieve a stored response object.
  - `GET /v1/responses/:id/input_items` — flatten the full conversation item chain for `:id`.
  - `DELETE /v1/responses/:id` — evict a stored response.
- **Dynamic tool filtering (`tool_choice: {"type": "allowed_tools", ...}`)**: Restrict active tools per turn with `"mode": "auto" | "required"` and `"tools": [{"type": "function", "name": "...", "namespace": "..."}]` without invalidating cached prompt tool schemas.

### Anthropic Messages API Enhancements
- **SDK URL aliases**: Both `/v1/messages` and `/v1/v1/messages` (plus `/v1/messages/count_tokens` and `/v1/v1/messages/count_tokens`) are routed so Anthropic SDKs configured with `ANTHROPIC_BASE_URL=http://host:8000/v1` work out of the box.
- **`cache_control` prefix pinning**: Requests carrying Anthropic `cache_control` markers on `system`, `tools`, or `messages` pin explicit KV prefix checkpoints and report non-zero `cache_creation_input_tokens` in usage.

### Observability, OpenAPI & Transport Hardening
- **`GET /openapi.json`**: Serves an OpenAPI 3.1 JSON specification of active inference and admin routes.
- **`GET / POST /v1/trace`**: Lock-free Perfetto flight recorder (`https://ui.perfetto.dev` Chrome Trace Event JSON) covering `sched.step`, `ctx.run_pass`, `sched.commit`, and `mover.swap_demand`. Toggle recording live:
  ```sh
  curl -X POST http://localhost:8000/v1/trace -H 'Content-Type: application/json' -d '{"enabled": true, "clear": true}'
  curl -s http://localhost:8000/v1/trace > trace.json
  ```
- **`XGAP` decode-gap attribution**: Rate-limited warnings automatically attribute decode latency spikes (>150 ms) to `window_gpu`, `emit`, `cpu_offload`, `kv`, etc.
- **Preflight diagnostics (`radiance --doctor [--json]`)**: Checks online CPUs, available host RAM, `/dev/kfd` R/W permissions, and free disk space without allocating VRAM.
- **Dead-peer & Slowloris socket hardening**: Linux `SO_KEEPALIVE`, `TCP_KEEPIDLE=10s`, `TCP_KEEPINTVL=3s`, `TCP_KEEPCNT=3`, and `TCP_USER_TIMEOUT=15s` are applied automatically on sockets so dropped Wi-Fi/NAT clients free GPU decode slots within seconds.

---

## 3. Scheduler, Prefix Cache, Vision & Offload Tuning

| YAML Key / Env Var | Default | Effect |
|---|---|---|
| `prefill-itl-target-ms` | `0` (off) | Caps prefill chunk size while other sequences decode (`align_down(target_ms * prefill_tps, quantum)`), cutting p99 decode ITL spikes during concurrent long prefills without throttling idle prefills. |
| `route-tail-skip-min-ratio` | `0.0` (off) | Drops trailing cold MoE experts at rank `>= route-tail-skip-rank-from` whose weight is below `ratio * w[0]` (optional `route-tail-skip-renorm: true`), cutting cold PCIe/NVMe misses on tiered MoE models. |
| `draft-suffix: true` | `false` | Enables SuffixDecoding + sticky 3-gram/4-way-8-gram drafter + numeric progression drafting (`0..9` sequences). High-confidence `>= 8`-token matches automatically skip launching the GPU neural drafter. |
| **Prefix respelling** | Always on (with `prefix-cache`) | Byte-level `meet_held` / `splice_held` recovers prefix-cache hits across 1-byte BPE boundary shifts when multi-turn clients echo previous assistant/tool turns. |
| **Semantic checkpoints** | Always on | Automatically places prefix checkpoints at turn boundaries, near-tail chunk boundaries, and Anthropic `cache_control` cuts. |
| **VLM `MediaPreprocessCache`** | Always on | Content-addressed host LRU cache skips re-running the GPU vision tower when multi-turn VLM conversations re-send identical images. |
| `RADIANCE_CPU_TAIL_DYNAMIC=1` | `0` | Enables closed-form `PcieAuto` GPU/CPU MoE offload split, automatic NVFP4 `0.25` PCIe ceiling, multi-CCD L3 affinity pinning, quarter-tail chunking, Zen-5 volatile weight prefetch, and ABBA hybrid worker auto-tuning. |
| `RADIANCE_KFD_QUIET=1` | auto on iGPU/APU | Applies `GPU_PINNED_MIN_XFER_SIZE`, post-load KFD eviction settle wait, and bounded drain-before-unpin teardown (`Engine::~Engine()`) to prevent KFD/IOMMU hangs on shutdown. |

---

## 4. Precision, Quality & Benchmarking Tools (`tools/`)

- **[`tools/precision_recipes.py`](../tools/precision_recipes.py)**: Empirical layer/tensor quantization sensitivity resolver (Qwen3.6/3.8-27B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini, Vision towers, DFlash2 drafters) + F16→BF16/F32 `mmproj` projector normalization rules.
  ```sh
  python3 tools/precision_recipes.py --list
  python3 tools/precision_recipes.py --recipe inkling-2-mini --tensor model.layers.21.mlp.experts.0.gate_proj
  ```
- **[`tools/quality_suite.py`](../tools/quality_suite.py)**: Whole-conversation bootstrap paired A/B KLD/NLL evaluator (eliminating per-token SE underestimation) and strided sliding-window perplexity planner (`--plan-windows N_TOKENS CTX STRIDE`).
- **[`tools/bench_protocol.py`](../tools/bench_protocol.py)**: Frozen-manifest SHA-256 fixture verification and accidental prefix-cache reuse detector (`cached_tokens > max_shared_prefix_tokens + 8`).
- **[`tools/forced_score_agreement.py`](../tools/forced_score_agreement.py)**, **[`tools/serve_soak.py`](../tools/serve_soak.py)**, **[`tools/smoke_serve_contract.py`](../tools/smoke_serve_contract.py)**: Teacher-forced logprob parity, concurrent serving soak test, and OpenAI/Anthropic/Responses contract smoke suite.
