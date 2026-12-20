# Kernel Libraries & Benchmarking

Radiance loads kernel libraries from `$RADIANCE_HOME/kernels/*.so` in alphabetical hierarchy order (first matching kernel row wins; `libref` is the last-resort oracle and is refused for production serving unless explicitly requested).

## Shipped Kernel Libraries

| Library | Target | Role |
|---|---|---|
| `libr4d` | AMD RDNA4 (`^gfx12`: `gfx1200`, `gfx1201`, `gfx12-generic`) | Production HIP kernels for RDNA4 |
| `libhalo` | AMD RDNA 3.5 (`^gfx115`: `gfx1150`, `gfx1151`, `gfx1152`) | Production WMMA HIP kernels (preferred over `libr3d` on `gfx115x`) |
| `libr3d` | AMD RDNA3 (`^gfx11`: `gfx1100..1103`, `gfx1150..1151`, `gfx11-generic`) | RDNA3 HIP kernels (libhalo's, ported); the only device library on `gfx110x` |
| `libr2d` | AMD RDNA2 (`^gfx103`: `gfx1030`..`gfx1036`, `gfx10-3-generic`) | RDNA2 HIP kernels; wave32 VALU, since the family has no matrix cores |
| `libv20` | AMD Vega 20 (`^gfx906`: Instinct MI50/MI60, Radeon VII) | Production HIP kernels for Vega 20 (opt-in via `-DRAD_GPU_TARGETS=gfx906`) |
| `libcdna` | AMD CDNA1 (`^gfx908`: Instinct MI100) | Production MFMA HIP kernels for CDNA1 (opt-in via `-DRAD_GPU_TARGETS=gfx908`) |
| `libcuda` | NVIDIA CUDA (`sm_60`, `sm_61`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120`: Pascal through Blackwell) | Production CUDA kernels (cuBLAS Tensor Cores, Basalt-adapted GEMV/MoE, `__dp4a`, attention, GDN, quantizers; built with `-DRAD_WITH_CUDA=ON`, CUDA 12.8/12.9 for Pascal) |
| `libgeneric` | All AMD HIP (`^gfx`) and NVIDIA CUDA (`^sm_`) targets | Shared hardware-neutral GPU kernels loaded behind vendor libraries (`libr4d`, `libhalo`, `libr3d`, `libr2d`, `libv20`, `libcdna`, `libcuda`) |
| `libavx` | x86-64 CPU (AVX-512 / AVX2+FMA / AVX / scalar) | Production host kernels, runtime-dispatched by CPU feature |
| `libref` | Host C++ | Reference oracle for `rad-kbench` and unit tests |
| `plugin/glm` | AMD RDNA4 (`^gfx12`) + host ref | Fused GLM-5.3-Flash SwiGLU/quant and int8 MLA kernels |
| `plugin/spechub` | AMD RDNA3/4 (`^gfx1[12]`) + host ref | Maximal-coupling speculative draft verification kernels |

## Verifying & Benchmarking with `rad-kbench`

`rad-kbench` verifies every kernel row against `libref` and optionally benchmarks throughput on the local hardware. Rather than committing a stale multi-megabyte snapshot to the repository, generate a report for your own cards and build:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home

# Correctness against recorded fixtures (no model weights required)
build/bin/rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb

# Correctness + speed benchmark + markdown report
build/bin/rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb \
  --bench --report kernels-report.md

# Verify against a specific model container
build/bin/rad-kbench --model /path/to/model.rad --bench
```

### What `rad-kbench` Measures

- **Correctness:** Compares each kernel's output against `libref` (max absolute and relative error) over recorded or model-declared geometries.
- **Speed:** Device kernels are timed via GPU timestamps (`hipEventElapsedTime`) across timed runs after warmup; host kernels use wall-clock time. Memory bandwidth (`GB/s`) is derived from operand bytes read and written.
- **Memory safety:** Allocates 64 KiB red-zone guards on both sides of every operand and verifies they remain untouched after launch (zero out-of-bounds writes).
- **Not covered:** Multi-rank collectives (`allreduce_sum*`, `allgather`, `reduce_scatter`), which require a live tensor-parallel world and are verified by the multi-GPU `ctest --preset gpu` suite instead.

See [`docs/TOOLS.md`](TOOLS.md) for all `rad-kbench` flags and [`docs/OPS.md`](OPS.md) for the op schema contract.

## Checking libgeneric's rows on a card that has none of its own

On Vega 20, MI100, RDNA2 and RDNA3 some ops have no chip-library row, and libgeneric's row serves them (d1set's `attn_cross` and `lora_expand` on libv20, libr2d and libr3d, for example). To check those rows on such a card, name the chip library first, as production loads it, and filter to the ops:

```sh
rad-kbench -m d1-2b-bf16.rad --kernels libv20,libgeneric,libref --op attn_cross --op lora_expand
```

On a card whose chip library has its own row (`gfx1201`), put libgeneric first (`--kernels libgeneric,libref`, or `server.kernels: "libgeneric,libr4d,libref"` for a whole serve) so that libgeneric's row runs instead. `debug-selection: true` under a model prints which row each op resolved to. As of this writing, libgeneric's `attn_cross_bf16` and `lora_expand_scalar` have been run only on `gfx1201`. On `gfx906`, `gfx908`, `gfx103x` and `gfx110x` they have only been compiled.

### Qwen4-Exp's rows (`gen_moe_gemm_iqr`, `gen_hc_*`, `gen_qsa_score_bf16`, `gen_attn_dense_*`, `gen_moe_scatter_i32`, `gen_moe_gather_bf16`)

kbench checks these against libref, except `moe_gemm_q` over IQR experts: libref has no kernel for IQR experts, and kbench reads a stacked table entry's size from `rad_dtype_bytes()`, which is 0 for the plugin-private IQR dtypes. It falls back to drawn weights that the oracle and the kernel do not share, so every IQR expert row, libr4d's included, fails there on zeros. Check those rows end to end instead: serve with `debug-selection: true` to confirm `moe_gemm_q` resolved to `gen_moe_gemm_iqr`, then compare next-token distributions on fixed contexts against the card's own library (`/v1/completions` with `max_tokens: 1` and `logprobs: 20` at each position of one continuation).

On an R9700 (u3 container, TP1, 300 positions of fiction) that gave:

| kernels compared with `libr4d,libref` | top-1 agreement | mean KL (top-20) |
|---|---|---|
| `libr4d,libref` with `deterministic: true` | 297 / 300 | 1.5e-3 |
| `libgeneric,libr4d,libref`, only `gen_moe_gemm_iqr` | 282 / 300 | 1.7e-2 |
| `libgeneric,libr4d,libref`, only the `gen_hc_*` rows | 278 / 300 | 1.9e-2 |
| `libgeneric,libr4d,libref`, every row | 280 / 300 | 1.6e-2 |

That is rounding, not a defect. Against libref, libr4d's own `hc_read_e4m3` and `hc_write_read_e4m3` miss by the same amount as libgeneric's (rel_l2 1.1e-2 and 1.3e-2 on the e4m3/int8 twin codes, where a one-step code flip is expected; 2.1e-3 and 2.5e-3 on the bf16 outputs).

For decode shapes, `gen_hc_read*` / `gen_hc_write_read*` (up to 32 rows) split into four matrix-shaped launches, and `gen_moe_gemm_iqr` (fewer sorted rows than experts) assigns one sorted row per workgroup. For prefill shapes, `gen_hc_read*` shares each mixing-matrix load across 16 rows and `gen_moe_gemm_iqr` uses a register-tiled 32-row x 128-column kernel (`moe_iqr_tiled_kernel`) that decodes weight tiles into LDS once per expert run.
