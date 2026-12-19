# Radiance: implementation brief

`spec.md` is the design and it is binding; read it first. This file covers the mechanical part:
where things live, how they build, and the conventions every component follows.

## The host backend is a primary target

Everything except the device kernels builds, tests and runs through the host device backend:
`cmake` with no ROCm must configure, build, test and run, and `RAD_HIP_FOUND` gates only the HIP
backend and the device kernels. A machine with no card is a complete development environment for
the core, the tools, the architecture plugins and `libref`, and the suite runs in full there.

## Layout

```
abi/              the ABI, and all a plugin compiles against. Frozen: change it deliberately
core/rad_internal.h   shared internals: logging, Geometry, constraint matching
core/util/        logging, error strings, dtype arithmetic, tensor helpers
core/device/      device backends: host, and aql (HSA queues the engine writes; HIP for memory)
core/plugin/      plugin loader, kernel registry, op schemas, selector, bucket tables
core/build/       the declare phase: builder, weight manifest, buffer plan, graph dump
core/runtime/     the run phase: RadCtx, rad_issue, the arena
core/mem/         pools, slab, KV block manager, prefix cache
core/kvstream/    streamed KV: the host mirror, the VRAM ring and its bring-up (docs/KV-STREAMING.md)
core/lora/        LoRA adapters loaded beside the base model
core/sched/       scheduler, RadBatch construction, request lifecycle
core/place/       placement planner, the mover, the heat engine
core/sample/      device sampler dispatch, the host reference chain, grammar bitmask
core/text/        tokeniser, chat template, tool parsing, detokenisation
core/mm/          image and video decoding, and the processor that turns frames into patches
core/gen/         image generation: the request and the pass driver
core/format/      the .rad reader and writer, safetensors, recipes, the imatrix, the tune cache
core/server/      HTTP: the OpenAI, Anthropic and llama-server endpoints, /metrics, the dashboard
core/server/adapters/  model/product-specific API adapters (clef, laya, mica, nemotron35, readout, systemone)
core/diag/        the startup report
core/fleet/       the YAML file `radiance --config` reads: levels, defaults, the flag table's keys
core/kld.*        the KL mode: the kld-record / kld-ref keys
core/engine*      the engine that ties them together (bringup, kv, server, draft, lora, mm, etc.); core/main.cpp is `radiance`
kernelcommon/     shared GPU kernel headers (all-reduce shims, layouts, tiling, fusion, row macros)
libref/           every op, naively and correctly, host domain: the oracle and last resort
libgeneric/       hardware-neutral HIP kernels (^gfx) loaded behind every GPU kernel library
libr4d/           the RDNA4 (gfx12xx) kernel library: kernels, rows, layouts, fusion claims
libr3d/           the RDNA3 (gfx11xx) kernel library (shares common wave32/gfx11 units with libhalo)
libr2d/           the RDNA2 (gfx103x) wave32 VALU kernel library
libhalo/          the RDNA3.5 / Strix Halo (^gfx115) WMMA kernel library
libv20/           the Vega 20 / MI60 (^gfx906) kernel library (opt-in via RAD_GPU_TARGETS)
libcdna/          the CDNA1 / MI100 (^gfx908) MFMA kernel library (opt-in via RAD_GPU_TARGETS)
libavx/           the same vocabulary in x86 SIMD, host domain: the production host kernels,
                  built on every x86-64 build because the engine refuses to serve an op that
                  resolves only to libref (without debug-accept-reference-kernels)
libquant/         the built-in quantisers rad-convert's recipes name: grids, transforms, rtn, gptq
plugin/spechub/   the draft-coupling ops (`mtp_couple_propose`, `mtp_couple_verify`, `mtp_trav_verify`,
                  `dflash_couple_propose`, `draft-coupling: on`): schemas and shapes on the host,
                  launches on the card and in a host reference
plugin/glm/       GLM-5.3-Flash's fused kernels, ops only glm5next issues
arch/<id>/        one architecture plugin per directory
tools/            rad-info, rad-convert, rad-sidecar, rad-export, rad-kbench, rad-tune,
                  rad-schemas, rad-tokcheck, rad-yaml, rad-pdf, rad-chatparse, rad-gbnf-check
cmake/            rad_add_plugin, and the package config an out-of-tree plugin find_package()s
scripts/          general-purpose harnesses and utilities (`scripts/experiments/` holds model/rig harnesses)
dashboard/        the page the engine serves at `/` (React, built by Vite into
                  core/server/dashboard_page.h)
debian/           Debian/Ubuntu APT packaging for bare-metal SmoothLLM deployments (`scripts/build-deb.sh`)
deploy/           chat templates, Grafana dashboards
integrations/     clients of the HTTP API (ComfyUI nodes)
data/             kernels.rkb and kernels_moe.rkb: recorded references rad-kbench replays with
                  no model. Two, because no one container declares the whole vocabulary.
                  fixtures/: per-model .rkb fixtures; recipes/: quantisation recipes
                  (published control vectors are hosted at StillDeadcode/radiance-vectors on HF)
docs/KERNELS.md   shipped kernel libraries and how to run rad-kbench verification/benchmarks
vendor/           llama.cpp and cpp-httplib lifts tracked in vendor/UPSTREAM (chat/jinja
                  maintained in place; remaining diffs in vendor/patches/)
tests/            ctest (`tests/gen/` holds manual offline golden generators)
```

Each directory has its own `CMakeLists.txt` and builds only what is inside it. A new top-level
directory adds its `add_subdirectory` line to the root `CMakeLists.txt`; `arch/CMakeLists.txt`
adds every architecture directory itself.

## Build

```sh
cmake -S . -B build -G Ninja           # host backend; no ROCm required
cmake --build build -j
ctest --test-dir build --output-on-failure
```

A change is done when its directory compiles and its tests pass.

## Conventions

**No Python in the engine runtime or core C++ build.** The `radiance` server binary and C++ tools
have no Python dependency (`spec.md`). Core tests are C++ and CTest; Python is restricted to
offline helpers (`scripts/`, `tools/pad_tp.py`, `tools/rad-export`, `tests/gen/`) and a small set
of opt-in CTest script checks (`tests/CMakeLists.txt`).

**C ABI at plugin boundaries, C++20 inside.** `abi/` is C and must stay compilable as C.
Everything under `core/` is C++20 and may use the standard library freely.

**Errors are values.** Return `RAD_OK` or a negative `RAD_E_*`. Do not throw across a function
that a plugin or the run phase can call. `fatal()` is for broken invariants only.

**Nothing unimplemented returns success.** An unwritten function returns `RAD_E_UNSUPPORTED` and
logs once at Warn with its own name. A stub that returns 0 produces fluent wrong output with no way
to bisect it (`spec.md` §17).

**No allocation and no synchronisation on the step path.** The arena is sized at declare. A
`malloc` needed inside `rad_arch_step` or the scheduler's per-step work is a declare-phase bug.

**Kernel scratch is per lane, each region sized by what its lane may issue.** In-order launch lets
every op on one stream share one scratch region; a second lane is a second stream and gets a second
region once the architecture names any buffer to `rad_buf_concurrent` (`Program::scratch_regions`).
Region 0 holds the program's largest device scratch (`Program::scratch_bytes`). Region 1 holds the
largest device scratch of an op the second lane may issue (`Program::scratch_bytes_lane1`, computed
in `Builder::finish_buffer_liveness`): by `Ctx::lane1_`'s rule 3 such an op touches only
concurrent buffers, so an op with any other transient buffer never runs there, and one with no
transient buffer counts. `Arena::init` takes both sizes, `arena_plan_bytes` charges both to the VRAM
budget, and startup prints them (`arena: ... device + ... scratch + ... for the second lane = ...`).
A lane-1 request larger than region 1 comes from an op that breaks rule 3 in its buffers too, so
`Ctx::issue` fails the step naming the kernel (`RAD_E_SCRATCH`) rather than let it overrun the
region. On Qwen3.8-27B with its DFlash2 drafter region 1 is 0 B against region 0's 50 MiB a card
at speculation 7 (17 MiB without speculation).

**`rad_memset_async` refuses `RAD_MEM_HOST` on a card; the host backend cannot reproduce that.**
`RAD_MEM_HOST` is pageable memory the GPU has never been shown, so the device backend returns
`RAD_E_UNSUPPORTED` naming the rule (`core/device/aql.cpp`). On the host backend all memory kinds
are the same memory, so a memset on host memory passes in a no-ROCm build and fails on a card. Use
`RAD_MEM_HOST_PINNED` or `RAD_MEM_HOST_MAPPED`, or memset on the host. `rad_memcpy_async` accepts
pageable memory but bounces it through pinned memory and waits, so a pageable copy on the step path
is a host stall.

**Kernel plugins launch with `hipLaunchKernel` and the engine dispatches them.** On a card every
stream is an HSA queue the engine owns and writes AQL packets into (`core/device/aql.cpp`). The
executable defines `hipLaunchKernel` and HIP's kernel registration hooks, so a plugin built by
hipcc needs nothing special. A plugin must not call any other HIP stream API on an engine stream:
`hipEventRecord` and `hipStreamWaitEvent` are refused by name, and anything else would hand HIP a
stream it does not own. Use `rad_event_*` and `rad_memcpy_async`.

**Comments explain the decision, not the syntax.** Say why this and not the obvious alternative,
and name the cost when there is one. `libr4d/r4d_rows.cpp` is the model.

**Naming.** `rad_` prefix on everything with external linkage. Files are named for what they
provide. `snake_case` for functions and variables, `PascalCase` for types.
