#!/usr/bin/env python3
"""gpu_kernel_audit.py -- Fast static audit of GPU kernel sources (.hip / GPU .h).

Catches high-severity AMDGPU and cross-plugin bug patterns without needing a GPU or ROCm compiler:
  1. Inline-asm `s_dcache_inv` not followed within 3 code lines by `s_wait_kmcnt` or `s_waitcnt`
     (after stripping C/C++ comments so comments cannot mask a missing wait; #886).
  2. Stale `#ifdef R4D_EMU_HOST` emulator workarounds left in production kernel sources.
  3. Direct `return hipGetLastError()` / `hipStreamSynchronize()` / `hipDeviceSynchronize()` /
     `hipMalloc()` / `hipLaunchKernelGGL()` inside an `int`-returning function (returns positive
     hipError_t instead of negative RAD_E_DEVICE; regression for 488bbecb).
  4. 2-arg `std::sort` over float buffers (`float*` / `vector<float>`) without a NaN-safe
     comparator (strict-weak-ordering UB on NaN).
  5. Cross-header ODR collisions between `libr3d` and `libhalo` (which share one `.so` when
     `libr3d` compiles `../libhalo/*.hip`): global structs/classes with methods or constructors
     must not share a name across `libr3d/` and `libhalo/` (regression for 25d8dac6 `HaloChainScope`).
  6. Unchecked `grid.y` / `grid.z` `dim3` dimensions directly placing raw `M` / `rows` /
     `total_q` / `qg_tiles` / `n_tok` without `grid_rows(...)` or a `65535` guard (regression
     for 5 recurring audit bugs including c43e05b5).
"""
import pathlib
import re
import sys

KERNEL_DIRS = (
    "libr4d", "libr3d", "libhalo", "libgfx1030", "libr2d", "libcdna", "libv20",
    "libgeneric", "libcuda", "libxpu", "kernelcommon", "plugin",
)


def strip_comments_preserve_lines(text: str) -> str:
    """Replace /* ... */ and // ... comments with spaces while preserving line numbers."""
    out = []
    i = 0
    n = len(text)
    in_str = None
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def collect_files(root: pathlib.Path) -> list[pathlib.Path]:
    files = []
    for dname in KERNEL_DIRS:
        d = root / dname
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix in (".hip", ".cu", ".cuh", ".h", ".inc") or (dname == "libxpu" and p.suffix == ".cpp"):
                files.append(p)
    core_dir = root / "core"
    if core_dir.is_dir():
        for p in sorted(core_dir.rglob("*.hip")):
            if p.is_file():
                files.append(p)
    return files


def enclosing_fn_returns_int(code_lines: list[str], idx1: int) -> bool:
    """Walk backwards from 1-based line `idx1` to the nearest top-level function signature."""
    re_top_fn = re.compile(
        r"^(?:extern\s+\"C\"\s+)?(?:static\s+|inline\s+)*"
        r"(hipError_t|cudaError_t|int|void|bool|long|size_t|int64_t|uint32_t|float|double)\b"
    )
    for j in range(idx1 - 1, -1, -1):
        raw = code_lines[j]
        if not raw or raw[0].isspace() or raw[0] in ("#", "}", "{", "/"):
            continue
        m = re_top_fn.match(raw)
        if m and "(" in raw:
            return m.group(1) == "int"
    return False


def audit_r3d_halo_odr(root: pathlib.Path, fails: list[str]) -> None:
    """Rule 5: detect conflicting non-trivial (constructor/destructor/method) structs across
    libr3d/ and libhalo/ headers, which are linked together into libr3d.so."""
    defs: dict[str, list[tuple[str, str, int, str]]] = {}
    re_struct = re.compile(r"^(?:struct|class)\s+([A-Z][A-Za-z0-9_]{3,})\s*(?::[^{;]+)?\{")
    for lib in ("libr3d", "libhalo"):
        d = root / lib
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.h")):
            if not p.is_file():
                continue
            clean = strip_comments_preserve_lines(p.read_text(errors="replace"))
            lines = clean.splitlines()
            rel = str(p.relative_to(root))
            brace_depth = 0
            for idx, line in enumerate(lines, 1):
                if brace_depth == 0:
                    m = re_struct.match(line.strip())
                    if m:
                        name = m.group(1)
                        # Grab body up to matching '}'
                        body_lines = []
                        bd = 0
                        for k in range(idx - 1, min(len(lines), idx + 80)):
                            body_lines.append(lines[k])
                            bd += lines[k].count("{") - lines[k].count("}")
                            if bd <= 0:
                                break
                        body = "\n".join(body_lines)
                        # Only flag structs/classes with methods or ctor/dtor (POD layouts like
                        # HaloGemmCfg are intentionally mirrored; differing ctor/dtor causes ODR UB).
                        if "(" in body and (f"~{name}" in body or f"{name}(" in body):
                            defs.setdefault(name, []).append((lib, rel, idx, body))
                brace_depth += line.count("{") - line.count("}")
                if brace_depth < 0:
                    brace_depth = 0

    for name, locs in sorted(defs.items()):
        libs = {lib for lib, _, _, _ in locs}
        if len(libs) > 1:
            bodies = {re.sub(r"\s+", " ", b) for _, _, _, b in locs}
            if len(bodies) > 1:
                where = ", ".join(f"{rel}:{ln}" for _, rel, ln, _ in locs)
                fails.append(f"ODR collision: non-trivial `{name}` differs across libr3d/libhalo ({where})")


def find_dim3_args(line: str) -> list[list[str]]:
    out = []
    idx = 0
    while True:
        m = re.search(r"\bdim3\s*\(", line[idx:])
        if not m:
            break
        start = idx + m.end()
        depth = 1
        i = start
        args = []
        cur = []
        while i < len(line) and depth > 0:
            c = line[i]
            if c == "(":
                depth += 1
                cur.append(c)
            elif c == ")":
                depth -= 1
                if depth == 0:
                    args.append("".join(cur).strip())
                else:
                    cur.append(c)
            elif c == "," and depth == 1:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
            i += 1
        if depth == 0:
            out.append(args)
        idx = i
    return out


def main() -> int:
    root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(".")
    fails: list[str] = []
    files = collect_files(root)

    re_raw_hip_ret = re.compile(
        r"\breturn\s+(hipGetLastError|hipStreamSynchronize|hipDeviceSynchronize|hipMalloc|hipLaunchKernelGGL"
        r"|cudaGetLastError|cudaStreamSynchronize|cudaDeviceSynchronize|cudaMalloc|cudaMemcpy|cudaMemcpyAsync|cudaMemsetAsync)\s*\([^;)]*\)\s*;"
    )
    re_2arg_sort = re.compile(r"\bstd::sort\s*\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)")
    re_raw_row_dim = re.compile(r"^(?:\(\s*(?:unsigned|uint32_t|int)\s*\)\s*)?(M|rows|total_q|qg_tiles|n_tok|n_rows)$")

    for p in files:
        text = p.read_text(errors="replace")
        clean = strip_comments_preserve_lines(text)
        code_lines = clean.splitlines()
        rel = p.relative_to(root)

        for idx, code in enumerate(code_lines, 1):
            # Rule 1: s_dcache_inv must be followed by s_wait_kmcnt / s_waitcnt within 3 code lines.
            if "s_dcache_inv" in code:
                window = "\n".join(code_lines[idx - 1 : min(len(code_lines), idx + 4)])
                if "s_wait_kmcnt" not in window and "s_waitcnt" not in window:
                    fails.append(f"{rel}:{idx}: s_dcache_inv without s_wait_kmcnt/s_waitcnt wait")

            # Rule 2: No R4D_EMU_HOST guards or dead `#ifdef __HIP__` emulator branches in .hip files.
            if re.search(r"\bR4D_EMU_HOST\b", code):
                fails.append(f"{rel}:{idx}: stale R4D_EMU_HOST guard in production kernel source")
            if p.suffix == ".hip" and re.search(r"#\s*(?:ifdef|ifndef|if\b).*?\b__HIP__\b", code):
                fails.append(f"{rel}:{idx}: dead __HIP__ emulator guard in .hip file")

            # Rule 3: Never return raw hipError_t / cudaError_t directly from an int launcher.
            m_ret = re_raw_hip_ret.search(code)
            if m_ret and enclosing_fn_returns_int(code_lines, idx):
                fails.append(f"{rel}:{idx}: raw `return {m_ret.group(1)}(...)` in int function (must map to RAD_OK/RAD_E_DEVICE)")

            # Rule 4: 2-arg std::sort over float arrays/vectors without NaN-safe comparator.
            m_sort = re_2arg_sort.search(code)
            if m_sort:
                arg0 = m_sort.group(1).strip()
                ctx = "\n".join(code_lines[max(0, idx - 40) : idx])
                var = re.split(r"[.\[\]+\s(]", arg0)[0]
                if var and re.search(
                    rf"\b(?:std::vector<\s*float\s*>|float\s*\*|float\s+{re.escape(var)}\s*\[)\s*{re.escape(var)}\b",
                    ctx,
                ):
                    fails.append(f"{rel}:{idx}: 2-arg std::sort on float container `{var}` without NaN-safe comparator")

            # Rule 6: Unchecked raw row count placed directly in dim3 grid.y / grid.z.
            if p.suffix in (".hip", ".cu") and "dim3" in code:
                for args in find_dim3_args(code):
                    for dim_idx in (1, 2):
                        if dim_idx >= len(args):
                            continue
                        g = args[dim_idx]
                        if re_raw_row_dim.match(g):
                            ctx = "\n".join(code_lines[max(0, idx - 55) : min(len(code_lines), idx + 5)])
                            # Also accept a file-level shape helper checking <= 65535 or small band cap.
                            if (
                                "65535" not in clean
                                and "0xffff" not in clean.lower()
                                and "UINT16_MAX" not in clean
                                and "kRows4Min" not in ctx
                                and not re.search(r"\bband\s*>\s*\d{1,4}\b", ctx)
                            ):
                                fails.append(f"{rel}:{idx}: unchecked row dimension `{g}` in dim3 grid.{('x','y','z')[dim_idx]} without 65535 guard")

    audit_r3d_halo_odr(root, fails)

    if fails:
        for f in fails:
            print(f"FAIL {f}", file=sys.stderr)
        print(f"gpu_kernel_audit: {len(fails)} issue(s) across {len(files)} file(s)", file=sys.stderr)
        return 1
    print(f"gpu_kernel_audit: {len(files)} kernel source file(s) clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
