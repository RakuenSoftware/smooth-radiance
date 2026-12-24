#!/usr/bin/env sh
# plugin_symbols.sh -- Fast ABI & undefined-internal-symbol audit across every built plugin .so.
# Catches missing cross-TU symbols (both extern "C" and C++ mangled: halo_*, r3d_*, r3dh_*, r4d_*,
# r2d_*, cdna_*, v20_*, gen_*, cu_*, xpu_*, rad_iqr_*, rad_gpu_*) that only fail later at dlopen(RTLD_NOW).
set -eu

HOME_DIR="${1:?usage: plugin_symbols.sh <radiance_home>}"
if ! command -v nm >/dev/null 2>&1; then
    echo "plugin_symbols: nm not found" >&2
    exit 77
fi

checked=0
fails=0

for kind in kernels architectures quantizers; do
    dir="${HOME_DIR}/${kind}"
    [ -d "$dir" ] || continue
    for so in "$dir"/*.so; do
        [ -f "$so" ] || continue
        checked=$((checked + 1))
        base="$(basename "$so")"

        # 1. Required plugin ABI exports.
        defined="$(nm -D --defined-only "$so" 2>/dev/null | awk '{print $NF}')"
        for req in rad_plugin_abi_version rad_plugin_info; do
            if ! printf '%s\n' "$defined" | grep -qx "$req"; then
                echo "FAIL ${kind}/${base}: missing required export '${req}'" >&2
                fails=$((fails + 1))
            fi
        done
        case "$kind" in
            kernels)       kind_syms="rad_kernel_count rad_kernel_at" ;;
            architectures) kind_syms="rad_arch_declare rad_arch_step" ;;
            quantizers)    kind_syms="rad_quant_count rad_quant_at" ;;
        esac
        for kind_sym in $kind_syms; do
            if ! printf '%s\n' "$defined" | grep -qx "$kind_sym"; then
                echo "FAIL ${kind}/${base}: missing required export '${kind_sym}'" >&2
                fails=$((fails + 1))
            fi
        done

        # 2. Undefined internal kernel-library symbols (both C and demangled C++).
        # Must never leak unresolved into a .so; host ABI symbols (rad_dev_*, rad_decl_*, etc.)
        # are intentionally excluded because they resolve against the radiance executable.
        undef="$(nm -u -C "$so" 2>/dev/null \
            | sed 's/^[[:space:]]*[A-Za-z][[:space:]]*//' \
            | grep -E '(^|::)(halo_|r3d_|r3dh_|r4d_|r2d_|cdna_|v20_|gen_|cu_|xpu_|rad_iqr_|rad_gpu_)' \
            || true)"
        if [ -n "$undef" ]; then
            echo "FAIL ${kind}/${base}: undefined internal symbol(s):" >&2
            printf '%s\n' "$undef" | sed 's/^/  /' >&2
            fails=$((fails + 1))
        fi
    done
done

if [ "$checked" -eq 0 ]; then
    echo "plugin_symbols: no .so files found under ${HOME_DIR}" >&2
    exit 77
fi
if [ "$fails" -ne 0 ]; then
    echo "plugin_symbols: ${fails} failure(s) across ${checked} plugin(s)" >&2
    exit 1
fi
echo "plugin_symbols: ${checked} plugin(s) passed ABI & undefined-symbol checks"
