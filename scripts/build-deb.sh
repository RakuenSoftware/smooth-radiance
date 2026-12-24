#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# scripts/build-deb.sh -- build the smooth-radiance bare-metal .deb package for SmoothLLM.
#
# Runs dpkg-buildpackage directly on the host (no Docker) and places the resulting .deb
# package(s) in ./dist (or --out DIR).
#
# Usage:
#   scripts/build-deb.sh                                   # Release .deb for RDNA3 + RDNA2 (gfx10-3-generic) + MI50 (gfx906)
#   scripts/build-deb.sh --targets 'gfx1100;gfx11-generic;gfx10-3-generic;gfx906' # All RDNA3/3.5 + RDNA2 + MI50
#   scripts/build-deb.sh --targets auto                    # detect attached AMD GPUs
#   scripts/build-deb.sh --cuda                            # NVIDIA CUDA .deb (sm_60;61;75;80;86;89;90;120)
#   scripts/build-deb.sh --cuda --cuda-archs '120'         # NVIDIA Blackwell-only CUDA .deb
#   scripts/build-deb.sh --xpu                             # Intel XPU (SYCL/Level Zero) .deb (spir64)
#   scripts/build-deb.sh --xpu --xpu-targets 'spir64'      # Intel XPU .deb with custom SYCL targets
#   scripts/build-deb.sh --preset smoothllm-cuda           # match CMakePresets.json CUDA target set
#   scripts/build-deb.sh --preset smoothllm-xpu            # match CMakePresets.json Intel XPU preset
#   scripts/build-deb.sh --preset smoothllm-gfx1100-gfx906 # match CMakePresets.json ROCm target set
#   scripts/build-deb.sh --no-hip                          # CPU-only host backend .deb
#   scripts/build-deb.sh --no-ffmpeg                       # build without FFmpeg media decoding
#   scripts/build-deb.sh --tests                           # run fast host tests during packaging
#   scripts/build-deb.sh --rocm-path /opt/rocm             # custom ROCm installation path
#   scripts/build-deb.sh --cuda-path /usr/local/cuda       # custom CUDA toolkit path
#   scripts/build-deb.sh --oneapi-path /opt/intel/oneapi   # custom Intel oneAPI toolkit path
#   scripts/build-deb.sh --pdfium-dir /opt/pdfium          # include rad-pdf with pdfium
#   scripts/build-deb.sh -j 8                              # parallel compile jobs
#   scripts/build-deb.sh -o ./dist                         # output directory for .deb artifacts
set -e

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO_ROOT"

TARGETS="gfx1100;gfx11-generic;gfx10-3-generic;gfx906"
WITH_HIP="ON"
WITH_CUDA="OFF"
WITH_XPU="OFF"
WITH_CPU="OFF"
CUDA_ARCHS="60;61;75;80;86;89;90;120"
XPU_TARGETS="spir64"
WITH_FFMPEG="ON"
BUILD_TESTS="OFF"
VOPD_REPEATABLE="OFF"
if [ -n "${ROCM_PATH:-}" ]; then
    ROCM_DIR="$ROCM_PATH"
elif [ -d /opt/smoothllm/therock ]; then
    ROCM_DIR="/opt/smoothllm/therock"
elif [ -d /opt/rocm/core-10.2 ]; then
    ROCM_DIR="/opt/rocm/core-10.2"
else
    ROCM_DIR="/opt/rocm"
fi
CUDA_DIR="${CUDA_PATH:-/usr/local/cuda}"
ONEAPI_DIR="${ONEAPI_PATH:-/opt/intel/oneapi}"
PDFIUM_DIR=""
JOBS=""
OUT_DIR="$REPO_ROOT/dist"

while [ $# -gt 0 ]; do
    case "$1" in
        --targets|-t)
            shift; TARGETS="$1" ;;
        --cuda)
            WITH_CUDA="ON"; WITH_HIP="OFF"; WITH_XPU="OFF" ;;
        --cuda-archs)
            shift; CUDA_ARCHS="$1"; WITH_CUDA="ON"; WITH_HIP="OFF"; WITH_XPU="OFF" ;;
        --cuda-path)
            shift; CUDA_DIR="$1" ;;
        --xpu)
            WITH_XPU="ON"; WITH_HIP="OFF"; WITH_CUDA="OFF" ;;
        --xpu-targets)
            shift; XPU_TARGETS="$1"; WITH_XPU="ON"; WITH_HIP="OFF"; WITH_CUDA="OFF" ;;
        --oneapi-path)
            shift; ONEAPI_DIR="$1" ;;
        --cpu)
            WITH_CPU="ON"; WITH_HIP="OFF"; WITH_CUDA="OFF"; WITH_XPU="OFF" ;;
        --preset)
            shift
            case "$1" in
                smoothllm-gfx1100)        TARGETS="gfx1100"; WITH_HIP="ON"; WITH_CUDA="OFF"; WITH_XPU="OFF" ;;
                smoothllm-gfx1100-gfx906) TARGETS="gfx1100;gfx906"; WITH_HIP="ON"; WITH_CUDA="OFF"; WITH_XPU="OFF" ;;
                smoothllm-rdna3-gfx906)   TARGETS="gfx1100;gfx11-generic;gfx906"; WITH_HIP="ON"; WITH_CUDA="OFF"; WITH_XPU="OFF" ;;
                smoothllm-amd-all)        TARGETS="gfx1100;gfx11-generic;gfx10-3-generic;gfx906"; WITH_HIP="ON"; WITH_CUDA="OFF"; WITH_XPU="OFF" ;;
                smoothllm-cuda)           CUDA_ARCHS="60;61;75;80;86;89;90;120"; WITH_CUDA="ON"; WITH_HIP="OFF"; WITH_XPU="OFF" ;;
                smoothllm-cuda-blackwell) CUDA_ARCHS="120"; WITH_CUDA="ON"; WITH_HIP="OFF"; WITH_XPU="OFF" ;;
                smoothllm-xpu)            XPU_TARGETS="spir64"; WITH_XPU="ON"; WITH_HIP="OFF"; WITH_CUDA="OFF" ;;
                smoothllm-cpu)            WITH_CPU="ON"; WITH_HIP="OFF"; WITH_CUDA="OFF"; WITH_XPU="OFF" ;;
                *) echo "build-deb.sh: unknown preset '$1'" >&2; exit 2 ;;
            esac ;;
        --no-hip)
            WITH_HIP="OFF" ;;
        --no-ffmpeg)
            WITH_FFMPEG="OFF" ;;
        --tests)
            BUILD_TESTS="ON" ;;
        --vopd-repeatable)
            VOPD_REPEATABLE="ON" ;;
        --rocm-path)
            shift; ROCM_DIR="$1" ;;
        --pdfium-dir)
            shift; PDFIUM_DIR="$1" ;;
        -j|--jobs)
            shift; JOBS="$1" ;;
        -o|--out)
            shift; OUT_DIR="$1" ;;
        -h|--help)
            sed -n '2,21p' "$0"; exit 0 ;;
        *)
            echo "build-deb.sh: unknown option '$1'" >&2; exit 2 ;;
    esac
    shift
done

if ! command -v dpkg-buildpackage >/dev/null 2>&1; then
    echo "build-deb.sh: dpkg-buildpackage not found. Install: sudo apt install dpkg-dev debhelper" >&2
    exit 1
fi

# Device-kernel translation units take 2-3 GB of RAM each under hipcc/nvcc; cap default jobs to
# one per 3 GB of MemAvailable so bare-metal builds do not trigger OOM kills.
if [ -z "$JOBS" ]; then
    CORES=$(nproc)
    if { [ "$WITH_HIP" = "ON" ] || [ "$WITH_CUDA" = "ON" ] || [ "$WITH_XPU" = "ON" ]; } && [ -r /proc/meminfo ]; then
        BYMEM=$(awk '/^MemAvailable:/ {print int($2 / 3145728)}' /proc/meminfo)
        [ -n "$BYMEM" ] && [ "$BYMEM" -ge 1 ] || BYMEM=1
        if [ "$BYMEM" -lt "$CORES" ]; then
            JOBS="$BYMEM"
            echo "build-deb.sh: capping compile jobs to $JOBS (3 GB each of MemAvailable; -j to override)"
        else
            JOBS="$CORES"
        fi
    else
        JOBS="$CORES"
    fi
fi

if [ "$WITH_XPU" = "ON" ] && ! command -v icpx >/dev/null 2>&1; then
    if [ -r "$ONEAPI_DIR/setvars.sh" ]; then
        # shellcheck disable=SC1091
        . "$ONEAPI_DIR/setvars.sh" --force >/dev/null 2>&1 || true
    fi
fi

export ROCM_PATH="$ROCM_DIR"
export CUDA_PATH="$CUDA_DIR"
export ONEAPI_PATH="$ONEAPI_DIR"
export RAD_WITH_HIP="$WITH_HIP"
export RAD_WITH_CUDA="$WITH_CUDA"
export RAD_WITH_XPU="$WITH_XPU"
export RAD_GPU_TARGETS="$TARGETS"
export RAD_CUDA_ARCHITECTURES="$CUDA_ARCHS"
export RAD_XPU_TARGETS="$XPU_TARGETS"
export RAD_WITH_FFMPEG="$WITH_FFMPEG"
export RAD_BUILD_TESTS="$BUILD_TESTS"
export RAD_HIP_VOPD_REPEATABLE="$VOPD_REPEATABLE"
export RAD_PDFIUM_DIR="$PDFIUM_DIR"

if [ "$BUILD_TESTS" = "OFF" ]; then
    export DEB_BUILD_OPTIONS="${DEB_BUILD_OPTIONS:+$DEB_BUILD_OPTIONS }nocheck parallel=$JOBS"
else
    export DEB_BUILD_OPTIONS="${DEB_BUILD_OPTIONS:+$DEB_BUILD_OPTIONS }parallel=$JOBS"
fi

DPKG_PROFILE_FLAGS=""
PKG_NAME="smooth-radiance"
if [ "$WITH_CUDA" = "ON" ]; then
    DPKG_PROFILE_FLAGS="-Pcuda"
    PKG_NAME="smooth-radiance-cuda"
    echo "build-deb.sh: building smooth-radiance-cuda .deb (CUDA=ON, archs=$CUDA_ARCHS, ffmpeg=$WITH_FFMPEG, jobs=$JOBS)"
elif [ "$WITH_XPU" = "ON" ]; then
    DPKG_PROFILE_FLAGS="-Pxpu"
    PKG_NAME="smooth-radiance-xpu"
    echo "build-deb.sh: building smooth-radiance-xpu .deb (XPU=ON, targets=$XPU_TARGETS, ffmpeg=$WITH_FFMPEG, jobs=$JOBS)"
elif [ "$WITH_CPU" = "ON" ]; then
    DPKG_PROFILE_FLAGS="-Pcpu"
    PKG_NAME="smooth-radiance-cpu"
    echo "build-deb.sh: building smooth-radiance-cpu .deb (CPU-only, ffmpeg=$WITH_FFMPEG, jobs=$JOBS)"
else
    echo "build-deb.sh: building smooth-radiance .deb (HIP=$WITH_HIP, targets=$TARGETS, ffmpeg=$WITH_FFMPEG, jobs=$JOBS)"
fi

# dpkg-buildpackage writes output files to the parent directory (..).
# shellcheck disable=SC2086
dpkg-buildpackage $DPKG_PROFILE_FLAGS -us -uc -b -j"$JOBS"

mkdir -p "$OUT_DIR"
VERSION=$(dpkg-parsechangelog -S Version)
ARCH=$(dpkg --print-architecture)
PREFIX="${PKG_NAME}_${VERSION}_${ARCH}"
SRC_PREFIX="smooth-radiance_${VERSION}_${ARCH}"

for ext in deb; do
    if [ -f "../${PREFIX}.${ext}" ]; then
        mv -f "../${PREFIX}.${ext}" "$OUT_DIR/"
    fi
done
for ext in buildinfo changes; do
    if [ -f "../${SRC_PREFIX}.${ext}" ]; then
        mv -f "../${SRC_PREFIX}.${ext}" "$OUT_DIR/"
    fi
done

echo ""
echo "Package ready: $OUT_DIR/${PREFIX}.deb"
echo "Install with:  sudo apt install $OUT_DIR/${PREFIX}.deb"
