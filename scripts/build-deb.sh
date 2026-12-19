#!/bin/sh
# scripts/build-deb.sh -- build the smooth-radiance bare-metal .deb package for SmoothLLM.
#
# Runs dpkg-buildpackage directly on the host (no Docker) and places the resulting .deb
# package(s) in ./dist (or --out DIR).
#
# Usage:
#   scripts/build-deb.sh                                   # Release .deb for gfx1100 (RX 7900 XTX)
#   scripts/build-deb.sh --targets 'gfx1100;gfx906'        # RX 7900 XTX + MI50
#   scripts/build-deb.sh --targets auto                    # detect attached AMD GPUs
#   scripts/build-deb.sh --preset smoothllm-gfx1100-gfx906 # match CMakePresets.json target set
#   scripts/build-deb.sh --no-hip                          # CPU-only host backend .deb
#   scripts/build-deb.sh --no-ffmpeg                       # build without FFmpeg media decoding
#   scripts/build-deb.sh --tests                           # run fast host tests during packaging
#   scripts/build-deb.sh --rocm-path /opt/rocm             # custom ROCm installation path
#   scripts/build-deb.sh --pdfium-dir /opt/pdfium          # include rad-pdf with pdfium
#   scripts/build-deb.sh -j 8                              # parallel compile jobs
#   scripts/build-deb.sh -o ./dist                         # output directory for .deb artifacts
set -e

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO_ROOT"

TARGETS="gfx1100;gfx906"
WITH_HIP="ON"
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
PDFIUM_DIR=""
JOBS=""
OUT_DIR="$REPO_ROOT/dist"

while [ $# -gt 0 ]; do
    case "$1" in
        --targets|-t)
            shift; TARGETS="$1" ;;
        --preset)
            shift
            case "$1" in
                smoothllm-gfx1100)        TARGETS="gfx1100" ;;
                smoothllm-gfx1100-gfx906) TARGETS="gfx1100;gfx906" ;;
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
            sed -n '2,18p' "$0"; exit 0 ;;
        *)
            echo "build-deb.sh: unknown option '$1'" >&2; exit 2 ;;
    esac
    shift
done

if ! command -v dpkg-buildpackage >/dev/null 2>&1; then
    echo "build-deb.sh: dpkg-buildpackage not found. Install: sudo apt install dpkg-dev debhelper" >&2
    exit 1
fi

# Device-kernel translation units take 2-3 GB of RAM each under hipcc; cap default jobs to
# one per 3 GB of MemAvailable so bare-metal builds do not trigger OOM kills.
if [ -z "$JOBS" ]; then
    CORES=$(nproc)
    if [ "$WITH_HIP" = "ON" ] && [ -r /proc/meminfo ]; then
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

export ROCM_PATH="$ROCM_DIR"
export RAD_WITH_HIP="$WITH_HIP"
export RAD_GPU_TARGETS="$TARGETS"
export RAD_WITH_FFMPEG="$WITH_FFMPEG"
export RAD_BUILD_TESTS="$BUILD_TESTS"
export RAD_HIP_VOPD_REPEATABLE="$VOPD_REPEATABLE"
export RAD_PDFIUM_DIR="$PDFIUM_DIR"

if [ "$BUILD_TESTS" = "OFF" ]; then
    export DEB_BUILD_OPTIONS="${DEB_BUILD_OPTIONS:+$DEB_BUILD_OPTIONS }nocheck parallel=$JOBS"
else
    export DEB_BUILD_OPTIONS="${DEB_BUILD_OPTIONS:+$DEB_BUILD_OPTIONS }parallel=$JOBS"
fi

echo "build-deb.sh: building smooth-radiance .deb (HIP=$WITH_HIP, targets=$TARGETS, ffmpeg=$WITH_FFMPEG, jobs=$JOBS)"

# dpkg-buildpackage writes output files to the parent directory (..).
dpkg-buildpackage -us -uc -b -j"$JOBS"

mkdir -p "$OUT_DIR"
VERSION=$(dpkg-parsechangelog -S Version)
ARCH=$(dpkg --print-architecture)
PREFIX="smooth-radiance_${VERSION}_${ARCH}"

for ext in deb buildinfo changes; do
    if [ -f "../${PREFIX}.${ext}" ]; then
        mv -f "../${PREFIX}.${ext}" "$OUT_DIR/"
    fi
done

echo ""
echo "Package ready: $OUT_DIR/${PREFIX}.deb"
echo "Install with:  sudo apt install $OUT_DIR/${PREFIX}.deb"
