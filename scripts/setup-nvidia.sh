#!/usr/bin/env bash
# scripts/setup-nvidia.sh (installed as rad-setup-nvidia)
#
# Hardware-gated, idempotent NVIDIA driver + cuBLAS runtime installer for Smooth Radiance.
# Safe to run unconditionally on any Linux host:
#   - Scans PCI devices (/sys/bus/pci/devices) for NVIDIA GPUs (vendor 0x10de, VGA/3D controller).
#   - Exits 0 without touching the system if NO NVIDIA GPU is present.
#   - Inside LXC/Docker/Podman containers, NEVER installs kernel modules (the host owns nvidia.ko);
#     installs only missing userspace libcublas runtime libraries for Tensor Core GEMMs.
#   - On bare-metal Debian 12/13 or Ubuntu 22.04/24.04, installs NVIDIA's official signed
#     cuda-keyring repo, unified open kernel driver (`nvidia-open`, covering Turing sm_75 through
#     Blackwell sm_120+), and the userspace libcublas runtime (no full CUDA compiler needed).
#
# Usage:
#   rad-setup-nvidia --check           # inspect hardware, driver, and cuBLAS (no changes)
#   sudo rad-setup-nvidia              # interactive install if NVIDIA GPU is present
#   sudo rad-setup-nvidia --yes        # non-interactive (SmoothLLM / Ansible / cloud-init)
#   sudo rad-setup-nvidia --dry-run    # show what would be installed without running apt
#   sudo rad-setup-nvidia --runtime-only --yes  # install libcublas runtime only (skip driver)
#
# Exit codes:
#   0   Ready (driver + cuBLAS present, installed cleanly, or no NVIDIA GPU found)
#   10  (--check) NVIDIA GPU detected, driver missing or not loaded
#   11  (--check) NVIDIA driver loaded, userspace libcublas missing
#   1   Error (unsupported distro, missing root privileges, apt failure)

set -euo pipefail

CHECK_ONLY=0
ASSUME_YES=0
DRY_RUN=0
RUNTIME_ONLY=0
FORCE=0

usage() {
    sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)        CHECK_ONLY=1 ;;
        -y|--yes)       ASSUME_YES=1 ;;
        --dry-run)      DRY_RUN=1 ;;
        --runtime-only) RUNTIME_ONLY=1 ;;
        --force)        FORCE=1 ;;
        -h|--help)      usage; exit 0 ;;
        *)
            echo "rad-setup-nvidia: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

log()  { printf '[rad-setup-nvidia] %s\n' "$*"; }
warn() { printf '[rad-setup-nvidia] WARNING: %s\n' "$*" >&2; }
err()  { printf '[rad-setup-nvidia] ERROR: %s\n' "$*" >&2; }

# ------------------------------------------------------------------ 1. Hardware detection
detect_nvidia_pci() {
    local found=0
    local dev vendor cls
    if [[ -d /sys/bus/pci/devices ]]; then
        for dev in /sys/bus/pci/devices/*; do
            [[ -r "$dev/vendor" && -r "$dev/class" ]] || continue
            vendor="$(<"$dev/vendor")"
            cls="$(<"$dev/class")"
            # Vendor 0x10de = NVIDIA; class 0x0300xx = VGA controller, 0x0302xx = 3D controller.
            if [[ "$vendor" == "0x10de" && ( "$cls" == 0x0300* || "$cls" == 0x0302* ) ]]; then
                found=1
                break
            fi
        done
    fi
    # Container passthrough fallback: /dev/nvidia0 exists even when /sys/bus/pci is masked.
    if [[ $found -eq 0 && -e /dev/nvidia0 ]]; then
        found=1
    fi
    return $((found == 1 ? 0 : 1))
}

detect_container() {
    if command -v systemd-detect-virt >/dev/null 2>&1; then
        if systemd-detect-virt --container --quiet 2>/dev/null; then
            return 0
        fi
    fi
    if [[ -f /.dockerenv || -f /run/.containerenv ]]; then
        return 0
    fi
    if [[ -r /proc/1/environ ]] && tr '\0' '\n' </proc/1/environ 2>/dev/null | grep -q '^container='; then
        return 0
    fi
    return 1
}

has_working_driver() {
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

has_cublas() {
    local d f
    for d in /usr/local/cuda/lib64 /usr/local/cuda/targets/x86_64-linux/lib \
             /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu; do
        for f in "$d"/libcublas.so.13 "$d"/libcublas.so.12 "$d"/libcublas.so; do
            [[ -e "$f" ]] && return 0
        done
    done
    if command -v ldconfig >/dev/null 2>&1; then
        ldconfig -p 2>/dev/null | grep -qE 'libcublas\.so\.(13|12)' && return 0
    fi
    return 1
}

detect_cuda_repo_slug() {
    if [[ ! -r /etc/os-release ]]; then
        return 1
    fi
    # shellcheck disable=SC1091
    source /etc/os-release
    local id="${ID:-}" ver="${VERSION_ID:-}" codename="${VERSION_CODENAME:-}"
    case "$id" in
        debian)
            case "$ver" in
                13*|*)
                    if [[ "$ver" == 12* || "$codename" == "bookworm" ]]; then
                        echo "debian12"
                    elif [[ "$ver" == 13* || "$codename" == "trixie" ]]; then
                        echo "debian13"
                    else
                        return 1
                    fi
                    ;;
            esac
            ;;
        ubuntu)
            case "$ver" in
                24.04*) echo "ubuntu2404" ;;
                22.04*) echo "ubuntu2204" ;;
                *)      return 1 ;;
            esac
            ;;
        *)
            return 1
            ;;
    esac
}

# ------------------------------------------------------------------ 2. Inspect state
if ! detect_nvidia_pci; then
    if [[ $FORCE -eq 0 ]]; then
        log "No NVIDIA GPU detected on this machine -- nothing to install."
        exit 0
    fi
    warn "No NVIDIA GPU detected, continuing because --force was passed."
fi

IN_CONTAINER=0
if detect_container; then
    IN_CONTAINER=1
fi

DRIVER_OK=0
if has_working_driver; then
    DRIVER_OK=1
fi

CUBLAS_OK=0
if has_cublas; then
    CUBLAS_OK=1
fi

log "NVIDIA GPU detected (container=$([[ $IN_CONTAINER -eq 1 ]] && echo yes || echo no), driver_loaded=$([[ $DRIVER_OK -eq 1 ]] && echo yes || echo no), cublas=$([[ $CUBLAS_OK -eq 1 ]] && echo yes || echo no))."

if [[ $DRIVER_OK -eq 1 ]]; then
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null \
        | while IFS= read -r line; do log "  GPU: $line"; done
fi

if [[ $CHECK_ONLY -eq 1 ]]; then
    if [[ $DRIVER_OK -eq 0 ]]; then
        if [[ $IN_CONTAINER -eq 1 ]]; then
            warn "Inside a container without a working NVIDIA driver; install/passthrough the NVIDIA driver on the host."
        else
            warn "NVIDIA driver is not loaded. Run: sudo rad-setup-nvidia --yes"
        fi
        exit 10
    fi
    if [[ $CUBLAS_OK -eq 0 ]]; then
        warn "Userspace libcublas not found (libcuda will use software GEMM fallback). Run: sudo rad-setup-nvidia --runtime-only --yes"
        exit 11
    fi
    log "NVIDIA driver and cuBLAS runtime are ready for smooth-radiance-cuda."
    exit 0
fi

# Nothing left to install?
NEED_DRIVER=0
if [[ $DRIVER_OK -eq 0 && $IN_CONTAINER -eq 0 && $RUNTIME_ONLY -eq 0 ]]; then
    NEED_DRIVER=1
fi
NEED_CUBLAS=0
if [[ $CUBLAS_OK -eq 0 ]]; then
    NEED_CUBLAS=1
fi

if [[ $NEED_DRIVER -eq 0 && $NEED_CUBLAS -eq 0 ]]; then
    if [[ $DRIVER_OK -eq 0 && $IN_CONTAINER -eq 1 ]]; then
        warn "Container environment detected: kernel driver must be installed and passed through by the host."
    else
        log "NVIDIA driver and cuBLAS runtime are already installed -- nothing to do."
    fi
    exit 0
fi

# ------------------------------------------------------------------ 3. Resolve repo & packages
ARCH="$(dpkg --print-architecture 2>/dev/null || uname -m)"
if [[ "$ARCH" != "amd64" && "$ARCH" != "x86_64" ]]; then
    err "Automated setup currently supports amd64/x86_64 (found: $ARCH)."
    exit 1
fi

REPO_SLUG="$(detect_cuda_repo_slug || true)"
if [[ -z "$REPO_SLUG" ]]; then
    err "Unsupported OS for automated NVIDIA repo setup (supported: Debian 12/13, Ubuntu 22.04/24.04)."
    exit 1
fi

KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/${REPO_SLUG}/x86_64/cuda-keyring_1.1-1_all.deb"

if [[ $DRY_RUN -eq 0 && $EUID -ne 0 ]]; then
    err "Root privileges are required to install packages. Re-run with sudo."
    exit 1
fi

run_cmd() {
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '[dry-run] %s\n' "$*"
    else
        "$@"
    fi
}

if [[ $ASSUME_YES -eq 0 && $DRY_RUN -eq 0 ]]; then
    log "Planned actions on ${REPO_SLUG}:"
    log "  - Configure NVIDIA signed APT repository (${REPO_SLUG})"
    [[ $NEED_DRIVER -eq 1 ]] && log "  - Install linux-headers and unified NVIDIA open kernel driver (nvidia-open, Turing sm_75 .. Blackwell sm_120+)"
    [[ $NEED_CUBLAS -eq 1 ]] && log "  - Install userspace libcublas runtime library"
    printf 'Proceed? [y/N] '
    read -r ans
    case "$ans" in
        y|Y|yes|YES) ;;
        *) log "Aborted."; exit 0 ;;
    esac
fi

export DEBIAN_FRONTEND=noninteractive

# ------------------------------------------------------------------ 4. Configure NVIDIA APT repo
if ! dpkg -s cuda-keyring >/dev/null 2>&1 && ! ls /etc/apt/sources.list.d/*cuda* >/dev/null 2>&1; then
    log "Installing NVIDIA signed cuda-keyring for ${REPO_SLUG}..."
    run_cmd apt-get update
    run_cmd apt-get install -y --no-install-recommends ca-certificates curl gnupg
    tmp_deb="/tmp/cuda-keyring-${REPO_SLUG}.deb"
    run_cmd curl -fsSL "$KEYRING_URL" -o "$tmp_deb"
    run_cmd dpkg -i "$tmp_deb"
    run_cmd rm -f "$tmp_deb"
fi

run_cmd apt-get update

# ------------------------------------------------------------------ 5. Install driver + cuBLAS
PKGS=()
if [[ $NEED_DRIVER -eq 1 ]]; then
    KREL="$(uname -r)"
    if apt-cache show "linux-headers-${KREL}" >/dev/null 2>&1; then
        PKGS+=("linux-headers-${KREL}")
    fi
    # nvidia-open supports Turing (sm_75), Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90),
    # and is REQUIRED for Blackwell (sm_120/RTX 50xx).
    if apt-cache show nvidia-open >/dev/null 2>&1; then
        PKGS+=("nvidia-open")
    elif apt-cache show cuda-drivers-open >/dev/null 2>&1; then
        PKGS+=("cuda-drivers-open")
    elif apt-cache show nvidia-driver >/dev/null 2>&1; then
        PKGS+=("nvidia-driver")
    else
        err "Could not find nvidia-open or nvidia-driver package in APT repositories."
        exit 1
    fi
fi

if [[ $NEED_CUBLAS -eq 1 ]]; then
    # Pick the newest available userspace libcublas runtime (libcuda dlopens 13 or 12).
    CUBLAS_PKG=""
    for cand in libcublas-13-5 libcublas-13-2 libcublas-13-1 libcublas-13-0 \
                libcublas-12-9 libcublas-12-8 libcublas-12-6 libcublas12; do
        if apt-cache show "$cand" >/dev/null 2>&1; then
            CUBLAS_PKG="$cand"
            break
        fi
    done
    if [[ -n "$CUBLAS_PKG" ]]; then
        PKGS+=("$CUBLAS_PKG")
    else
        warn "No libcublas runtime package found in APT; libcuda will use its built-in CUDA GEMM kernels."
    fi
fi

if [[ ${#PKGS[@]} -gt 0 ]]; then
    log "Installing packages: ${PKGS[*]}"
    run_cmd apt-get install -y --no-install-recommends "${PKGS[@]}"
fi

if [[ $DRY_RUN -eq 1 ]]; then
    log "Dry run complete."
    exit 0
fi

# Refresh linker cache so dlopen("libcublas.so.*") finds newly installed libraries immediately.
ldconfig 2>/dev/null || true

if [[ $NEED_DRIVER -eq 1 ]] && ! has_working_driver; then
    log "NVIDIA open kernel driver installed. A reboot is required to load the new nvidia kernel module."
    log "After rebooting, verify with: rad-setup-nvidia --check && rad-info --plugins"
else
    log "NVIDIA runtime setup complete. Verify with: rad-info --plugins"
fi
