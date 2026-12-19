#!/usr/bin/env bash
# scripts/setup-nvidia.sh (installed as rad-setup-nvidia)
#
# Hardware-gated, idempotent NVIDIA driver + cuBLAS runtime installer for Smooth Radiance.
# Safe to run unconditionally on any Linux host:
#   - Scans PCI devices (/sys/bus/pci/devices) for NVIDIA GPUs (vendor 0x10de, VGA/3D controller).
#   - Exits 0 without touching the system if NO NVIDIA GPU is present.
#   - Inside LXC/Docker/Podman containers, NEVER installs kernel modules (the host owns nvidia.ko);
#     installs only missing userspace libcublas runtime libraries for Tensor Core GEMMs.
#   - Automatically selects the right driver branch from the detected PCI device IDs:
#       * Pascal (sm_60/sm_61: P100, P40, P4, GTX 10xx, Quadro P-series):
#           Installs NVIDIA's final Pascal-capable R580 proprietary driver (`cuda-drivers-580` /
#           `nvidia-driver-580` + `nvidia-driver-pinning-580`, NEVER `nvidia-open`) and
#           `libcublas-12-9` (using NVIDIA's signed debian12 repo on Debian 12/13 since debian13
#           ships R590+ only).
#       * Turing (sm_75) through Blackwell (sm_120+):
#           Installs NVIDIA's unified open kernel driver (`nvidia-open`, required for RTX 50xx)
#           and userspace `libcublas` from NVIDIA's official signed repo.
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
#   1   Error (unsupported distro, incompatible mixed GPUs, missing root, apt failure)

set -euo pipefail

CHECK_ONLY=0
ASSUME_YES=0
DRY_RUN=0
RUNTIME_ONLY=0
FORCE=0
SIMULATE_PCI_IDS=()

usage() {
    sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)        CHECK_ONLY=1 ;;
        -y|--yes)       ASSUME_YES=1 ;;
        --dry-run)      DRY_RUN=1 ;;
        --runtime-only) RUNTIME_ONLY=1 ;;
        --force)        FORCE=1 ;;
        --simulate-pci)
            shift
            SIMULATE_PCI_IDS+=("${1:-}")
            DRY_RUN=1
            ;;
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

# ------------------------------------------------------------------ 1. Hardware & arch detection
# Classify a 16-bit NVIDIA PCI device ID (e.g. 0x1b06) into architecture family:
#   pascal    : GP100 (0x15f0-0x15ff), GP102/GP104 (0x1b00-0x1bff),
#               GP106/GP107 (0x1c00-0x1cff), GP108 (0x1d00-0x1d5f)
#   blackwell : GB10x/GB20x (0x2900-0x29ff, 0x2b00-0x2dff, 0x2f00-0x2fff) -- requires nvidia-open
#   modern    : Turing/Ampere/Ada/Hopper (supports both nvidia-open and R580 proprietary)
classify_pci_id() {
    local raw="${1,,}"
    raw="${raw#0x}"
    local id=$((16#${raw}))
    # Pascal (sm_60 / sm_61): GP100, GP102, GP104, GP106, GP107, GP108.
    # Note: 0x1db0..0x1dff is Volta GV100, excluded by the <= 0x1d5f bound.
    if (( (id >= 0x15f0 && id <= 0x15ff) ||
          (id >= 0x1b00 && id <= 0x1bff) ||
          (id >= 0x1c00 && id <= 0x1cff) ||
          (id >= 0x1d00 && id <= 0x1d5f) )); then
        echo "pascal"
        return 0
    fi
    # Blackwell (sm_100 / sm_120 / sm_121): requires nvidia-open kernel module.
    if (( (id >= 0x2900 && id <= 0x29ff) ||
          (id >= 0x2b00 && id <= 0x2dff) ||
          (id >= 0x2f00 && id <= 0x2fff) )); then
        echo "blackwell"
        return 0
    fi
    echo "modern"
}

PCI_DEVICE_IDS=()
HAS_NVIDIA=0
HAS_PASCAL=0
HAS_BLACKWELL=0

scan_nvidia_gpus() {
    local dev vendor cls did fam cap
    if [[ ${#SIMULATE_PCI_IDS[@]} -gt 0 ]]; then
        for did in "${SIMULATE_PCI_IDS[@]}"; do
            [[ -n "$did" ]] || continue
            HAS_NVIDIA=1
            PCI_DEVICE_IDS+=("$did")
            fam="$(classify_pci_id "$did")"
            [[ "$fam" == "pascal" ]] && HAS_PASCAL=1
            [[ "$fam" == "blackwell" ]] && HAS_BLACKWELL=1
        done
        return 0
    fi

    if [[ -d /sys/bus/pci/devices ]]; then
        for dev in /sys/bus/pci/devices/*; do
            [[ -r "$dev/vendor" && -r "$dev/class" ]] || continue
            vendor="$(<"$dev/vendor")"
            cls="$(<"$dev/class")"
            # Vendor 0x10de = NVIDIA; class 0x0300xx = VGA controller, 0x0302xx = 3D controller.
            if [[ "$vendor" == "0x10de" && ( "$cls" == 0x0300* || "$cls" == 0x0302* ) ]]; then
                HAS_NVIDIA=1
                if [[ -r "$dev/device" ]]; then
                    did="$(<"$dev/device")"
                    PCI_DEVICE_IDS+=("$did")
                    fam="$(classify_pci_id "$did")"
                    [[ "$fam" == "pascal" ]] && HAS_PASCAL=1
                    [[ "$fam" == "blackwell" ]] && HAS_BLACKWELL=1
                fi
            fi
        done
    fi

    # Container passthrough fallback: /dev/nvidia0 exists even when /sys/bus/pci is masked.
    if [[ $HAS_NVIDIA -eq 0 && -e /dev/nvidia0 ]]; then
        HAS_NVIDIA=1
    fi

    # Refine with live compute_cap when nvidia-smi is already available.
    if command -v nvidia-smi >/dev/null 2>&1; then
        while IFS= read -r cap; do
            cap="${cap//[[:space:]]/}"
            case "$cap" in
                6.0|6.1) HAS_PASCAL=1 ;;
                10.*|12.*) HAS_BLACKWELL=1 ;;
            esac
        done < <(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)
    fi
}

detect_container() {
    if [[ ${#SIMULATE_PCI_IDS[@]} -gt 0 ]]; then
        return 1
    fi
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
    [[ ${#SIMULATE_PCI_IDS[@]} -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

has_cublas() {
    [[ ${#SIMULATE_PCI_IDS[@]} -gt 0 ]] && return 1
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

detect_distro_slug() {
    if [[ ! -r /etc/os-release ]]; then
        return 1
    fi
    # shellcheck disable=SC1091
    source /etc/os-release
    local id="${ID:-}" ver="${VERSION_ID:-}" codename="${VERSION_CODENAME:-}"
    case "$id" in
        debian)
            if [[ "$ver" == 12* || "$codename" == "bookworm" ]]; then
                echo "debian12"
            elif [[ "$ver" == 13* || "$codename" == "trixie" ]]; then
                echo "debian13"
            else
                return 1
            fi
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
scan_nvidia_gpus

if [[ $HAS_NVIDIA -eq 0 ]]; then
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

DRIVER_BRANCH="nvidia-open"
if [[ $HAS_PASCAL -eq 1 ]]; then
    DRIVER_BRANCH="proprietary-580 (Pascal legacy LTS)"
fi

log "NVIDIA GPU detected (pci=[${PCI_DEVICE_IDS[*]:-devnode}], pascal=$([[ $HAS_PASCAL -eq 1 ]] && echo yes || echo no), container=$([[ $IN_CONTAINER -eq 1 ]] && echo yes || echo no), driver_loaded=$([[ $DRIVER_OK -eq 1 ]] && echo yes || echo no), cublas=$([[ $CUBLAS_OK -eq 1 ]] && echo yes || echo no), branch=${DRIVER_BRANCH})."

if [[ $DRIVER_OK -eq 1 ]]; then
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null \
        | while IFS= read -r line; do log "  GPU: $line"; done
fi

if [[ $HAS_PASCAL -eq 1 && $HAS_BLACKWELL -eq 1 && $IN_CONTAINER -eq 0 && $RUNTIME_ONLY -eq 0 ]]; then
    err "Incompatible mixed GPU configuration detected: Pascal (requires proprietary <= R580) and Blackwell (requires nvidia-open) cannot share one NVIDIA kernel module on Linux."
    exit 1
fi

if [[ $CHECK_ONLY -eq 1 ]]; then
    if [[ $DRIVER_OK -eq 0 ]]; then
        if [[ $IN_CONTAINER -eq 1 ]]; then
            warn "Inside a container without a working NVIDIA driver; install/passthrough the NVIDIA driver on the host."
        else
            warn "NVIDIA driver is not loaded (recommended branch: ${DRIVER_BRANCH}). Run: sudo rad-setup-nvidia --yes"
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

REPO_SLUG="$(detect_distro_slug || true)"
if [[ -z "$REPO_SLUG" ]]; then
    if [[ ${#SIMULATE_PCI_IDS[@]} -gt 0 ]]; then
        REPO_SLUG="debian13"
    else
        err "Unsupported OS for automated NVIDIA repo setup (supported: Debian 12/13, Ubuntu 22.04/24.04)."
        exit 1
    fi
fi

# NVIDIA's debian13 repo only carries R590+ drivers and CUDA 13.1+ (which dropped Pascal sm_6x).
# When a Pascal GPU is present on Debian 13, use NVIDIA's signed debian12 repo which provides
# the final Pascal-capable R580 proprietary branch (cuda-drivers-580 / nvidia-driver-pinning-580)
# and libcublas-12-9.
NVIDIA_REPO_SLUG="$REPO_SLUG"
if [[ $HAS_PASCAL -eq 1 && "$REPO_SLUG" == "debian13" ]]; then
    NVIDIA_REPO_SLUG="debian12"
    log "Pascal GPU detected on Debian 13 -- selecting NVIDIA debian12 repo for R580 proprietary driver + libcublas-12-9."
fi

KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/${NVIDIA_REPO_SLUG}/x86_64/cuda-keyring_1.1-1_all.deb"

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
    log "Planned actions on ${REPO_SLUG} (NVIDIA repo: ${NVIDIA_REPO_SLUG}):"
    log "  - Configure NVIDIA signed APT repository (${NVIDIA_REPO_SLUG})"
    if [[ $NEED_DRIVER -eq 1 ]]; then
        if [[ $HAS_PASCAL -eq 1 ]]; then
            log "  - Install linux-headers and R580 proprietary NVIDIA driver (cuda-drivers-580 + pinning, required for Pascal sm_60/sm_61)"
        else
            log "  - Install linux-headers and unified NVIDIA open kernel driver (nvidia-open, Turing sm_75 .. Blackwell sm_120+)"
        fi
    fi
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
NEED_REPO_SETUP=0
if [[ $DRY_RUN -eq 1 ]]; then
    NEED_REPO_SETUP=1
elif ! dpkg -s cuda-keyring >/dev/null 2>&1 && ! ls /etc/apt/sources.list.d/*cuda* >/dev/null 2>&1; then
    NEED_REPO_SETUP=1
elif [[ $HAS_PASCAL -eq 1 ]] && ! apt-cache show cuda-drivers-580 >/dev/null 2>&1; then
    # Existing debian13 CUDA repo lacks R580 Pascal packages; add debian12 keyring.
    NEED_REPO_SETUP=1
fi

if [[ $NEED_REPO_SETUP -eq 1 ]]; then
    log "Installing NVIDIA signed cuda-keyring for ${NVIDIA_REPO_SLUG}..."
    run_cmd apt-get update
    run_cmd apt-get install -y --no-install-recommends ca-certificates curl gnupg
    tmp_deb="/tmp/cuda-keyring-${NVIDIA_REPO_SLUG}.deb"
    run_cmd curl -fsSL "$KEYRING_URL" -o "$tmp_deb"
    run_cmd dpkg -i "$tmp_deb"
    run_cmd rm -f "$tmp_deb"
fi

run_cmd apt-get update

# ------------------------------------------------------------------ 5. Install driver + cuBLAS
PKGS=()
if [[ $NEED_DRIVER -eq 1 ]]; then
    KREL="$(uname -r)"
    if [[ $DRY_RUN -eq 1 ]] || apt-cache show "linux-headers-${KREL}" >/dev/null 2>&1; then
        PKGS+=("linux-headers-${KREL}")
    fi

    if [[ $HAS_PASCAL -eq 1 ]]; then
        # Pascal (sm_60 / sm_61) requires the proprietary closed kernel module <= R580.
        # NEVER install nvidia-open on Pascal (no GSP firmware support).
        if [[ $DRY_RUN -eq 1 ]]; then
            if [[ "$NVIDIA_REPO_SLUG" == debian* ]]; then
                PKGS+=("nvidia-driver-pinning-580" "cuda-drivers-580")
            else
                PKGS+=("cuda-drivers-580")
            fi
        else
            if apt-cache show nvidia-driver-pinning-580 >/dev/null 2>&1; then
                PKGS+=("nvidia-driver-pinning-580")
            fi
            if apt-cache show cuda-drivers-580 >/dev/null 2>&1; then
                PKGS+=("cuda-drivers-580")
            elif apt-cache show nvidia-driver-580 >/dev/null 2>&1; then
                PKGS+=("nvidia-driver-580")
            elif apt-cache show nvidia-driver >/dev/null 2>&1; then
                PKGS+=("nvidia-driver")
            else
                err "Could not find a Pascal-compatible proprietary driver (cuda-drivers-580 / nvidia-driver-580 / nvidia-driver)."
                exit 1
            fi
        fi
    else
        # Turing (sm_75) through Blackwell (sm_120+): unified nvidia-open kernel module.
        if [[ $DRY_RUN -eq 1 ]]; then
            PKGS+=("nvidia-open")
        elif apt-cache show nvidia-open >/dev/null 2>&1; then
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
fi

if [[ $NEED_CUBLAS -eq 1 ]]; then
    CUBLAS_PKG=""
    if [[ $DRY_RUN -eq 1 ]]; then
        CUBLAS_PKG="$([[ "$NVIDIA_REPO_SLUG" == "debian13" ]] && echo "libcublas-13-5" || echo "libcublas-12-9")"
    else
        # On Pascal (R580 driver -> CUDA 12.9/13.0 ceiling), prefer libcublas-12-9 first.
        if [[ $HAS_PASCAL -eq 1 ]]; then
            CANDS=(libcublas-12-9 libcublas-12-8 libcublas-12-6 libcublas12)
        else
            CANDS=(libcublas-13-5 libcublas-13-2 libcublas-13-1 libcublas-12-9 libcublas-12-8 libcublas-12-6 libcublas12)
        fi
        for cand in "${CANDS[@]}"; do
            if apt-cache show "$cand" >/dev/null 2>&1; then
                CUBLAS_PKG="$cand"
                break
            fi
        done
    fi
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
    log "NVIDIA driver (${DRIVER_BRANCH}) installed. A reboot is required to load the new nvidia kernel module."
    log "After rebooting, verify with: rad-setup-nvidia --check && rad-info --plugins"
else
    log "NVIDIA runtime setup complete. Verify with: rad-info --plugins"
fi
