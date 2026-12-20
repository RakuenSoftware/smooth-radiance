// SPDX-License-Identifier: Apache-2.0
/* topo.h -- Multi-GPU NUMA thread pinning, PCIe topology ordering, and asymmetric VRAM sharding.
 *
 * Pure Linux sysfs + POSIX pthreads (zero vendor SDK dependencies; works identically for AMD ROCm,
 * NVIDIA CUDA, and future backends):
 *   1. Reads `/sys/bus/pci/devices/<bdf>/numa_node` and pins each TP rank's worker thread to its
 *      GPU's local NUMA CPUs (`pthread_setaffinity_np`), avoiding cross-socket UPI/xGMI hops on
 *      host-mailbox collectives and H2D expert transfers. Opt-out: `RADIANCE_NO_NUMA_PIN=1`.
 *   2. Resolves PCIe root-complex / upstream switch bridge ancestry + P2P matrix to order auto-
 *      selected multi-GPU cards so adjacent TP ranks share the fastest interconnect.
 *   3. Computes proportional per-card capacity shares for heterogeneous/asymmetric VRAM setups.
 */
#pragma once

#include "device.h"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace rad::topo {

/* Parse Linux cpulist format (e.g. "0-7,16-23") into a cpu_set_t. Returns number of CPUs set. */
inline int parse_cpulist(const std::string& list, cpu_set_t* out) {
    CPU_ZERO(out);
    int count = 0;
    const char* p = list.c_str();
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r') ++p;
        if (!*p) break;
        char* end = nullptr;
        long lo = std::strtol(p, &end, 10);
        if (end == p) break;
        long hi = lo;
        p = end;
        if (*p == '-') {
            ++p;
            hi = std::strtol(p, &end, 10);
            if (end == p) break;
            p = end;
        }
        if (lo < 0) lo = 0;
        if (hi >= CPU_SETSIZE) hi = CPU_SETSIZE - 1;
        for (long c = lo; c <= hi; ++c) {
            CPU_SET((int)c, out);
            ++count;
        }
    }
    return count;
}

/* NUMA node for PCI BDF ("0000:03:00.0"), or -1 if unavailable / single-socket unknown. */
inline int gpu_numa_node(const std::string& pci_bdf) {
    if (pci_bdf.empty()) return -1;
    const std::string path = "/sys/bus/pci/devices/" + pci_bdf + "/numa_node";
    std::ifstream f(path);
    int node = -1;
    if (!(f >> node)) return -1;
    return node >= 0 ? node : -1;
}

/* Canonical PCIe upstream bridge prefix for `pci_bdf` (e.g. "/sys/devices/pci0000:00/0000:00:01.0")
 * so GPUs under the same PCIe root port or switch share the longest common prefix. */
inline std::string gpu_pcie_path(const std::string& pci_bdf) {
    if (pci_bdf.empty()) return {};
    const std::string link = "/sys/bus/pci/devices/" + pci_bdf;
    char resolved[PATH_MAX];
    if (!::realpath(link.c_str(), resolved)) return pci_bdf;
    std::string s(resolved);
    /* Strip the leaf endpoint directory so siblings under the same switch share the same key. */
    const size_t slash = s.rfind('/');
    return (slash != std::string::npos) ? s.substr(0, slash) : s;
}

/* Count shared PCIe hierarchy path components between two canonical PCIe paths (higher = closer). */
inline int pcie_common_depth(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return 0;
    size_t i = 0;
    const size_t lim = std::min(a.size(), b.size());
    int slashes = 0;
    while (i < lim && a[i] == b[i]) {
        if (a[i] == '/') ++slashes;
        ++i;
    }
    return slashes;
}

/* Pin the calling thread to CPUs on `numa_node`. Returns true if affinity was applied. */
inline bool pin_current_thread_to_numa(int numa_node) {
    if (numa_node < 0) return false;
    const char* no_pin = std::getenv("RADIANCE_NO_NUMA_PIN");
    if (no_pin && no_pin[0] == '1' && no_pin[1] == '\0') return false;

    const std::string path =
        "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line)) return false;

    cpu_set_t mask;
    if (parse_cpulist(line, &mask) <= 0) return false;
    return ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &mask) == 0;
}

/* Pin the calling rank worker thread to `device`'s local NUMA node (best-effort; returns node
 * pinned to, or -1 if skipped/unavailable). */
inline int pin_thread_for_device(int device) {
    if (device < 0) return -1;
    const std::string bdf = dev_pci_address(device);
    const int node = gpu_numa_node(bdf);
    if (node < 0) return -1;
    return pin_current_thread_to_numa(node) ? node : -1;
}

/* Greedy locality ordering for auto-selected GPUs: groups cards sharing P2P links, PCIe switches,
 * and NUMA nodes into adjacent TP ranks so ring/two-shot/all-reduce traffic stays local. */
inline std::vector<int> order_cards_by_topology(
    const std::vector<int>& cards,
    const std::vector<std::string>& pcie_paths,
    const std::vector<int>& numa_nodes,
    const std::vector<std::vector<int>>& p2p_matrix) {
    const size_t n = cards.size();
    if (n <= 2) return cards;
    if (pcie_paths.size() != n || numa_nodes.size() != n || p2p_matrix.size() != n) return cards;

    auto affinity = [&](size_t a, size_t b) -> int {
        int score = 0;
        if (b < p2p_matrix[a].size() && p2p_matrix[a][b] > 0) score += 1000;
        if (a < p2p_matrix[b].size() && p2p_matrix[b][a] > 0) score += 1000;
        if (numa_nodes[a] >= 0 && numa_nodes[a] == numa_nodes[b]) score += 100;
        score += 10 * pcie_common_depth(pcie_paths[a], pcie_paths[b]);
        return score;
    };

    /* Start from the card with the highest total peer connectivity (tie-break: lowest index). */
    size_t start = 0;
    int best_deg = -1;
    for (size_t i = 0; i < n; ++i) {
        int deg = 0;
        for (size_t j = 0; j < n; ++j) if (i != j) deg += affinity(i, j);
        if (deg > best_deg) { best_deg = deg; start = i; }
    }

    std::vector<bool> used(n, false);
    std::vector<int> ordered;
    ordered.reserve(n);
    size_t cur = start;
    used[cur] = true;
    ordered.push_back(cards[cur]);
    for (size_t step = 1; step < n; ++step) {
        size_t next = n;
        int best = INT_MIN;
        for (size_t j = 0; j < n; ++j) {
            if (used[j]) continue;
            const int sc = affinity(cur, j);
            if (sc > best) { best = sc; next = j; }
        }
        if (next == n) break;
        used[next] = true;
        ordered.push_back(cards[next]);
        cur = next;
    }
    return ordered;
}

/* Proportional integer sharding of `total_units` (e.g. layers or MoE expert slots) across cards
 * with heterogeneous usable VRAM `usable_bytes`, using Hamilton largest-remainder apportionment. */
inline std::vector<int> asymmetric_vram_shares(const std::vector<uint64_t>& usable_bytes,
                                               int total_units) {
    const size_t n = usable_bytes.size();
    std::vector<int> shares(n, 0);
    if (n == 0 || total_units <= 0) return shares;
    uint64_t sum = 0;
    for (uint64_t b : usable_bytes) sum += b;
    if (sum == 0) {
        const int base = total_units / (int)n;
        const int rem  = total_units % (int)n;
        for (size_t i = 0; i < n; ++i) shares[i] = base + ((int)i < rem ? 1 : 0);
        return shares;
    }

    struct Rem { double frac; size_t idx; };
    std::vector<Rem> rems(n);
    int assigned = 0;
    for (size_t i = 0; i < n; ++i) {
        const double exact = (double)total_units * ((double)usable_bytes[i] / (double)sum);
        shares[i] = (int)exact;
        assigned += shares[i];
        rems[i] = { exact - (double)shares[i], i };
    }
    std::sort(rems.begin(), rems.end(), [](const Rem& a, const Rem& b) {
        if (a.frac != b.frac) return a.frac > b.frac;
        return a.idx < b.idx;
    });
    for (int k = 0; k < total_units - assigned && (size_t)k < n; ++k) {
        shares[rems[(size_t)k].idx] += 1;
    }
    return shares;
}

}  // namespace rad::topo
