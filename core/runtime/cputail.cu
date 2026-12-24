// SPDX-License-Identifier: Apache-2.0
/* cputail.cu -- NVIDIA CUDA port of the CPU tail's mailbox kernels (ct_post and ct_merge).
 *
 * Compatible with sm_60 (Pascal) through sm_120 (Blackwell): uses system-scope atomics
 * (`atomicAdd_system` / `atomicExch_system` + `__threadfence_system()`) and PTX `globaltimer`
 * (1 GHz wall-clock nanoseconds, immune to SM clock throttling).
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#include "cputail.h"

namespace {

constexpr int kPostThreads  = 512;
constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks  = 16;

__device__ __forceinline__ uint64_t cu_wall_clock_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t cu_sys_load_u32(const uint32_t* p) {
    const uint32_t v = atomicAdd_system(const_cast<uint32_t*>(p), 0u);
    __threadfence_system();
    return v;
}

__device__ __forceinline__ void cu_sys_store_u32(uint32_t* p, uint32_t v) {
    __threadfence_system();
    atomicExch_system(p, v);
}

__device__ __forceinline__ uint64_t cu_sys_load_u64(const uint64_t* p) {
    return (uint64_t)atomicAdd_system(const_cast<unsigned long long*>((const unsigned long long*)p), 0ULL);
}

__device__ __forceinline__ void cu_sys_store_u64(uint64_t* p, uint64_t v) {
    atomicExch_system(reinterpret_cast<unsigned long long*>(p), (unsigned long long)v);
}

__device__ __forceinline__ void cu_sys_store_f64(double* p, double v) {
    unsigned long long bits;
    memcpy(&bits, &v, sizeof(bits));
    atomicExch_system(reinterpret_cast<unsigned long long*>(p), bits);
}

__device__ int ct_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    int x = v;
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == 31) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ bool ct_in_pool(uint64_t p, const rad::CtPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

__global__ __launch_bounds__(kPostThreads) void ct_post_cu(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int32_t* __restrict__ inv,
    int T, int ne, void* const* map,
    const int8_t* __restrict__ aq, const float* __restrict__ as, int rows,
    int n_embd, int n_as, int top_k, int cap, int check, rad::CtBox* box, const uint32_t* done,
    rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax,
    int kind, float relu2_limit, int relu2_round, int ue8m0) {
    __shared__ int s_sorted[rad::kCtMaxSlots];
    __shared__ int s_w[33];
    __shared__ int s_hist[rad::kCtMaxRows + 1];
    __shared__ int s_ok, s_skip, s_cutoff, s_rem, s_eff_cap;
    const int tid = threadIdx.x;
    if (tid == 0) {
        ctl->layer = layer;
        const int skip = !rad::ct_ctl_try_claim_box(ctl, done);
        s_skip = skip;
        if (skip) ctl->n_list = 0;
    }
    __syncthreads();
    if (s_skip) return;
    for (int i = tid; i < T; i += blockDim.x) s_sorted[i] = sorted[i];
    if (tid == 0) s_ok = map != nullptr && eoff[ne] >= 0 && eoff[ne] <= T;
    int c0 = 0, cnt = 0, host = 0;
    uint64_t p[4] = { 0, 0, 0, 0 };
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && map) {
            host = 1;
            for (int k = 0; k < 4; ++k) {
                void* const* ent = (void* const*)(uintptr_t)cu_sys_load_u64(
                    (const uint64_t*)&map[(size_t)tid * 4 + k]);
                if (!ent) { host = 0; break; }
                p[k] = (uint64_t)(uintptr_t)*ent;
                if (!ct_in_pool(p[k], box->pools)) { host = 0; break; }
            }
        }
    }
    __syncthreads();
    if (!s_ok) host = 0;
    int n_host = 0;
    const int hpos = ct_scan(host, s_w, &n_host);
    if (tid == 0) {
        int ec = cap < rad::kCtMaxJobs ? cap : rad::kCtMaxJobs;
        if (ec < 0) ec = 0;
        const int reg = rad::ct_regime_for_rows(rows);
        const uint32_t share_q16 = cu_sys_load_u32(&done[1 + reg]);
        if (share_q16 > 0u && share_q16 <= 65536u && n_host > 0) {
            const int dyn_cap = (int)(((uint64_t)n_host * (65536u - share_q16) + 32768u) >> 16);
            if (dyn_cap < ec) ec = dyn_cap;
        }
        s_eff_cap = ec;
    }
    if (tid <= rad::kCtMaxRows) s_hist[tid] = 0;
    __syncthreads();
    const int eff_cap = s_eff_cap;
    int eff = 0;
    if (n_host <= eff_cap) {
        eff = host && hpos < eff_cap;
    } else if (eff_cap > 0) {
        const int c = host ? (cnt < rad::kCtMaxRows ? cnt : rad::kCtMaxRows) : 0;
        if (host) atomicAdd(&s_hist[c], 1);
        __syncthreads();
        if (tid == 0) {
            int cum = 0, cut = rad::kCtMaxRows + 1, rem = 0;
            for (int b = 1; b <= rad::kCtMaxRows; ++b) {
                if (cum + s_hist[b] > eff_cap) {
                    cut = b;
                    rem = eff_cap - cum;
                    break;
                }
                cum += s_hist[b];
            }
            s_cutoff = cut;
            s_rem = rem;
        }
        __syncthreads();
        const int cut = s_cutoff, rem = s_rem;
        int cut_tot = 0;
        const int cut_pos = ct_scan((host && c == cut) ? 1 : 0, s_w, &cut_tot);
        eff = host && (c < cut || (c == cut && cut_pos < rem));
    }
    int nj = 0, nl = 0, row0 = c0, lpos = 0;
    const int j = ct_scan(eff, s_w, &nj);
    if (check) {
        lpos = ct_scan(eff ? cnt : 0, s_w, &nl);
    } else {
        int vt = 0, ht = 0;
        const int vpre = ct_scan(eff ? 0 : cnt, s_w, &vt);
        lpos = ct_scan(eff ? cnt : 0, s_w, &ht);
        nl = ht;
        if (nj > 0) {
            if (tid < ne) eoff[tid] = vpre;
            if (tid == 0) eoff[ne] = vt;
            if (cnt > 0 && !eff)
                for (int i = 0; i < cnt; ++i) {
                    const int sl = s_sorted[c0 + i];
                    sorted[vpre + i] = sl;
                    if (inv && sl >= 0 && sl < T) inv[sl] = vpre + i;
                }
            row0 = vt + lpos;
        }
    }
    if (eff) {
        box->jobs[j] = { p[0], p[1], p[2], p[3], tid & 1, row0, cnt, 0 };
        for (int i = 0; i < cnt; ++i) {
            const int sl = s_sorted[c0 + i];
            if (!check) {
                sorted[row0 + i] = sl;
                if (inv && sl >= 0 && sl < T) inv[sl] = row0 + i;
            }
            box->slot[row0 + i] = sl;
            ctl->list[lpos + i] = row0 + i;
        }
    }
    if (tid == 0) ctl->n_list = nj > 0 ? nl : 0;
    if (nj > 0) {
        const int nq = rows * n_embd / 16;
        for (int i = tid; i < nq; i += blockDim.x)
            ((uint4*)box->aq)[i] = ((const uint4*)aq)[i];
        for (int i = tid; i < rows * n_as; i += blockDim.x) box->as[i] = as[i];
        if (tid == 0) {
            box->n_jobs = nj; box->rows = rows; box->top_k = top_k; box->layer = layer;
            box->n_embd = n_embd; box->a_group = n_embd / n_as; box->check = check;
            box->kind = kind;
            box->wq0 = wq0; box->wq1 = wq1; box->wmax = wmax;
            box->relu2_limit = relu2_limit; box->relu2_round = relu2_round; box->ue8m0 = ue8m0;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && nj > 0) {
        const uint32_t s = rad::ct_ctl_next_seq(ctl->ctr);
        ctl->ctr = s;
        atomicExch(&ctl->in_flight, 1u);
        cu_sys_store_u32(&box->seq, s);
    }
}

__device__ __forceinline__ float ct_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t ct_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ int ct_dot16(uint4 a, uint4 w) {
    const uint32_t av[4] = { a.x, a.y, a.z, a.w }, wv[4] = { w.x, w.y, w.z, w.w };
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s += (int)(int8_t)(av[i] >> (8 * k)) * (int)(int8_t)(wv[i] >> (8 * k));
    return s;
}

__device__ void ct_fallback_job(const rad::CtBox* box, const rad::CtJob& jb, float* fb,
                                uint16_t* edn, int n_embd, unsigned char* lds) {
    const int tid = threadIdx.x, nt = blockDim.x;
    const int fc = jb.cls & 1 ? box->wq1 : box->wq0, wmax = box->wmax;
    const int nr = jb.n, top_k = box->top_k, ag = box->a_group, n_as = n_embd / ag;
    const int ash = ag == 256 ? 1 : 0, nb = n_embd / 128, nbk = fc / 128;
    int8_t* s_a = (int8_t*)lds;
    float*  s_v = (float*)lds;
    int8_t* s_q = (int8_t*)(lds + rad::kCtMaxRows * rad::kCtFbEmbd);
    float*  s_as = (float*)(s_q + rad::kCtMaxRows * rad::kCtFbFf);
    float*  s_qs = s_as + rad::kCtMaxRows * (rad::kCtFbEmbd / 128);
    for (int r = 0; r < nr; ++r) {
        const int t = box->slot[jb.row0 + r] / top_k;
        const uint4* src = (const uint4*)(box->aq + (size_t)t * n_embd);
        for (int i = tid; i < n_embd / 16; i += nt) ((uint4*)(s_a + r * rad::kCtFbEmbd))[i] = src[i];
        for (int i = tid; i < n_as; i += nt) s_as[r * (rad::kCtFbEmbd / 128) + i] = box->as[t * n_as + i];
    }
    __syncthreads();
    const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
    const uint16_t* WS = (const uint16_t*)(uintptr_t)jb.gus;
    for (int o = tid; o < 2 * fc; o += nt) {
        float acc[rad::kCtMaxRows];
#pragma unroll
        for (int r = 0; r < rad::kCtMaxRows; ++r) acc[r] = 0.f;
        for (int b = 0; b < nb; ++b) {
            int id[rad::kCtMaxRows];
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r) id[r] = 0;
            for (int c = 0; c < 8; ++c) {
                const uint4 w16 = *(const uint4*)(W + (size_t)o * n_embd + b * 128 + c * 16);
#pragma unroll
                for (int r = 0; r < rad::kCtMaxRows; ++r)
                    if (r < nr) id[r] += ct_dot16(*(const uint4*)(s_a + r * rad::kCtFbEmbd + b * 128 + c * 16), w16);
            }
            const float ws = ct_bf(WS[(size_t)o * nb + b]);
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r)
                if (r < nr) acc[r] += (float)id[r] * (s_as[r * (rad::kCtFbEmbd / 128) + (b >> ash)] * ws);
        }
        const int col = (o / fc) * wmax + (o % fc);
        for (int r = 0; r < nr; ++r)
            fb[(size_t)(jb.row0 + r) * (2 * rad::kCtFbFf) + col] = ct_bf(ct_f2bf(acc[r]));
    }
    __syncthreads();
    for (int p = tid; p < nr * nbk; p += nt) {
        const int r = p / nbk, b0 = (p % nbk) * 128;
        const float* g = fb + (size_t)(jb.row0 + r) * (2 * rad::kCtFbFf);
        float* v = s_v + r * rad::kCtFbFf + b0;
        for (int i = 0; i < 128; ++i) {
            const float gt = g[b0 + i], up = g[wmax + b0 + i];
            v[i] = ct_bf(ct_f2bf(gt / (1.0f + __expf(-gt)) * up));
        }
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) { const float x = v[j], y = v[j + h]; v[j] = x + y; v[j + h] = x - y; }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = fminf(fmaxf(v[i] * inv, -127.f), 127.f);
            s_q[r * rad::kCtFbFf + b0 + i] = (int8_t)__float2int_rn(c);
        }
        s_qs[r * (rad::kCtFbFf / 128) + b0 / 128] = sc;
    }
    __syncthreads();
    const int8_t* D = (const int8_t*)(uintptr_t)jb.dn;
    const uint16_t* DS = (const uint16_t*)(uintptr_t)jb.dns;
    for (int o = tid; o < n_embd; o += nt) {
        float acc[rad::kCtMaxRows];
#pragma unroll
        for (int r = 0; r < rad::kCtMaxRows; ++r) acc[r] = 0.f;
        for (int b = 0; b < nbk; ++b) {
            int id[rad::kCtMaxRows];
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r) id[r] = 0;
            for (int c = 0; c < 8; ++c) {
                const uint4 w16 = *(const uint4*)(D + (size_t)o * fc + b * 128 + c * 16);
#pragma unroll
                for (int r = 0; r < rad::kCtMaxRows; ++r)
                    if (r < nr) id[r] += ct_dot16(*(const uint4*)(s_q + r * rad::kCtFbFf + b * 128 + c * 16), w16);
            }
            const float ws = ct_bf(DS[(size_t)o * nbk + b]);
#pragma unroll
            for (int r = 0; r < rad::kCtMaxRows; ++r)
                if (r < nr) acc[r] += (float)id[r] * (s_qs[r * (rad::kCtFbFf / 128) + b] * ws);
        }
        for (int r = 0; r < nr; ++r) edn[(size_t)(jb.row0 + r) * n_embd + o] = ct_f2bf(acc[r]);
    }
    __syncthreads();
}

__device__ __forceinline__ float ct_e8m0(uint32_t e) {
    return __uint_as_float(e == 255u ? 0x7fc00000u : e ? (e << 23) : 0x00200000u);
}
__device__ __forceinline__ float ct_e4m3(uint8_t b) {
    const uint32_t s = (b & 0x80u) ? 0x80000000u : 0u;
    const uint32_t e = (b >> 3) & 0x0fu;
    const uint32_t m = b & 0x07u;
    if (e == 0u) return __uint_as_float(s) + (float)m * (1.0f / 512.0f) * (s ? -1.0f : 1.0f);
    if (e == 15u && m == 7u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}
__device__ __forceinline__ float ct_e2m1(uint32_t n) {
    static constexpr float lut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return lut[n & 15u];
}
__device__ __forceinline__ float ct_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}
__device__ __forceinline__ float ct_quant_dequant_e4m3(float x, float sc) {
    float c = x / sc;
    if (c > 448.f) c = 448.f;
    if (c < -448.f) c = -448.f;
    const float ac = fabsf(c);
    const float sgn = c < 0.f ? -1.f : 1.f;
    if (ac < 1.0f / 1024.0f) return 0.f;
    if (ac < 1.0f / 64.0f) {
        const float q = rintf(ac * 512.0f) * (1.0f / 512.0f);
        return sgn * q * sc;
    }
    const uint32_t bits = __float_as_uint(ac);
    const uint32_t rounded = (bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u;
    return sgn * __uint_as_float(rounded) * sc;
}

__device__ void ct_fallback_mx_job(const rad::CtBox* box, const rad::CtJob& jb, float* fb,
                                   uint16_t* edn, int n_embd) {
    const int tid = threadIdx.x, nt = blockDim.x;
    const int fc = jb.cls & 1 ? box->wq1 : box->wq0;
    const int nr = jb.n, top_k = box->top_k, ag = box->a_group, n_as = n_embd / ag;
    const bool is_mx8 = (box->kind == rad::kCtKindMxFp8Relu2);
    const float limit = box->relu2_limit;
    const int r2_round = box->relu2_round, ue8m0 = box->ue8m0;
    const uint8_t* W1 = (const uint8_t*)(uintptr_t)jb.gu;
    const uint8_t* S1 = (const uint8_t*)(uintptr_t)jb.gus;
    const int ng_in = n_embd / 32;
    const int row_bytes_1 = is_mx8 ? n_embd : (n_embd / 2);
    for (int o = tid; o < fc; o += nt) {
        const uint8_t* wrow = W1 + (size_t)o * row_bytes_1;
        const uint8_t* srow = S1 + (size_t)o * ng_in;
        for (int r = 0; r < nr; ++r) {
            const int t = box->slot[jb.row0 + r] / top_k;
            const uint8_t* arow = (const uint8_t*)(box->aq + (size_t)t * n_embd);
            const float* asrow = box->as + (size_t)t * n_as;
            float acc = 0.f;
            for (int g = 0; g < ng_in; ++g) {
                const float sw = ct_e8m0(srow[g]);
                const float sa = asrow[ag == 32 ? g : (g >> 2)];
                float blk = 0.f;
                if (is_mx8) {
                    for (int i = 0; i < 32; ++i)
                        blk += ct_e4m3(arow[g * 32 + i]) * ct_e4m3(wrow[g * 32 + i]);
                } else {
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t pk = wrow[g * 16 + i];
                        blk += ct_e4m3(arow[g * 32 + 2 * i]) * ct_e2m1(pk & 0xfu);
                        blk += ct_e4m3(arow[g * 32 + 2 * i + 1]) * ct_e2m1(pk >> 4);
                    }
                }
                acc += blk * (sw * sa);
            }
            const float v = ct_bf(ct_f2bf(acc));
            const float vp = v > 0.f ? v : 0.f;
            float t_val = limit * tanhf(vp / limit);
            if (r2_round) t_val = ct_bf(ct_f2bf(t_val));
            fb[(size_t)(jb.row0 + r) * rad::kCtMaxFf + o] = t_val * t_val;
        }
    }
    __syncthreads();
    const int ng_ff = fc / 32;
    for (int p = tid; p < nr * ng_ff; p += nt) {
        const int r = p / ng_ff, g = p % ng_ff;
        float* v = fb + (size_t)(jb.row0 + r) * rad::kCtMaxFf + g * 32;
        float am = 0.f;
        for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(v[i]));
        const float raw_sc = am > 0.f ? am * (1.0f / 448.0f) : 1.0f;
        const float sc = (ue8m0 && am > 0.f) ? ct_ue8m0_ceil(raw_sc) : raw_sc;
        for (int i = 0; i < 32; ++i) v[i] = ct_quant_dequant_e4m3(v[i], sc);
    }
    __syncthreads();
    const uint8_t* W2 = (const uint8_t*)(uintptr_t)jb.dn;
    const uint8_t* S2 = (const uint8_t*)(uintptr_t)jb.dns;
    const int row_bytes_2 = is_mx8 ? fc : (fc / 2);
    for (int o = tid; o < n_embd; o += nt) {
        const uint8_t* wrow = W2 + (size_t)o * row_bytes_2;
        const uint8_t* srow = S2 + (size_t)o * ng_ff;
        for (int r = 0; r < nr; ++r) {
            const float* vrow = fb + (size_t)(jb.row0 + r) * rad::kCtMaxFf;
            float acc = 0.f;
            for (int g = 0; g < ng_ff; ++g) {
                const float sw = ct_e8m0(srow[g]);
                float blk = 0.f;
                if (is_mx8) {
                    for (int i = 0; i < 32; ++i) blk += vrow[g * 32 + i] * ct_e4m3(wrow[g * 32 + i]);
                } else {
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t pk = wrow[g * 16 + i];
                        blk += vrow[g * 32 + 2 * i] * ct_e2m1(pk & 0xfu);
                        blk += vrow[g * 32 + 2 * i + 1] * ct_e2m1(pk >> 4);
                    }
                }
                acc += blk * sw;
            }
            edn[(size_t)(jb.row0 + r) * n_embd + o] = ct_f2bf(acc);
        }
    }
    __syncthreads();
}

constexpr int kFbLds = rad::kCtMaxRows * rad::kCtFbEmbd + rad::kCtMaxRows * rad::kCtFbFf +
                       4 * rad::kCtMaxRows * (rad::kCtFbEmbd / 128 + rad::kCtFbFf / 128);

__global__ __launch_bounds__(kMergeThreads) void ct_merge_cu(rad::CtCtl* ctl, const uint32_t* done,
                                                             const uint16_t* plane, uint16_t* edn,
                                                             int n_embd, int check,
                                                             rad::CtStats* host_st,
                                                             const rad::CtBox* box, float* fb,
                                                             unsigned long long limit,
                                                             int max_timeouts) {
    const int n = ctl->n_list;
    if (n <= 0) return;
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    __shared__ double s_d2[kMergeThreads / 32], s_r2[kMergeThreads / 32], s_mx[kMergeThreads / 32];
    extern __shared__ unsigned char s_lds[];
    if (threadIdx.x == 0) {
        int ok = 1;
        if (blockIdx.x == 0) {
            const uint64_t t0 = cu_wall_clock_ns();
            uint64_t t1 = t0;
            while (cu_sys_load_u32(done) != want) {
                t1 = cu_wall_clock_ns();
                if (t1 - t0 > limit) { ok = 0; break; }
            }
            if (ok) {
                atomicExch(&ctl->in_flight, 0u);
            } else {
                const unsigned long long t = ++ctl->st.timeouts;
                cu_sys_store_u32((uint32_t*)&host_st->err_layer, (uint32_t)ctl->layer);
                cu_sys_store_u32(&host_st->fallback_jobs, (uint32_t)box->n_jobs);
                cu_sys_store_u64((uint64_t*)&host_st->wait_ticks, (uint64_t)(t1 - t0));
                cu_sys_store_u64((uint64_t*)&host_st->timeouts, (uint64_t)t);
                if (t >= (unsigned long long)max_timeouts) {
                    atomicExch(&ctl->dead, 1u);
                    cu_sys_store_u32(&host_st->dead, 1u);
                }
            }
            atomicExch(&ctl->verdict_ok, (uint32_t)ok);
            __threadfence();
            atomicExch(&ctl->verdict_seq, want);
        } else {
            while (atomicAdd(&ctl->verdict_seq, 0u) != want) {}
            __threadfence();
            ok = (int)atomicAdd(&ctl->verdict_ok, 0u);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    const int w64 = n_embd / 4;
    if (!s_ok) {
        if (check) return;
        const int nj = box->n_jobs;
        for (int j = blockIdx.x; j < nj; j += gridDim.x) {
            const rad::CtJob jb = box->jobs[j];
            if (box->kind == rad::kCtKindI8)
                ct_fallback_job(box, jb, fb, edn, n_embd, s_lds);
            else
                ct_fallback_mx_job(box, jb, fb, edn, n_embd);
        }
        return;
    }
    if (!check) {
        for (int r = blockIdx.x; r < n; r += gridDim.x) {
            const int row = ctl->list[r];
            const uint64_t* src = (const uint64_t*)(plane + (size_t)row * n_embd);
            uint64_t* dst = (uint64_t*)(edn + (size_t)row * n_embd);
            for (int w = threadIdx.x; w < w64; w += blockDim.x)
                dst[w] = ((const volatile uint64_t*)src)[w];
        }
        return;
    }
    double d2 = 0, r2 = 0, mx = 0;
    for (int r = 0; r < n; ++r) {
        const int row = ctl->list[r];
        const uint16_t* src = plane + (size_t)row * n_embd;
        const uint16_t* ref = edn + (size_t)row * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const uint16_t a = ((const volatile uint16_t*)src)[i];
            const float fa = __uint_as_float((uint32_t)a << 16);
            const float fb2 = __uint_as_float((uint32_t)ref[i] << 16);
            const double d = (double)fa - (double)fb2;
            d2 += d * d;
            r2 += (double)fb2 * fb2;
            if (fabs(d) > mx) mx = fabs(d);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        d2 += __shfl_down_sync(0xffffffffu, d2, o);
        r2 += __shfl_down_sync(0xffffffffu, r2, o);
        mx = fmax(mx, __shfl_down_sync(0xffffffffu, mx, o));
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (lane == 0) { s_d2[wave] = d2; s_r2[wave] = r2; s_mx[wave] = mx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x / 32); ++w) {
            d2 += s_d2[w]; r2 += s_r2[w]; mx = fmax(mx, s_mx[w]);
        }
        rad::CtStats& st = ctl->st;
        st.sum_d2 += d2;
        st.sum_r2 += r2;
        if (mx > st.max_abs) st.max_abs = mx;
        st.checked_rows += (unsigned long long)n;
        cu_sys_store_f64(&host_st->sum_d2, st.sum_d2);
        cu_sys_store_f64(&host_st->sum_r2, st.sum_r2);
        cu_sys_store_f64(&host_st->max_abs, st.max_abs);
        cu_sys_store_u64((uint64_t*)&host_st->checked_rows, (uint64_t)st.checked_rows);
    }
}

}  // namespace

extern "C" int rad_ct_wall_clock_khz(int /*device*/) {
    /* PTX %globaltimer ticks at 1 GHz (1,000,000 kHz) across all NVIDIA architectures. */
    return 1000000;
}

extern "C" int rad_ct_post_launch(int32_t* eoff, int32_t* sorted, int32_t* inv, int T, int ne,
                                  void* const* map, const int8_t* aq,
                                  const float* as, int rows, int n_embd, int n_as, int top_k,
                                  int cap, int check, rad::CtBox* box, const uint32_t* done,
                                  rad::CtCtl* ctl, int layer, int wq0, int wq1, int wmax,
                                  int kind, float relu2_limit, int relu2_round, int ue8m0,
                                  void* stream) {
    if (ne > kPostThreads || T > rad::kCtMaxSlots || rows > rad::kCtMaxRows ||
        n_embd > rad::kCtMaxEmbd || n_embd % 16)
        return -1;
    ct_post_cu<<<dim3(1), dim3(kPostThreads), 0, (cudaStream_t)stream>>>(
        eoff, sorted, inv, T, ne, map, aq, as, rows, n_embd, n_as, top_k, cap, check, box,
        done, ctl, layer, wq0, wq1, wmax, kind, relu2_limit, relu2_round, ue8m0);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int rad_ct_merge_launch(rad::CtCtl* ctl, const uint32_t* done, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, int check, rad::CtStats* host_st,
                                   const rad::CtBox* box, float* fb, unsigned long long limit,
                                   int max_timeouts, void* stream) {
    if (n_embd % 4 || n_embd > rad::kCtMaxEmbd) return -1;
    const size_t smem = (size_t)kFbLds;
    if (smem > 48u * 1024u) {
        (void)cudaFuncSetAttribute(ct_merge_cu, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    }
    ct_merge_cu<<<dim3(check ? 1 : kMergeBlocks), dim3(kMergeThreads), smem, (cudaStream_t)stream>>>(
        ctl, done, plane, edn, n_embd, check, host_st, box, fb, limit, max_timeouts);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
