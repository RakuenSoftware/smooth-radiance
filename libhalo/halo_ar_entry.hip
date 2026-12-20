/* halo_ar_entry.hip -- libhalo all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "halo_args.h"
#include "halo.h"
#include "halo_ar_shards.h"
#include "halo_ar_links.h"

#define RAD_AR_PFX      halo
#define RAD_AR_UPFX     HALO
#define RAD_AR_TAG      "halo"
#define RAD_AR_LINK_T   HaloArLink
#define RAD_AR_AR8SET_T HaloAr8Settings
#define RAD_AR_CFG_T      HaloArCfg
#define RAD_AR_EXTENDED   0
#define RAD_AR_2RANK_FAST 1

#include "rad_ar_entry.h"

extern "C" int halo_rad_ar_wres_write(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* u  = halo_opt(a, 0);
    const RadTensor* u2 = halo_opt(a, 1);
    const RadTensor* wl = halo_opt(a, 2);
    const RadTensor* rl = halo_opt(a, 3);
    const RadTensor* st = halo_opt(a, 4);
    if (!u || !wl || !rl || !st || !u->data || !wl->data || !rl->data || !st->data)
        return RAD_E_INVAL;
    if (u2 && !u2->data) u2 = nullptr;
    if (u->dtype != RAD_BF16 || st->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if ((wl->dtype != RAD_F32 && wl->dtype != RAD_BF16) ||
        (rl->dtype != RAD_F32 && rl->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    const long long n = halo_geti_or(a, "n", 0), ns = halo_geti_or(a, "streams", 0);
    const double mf = halo_getf(a, "max_forget", -1.0);
    if (n <= 0 || (n & 7) || ns < 1 || ns > 8 || !(mf >= 0.0 && mf <= 1.0)) return RAD_E_SHAPE;
    if (halo_numel(wl) < ns || halo_numel(rl) < ns) return RAD_E_SHAPE;
    const long wst = wl->rank >= 1 && wl->stride[wl->rank - 1] > 0 ? (long)wl->stride[wl->rank - 1] : 1;
    const long rst = rl->rank >= 1 && rl->stride[rl->rank - 1] > 0 ? (long)rl->stride[rl->rank - 1] : 1;
    long long M = 0, urows = 0, u2rows = 0;
    const long long sld = halo_rows_pitch(st, ns * n, &M);
    const long long uld = halo_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? halo_rows_pitch(u2, n, &u2rows) : n;
    if (sld < 0 || uld < 0 || u2ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || urows < M || (u2 && u2rows < M)) return RAD_E_SHAPE;
    if (uld != n || u2ld != n || (sld & 7)) return RAD_E_STRIDE;
    if (((uintptr_t)u->data & 15u) || ((uintptr_t)st->data & 15u) ||
        (u2 && ((uintptr_t)u2->data & 15u)))
        return RAD_E_ALIGN;
    const long words16 = (long)(M * n * 2 / 16);
    if (words16 > in->slot16) return RAD_E_SCRATCH;

    HaloArCfg cfgv;
    halo_cfg_ar(a, &cfgv);
    const long chain = (long)halo_geti_or(a, "chain", 0);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    RAD_AR_TRY("ar_wres_write",
        halo_ar_wres_write(in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags,
                           in->my_seq, in->slot16, halo_addr(u), u2 ? halo_addr(u2) : 0L,
                           halo_addr(wl), halo_addr(rl), halo_addr(st), (long)M, (long)n, (long)ns,
                           (long)sld, wl->dtype == RAD_BF16 ? 1L : 0L, wst,
                           rl->dtype == RAD_BF16 ? 1L : 0L, rst, mf, (long)(uintptr_t)s, nblocks,
                           cfgv.nthreads, cfgv.drain, cfgv.acq,
                           early, early ? in->gate_ctr : 0L, in->host ? 1L : 0L, chain));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ------------------------------------------------------------------ six ranks (TP6 parity) */
extern "C" int halo_rad_ar_gather_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = nullptr;
    ArCall c;
    long long row = 0, dpitch = 0, spitch = 0;
    int rc = ar_gather_wide_setup(a, 6, &in, &c, &row, &dpitch, &spitch);
    if (rc != RAD_OK) return rc;
    RAD_AR_TRY("ar_gather_6rank",
        halo_ar_gather_6rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                             in->peer_scratch[3], in->peer_scratch[4],
                             in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                             in->peer_flags[3], in->peer_flags[4],
                             in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                             c.inp, c.out, c.numel, in->dtype, in->rank, (long)row,
                             (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq, c.pub,
                             (long)dpitch, (long)spitch));
    return RAD_OK;
}

extern "C" int halo_rad_ar_oneshot_6rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 0);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 6) return RAD_E_SHAPE;
    const ArInst* in = c.in;
    RAD_AR_TRY("ar_oneshot_6rank_exact",
        halo_ar_oneshot_6rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                    in->peer_scratch[3], in->peer_scratch[4],
                                    in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                    in->peer_flags[3], in->peer_flags[4],
                                    in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                    c.inp, c.out, c.numel, in->dtype, in->rank,
                                    (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                    c.pub));
    return RAD_OK;
}

extern "C" int halo_rad_ar_twoshot_6rank_exact(const RadArgs* a, RadStream s) {
    ArCall c;
    int rc = ar_setup(a, &c, 1);
    if (rc != RAD_OK) return rc;
    if (c.in->world != 6) return RAD_E_SHAPE;
    if (c.numel > HALO_AR_TWOSHOT_WIDE_MAX_ELEMS) return RAD_E_SHAPE;
    const long words16 = c.numel * c.in->esize / 16;
    if (words16 < c.in->world) return RAD_E_SHAPE;
    const long sh_max = (words16 + c.in->world - 1) / c.in->world;
    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;
    const ArInst* in = c.in;
    RAD_AR_TRY("ar_twoshot_6rank_exact",
        halo_ar_twoshot_6rank_exact(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                                    in->peer_scratch[3], in->peer_scratch[4],
                                    in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                                    in->peer_flags[3], in->peer_flags[4],
                                    in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                                    c.inp, c.out, c.numel, in->dtype, in->rank,
                                    (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,
                                    c.pub));
    return RAD_OK;
}

extern "C" int halo_rad_ar_hc_write_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 6) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    HcWriteArgs w;
    const int arc = ar_hc_write_args(a, in, &w);
    if (arc != RAD_OK) return arc;
    if (w.wire != 0) return RAD_E_UNSUPPORTED;

    HaloArCfg cfgv;
    halo_cfg_ar(a, &cfgv);
    const long words16 = (long)(w.M * w.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    RAD_AR_TRY("ar_hc_write_6rank",
        halo_ar_hc_write_6rank(in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
                               in->peer_scratch[3], in->peer_scratch[4],
                               in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
                               in->peer_flags[3], in->peer_flags[4],
                               in->my_scratch, in->my_flags, in->my_seq, in->slot16,
                               halo_addr(w.y), halo_addr(w.inj), halo_addr(w.h),
                               (long)w.M, (long)w.n, (long)w.hc, (long)w.irow, (long)w.hrow,
                               (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads,
                               cfgv.drain, cfgv.acq, cfgv.pub, early,
                               early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int halo_rad_ar_gather_hc_write_6rank(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 6) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    GatherHcWriteArgs g;
    const int arc = ar_gather_hc_write_args(a, in, &g);
    if (arc != RAD_OK) return arc;
    if (g.wire != 0) return RAD_E_UNSUPPORTED;

    HaloArCfg cfgv;
    halo_cfg_ar(a, &cfgv);
    const long words16 = (long)(g.M * g.n * 2 / 16);
    int nblocks = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
    if (nblocks > in->max_blocks) nblocks = in->max_blocks;
    const long gate = link_gate(a), early = in->host ? 0L : gate;

    RAD_AR_TRY("ar_gather_hc_write_6rank",
        halo_ar_gather_hc_write_6rank(
            in->peer_scratch[0], in->peer_scratch[1], in->peer_scratch[2],
            in->peer_scratch[3], in->peer_scratch[4],
            in->peer_flags[0], in->peer_flags[1], in->peer_flags[2],
            in->peer_flags[3], in->peer_flags[4],
            in->my_scratch, in->my_flags, in->my_seq, in->slot16,
            halo_addr(g.y), halo_addr(g.inj), halo_addr(g.h), (long)g.M, (long)g.n, (long)g.hc,
            (long)g.irow, (long)g.hrow, halo_addr(g.ye), halo_addr(g.ew), halo_addr(g.so),
            g.sh ? halo_addr(g.sh) : 0L, g.sh ? halo_addr(g.sg) : 0L, (long)g.ye_ld,
            (long)g.ew_ld, (long)g.sh_ld, (long)g.sg_ld, (long)g.top_k, (long)g.sig,
            (long)in->rank, (long)(uintptr_t)s, nblocks, cfgv.nthreads, cfgv.drain, cfgv.acq,
            cfgv.pub, g.has_inv ? (long)(uintptr_t)a->scratch : 0L, early,
            early ? in->gate_ctr : 0L));
    return early ? RAD_LINK_ENDED : RAD_OK;
}

/* ------------------------------------------------ fused gather + ar + rmsnorm + had + quant_i8g */
enum {
    HAGQ_YE = 0, HAGQ_EW, HAGQ_SORTED, HAGQ_W, HAGQ_Q, HAGQ_SCALE, HAGQ_OUTBF16, HAGQ_XOUT
};

extern "C" int64_t halo_rad_ar_gather_rmsnorm_had_quant_i8g_scratch(const RadArgs* a) {
    if (!a) return 0;
    if (pgeti_hi(a->p, a->n_p, "wire", 0) != 0) return 0;
    const long long M = pgeti_hi(a->p, a->n_p, "M", 0);
    const long long n = pgeti_hi(a->p, a->n_p, "n", 0);
    const long long k = pgeti_hi(a->p, a->n_p, "top_k", 0);
    const long long inv_given = pgeti_hi(a->p, a->n_p, "inv_given", 0);
    if (M <= 0 || n <= 0 || k <= 0) return 0;
    const int64_t inv_bytes = inv_given ? 0 : (int64_t)align16((long)(M * k * (long long)sizeof(int)));
    const int64_t ring_bytes = (M > 64) ? (int64_t)align16((long)(M * n * 2)) : 0;
    return inv_bytes + ring_bytes;
}

extern "C" int halo_rad_ar_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;

    const RadTensor* ye = halo_opt(a, HAGQ_YE);
    const RadTensor* ew = halo_opt(a, HAGQ_EW);
    const RadTensor* so = halo_opt(a, HAGQ_SORTED);
    const RadTensor* w  = halo_opt(a, HAGQ_W);
    const RadTensor* q  = halo_opt(a, HAGQ_Q);
    const RadTensor* sc = halo_opt(a, HAGQ_SCALE);
    const RadTensor* ob = halo_opt(a, HAGQ_OUTBF16);
    const RadTensor* xo = halo_opt(a, HAGQ_XOUT);
    if (!ye || !ew || !so || !w || !q || !sc) return RAD_E_INVAL;
    if (ye->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32 ||
        so->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (ew->dtype != RAD_F32 && ew->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ob && ob->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (xo && xo->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!halo_contig(w) || !halo_contig(so)) return RAD_E_STRIDE;

    if (q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (ob && ob->rank != 2) return RAD_E_SHAPE;
    if (xo && xo->rank != 2) return RAD_E_SHAPE;
    const long long M = q->shape[0], K = q->shape[1];
    if (M < 1 || K < 1 || M * K > in->max_numel || (K % 8)) return RAD_E_SHAPE;
    if (halo_geti_or(a, "n", K) != K) return RAD_E_SHAPE;
    if (halo_geti_or(a, "world_size", in->world) != in->world) return RAD_E_SHAPE;
    if (const char* dt = halo_gets(a, "dtype"))
        if (std::strcmp(dt, "bf16") != 0) return RAD_E_DTYPE;
    if (halo_geti_or(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;

    const long long top_k = halo_geti_or(a, "top_k", 0);
    if (top_k < 1 || top_k > 64) return RAD_E_SHAPE;
    const long long g0 = halo_quant_act_fp8_group();
    const long long grp = halo_geti_or(a, "group", g0);
    if ((grp != g0 && grp != HALO_I8_GROUP_WIDE) || (K % grp)) return RAD_E_SHAPE;
    const long long nkb = K / grp;
    if (halo_numel(w) != K) return RAD_E_SHAPE;
    if (sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (ob && (ob->shape[0] != M || ob->shape[1] != K)) return RAD_E_SHAPE;
    if (xo && (xo->shape[0] != M || xo->shape[1] != K)) return RAD_E_SHAPE;

    const long long T = M * top_k;
    long long Te = 0, Mw = 0;
    const long long ye_ld = halo_rows_pitch(ye, K, &Te);
    const long long ew_ld = halo_rows_pitch(ew, top_k, &Mw);
    if (ye_ld < 0 || ew_ld < 0 || Te < T || Mw < M) return RAD_E_STRIDE;
    if ((ye_ld % 8) || !halo_aligned(ye->data, 16)) return RAD_E_ALIGN;
    if (halo_numel(so) < T) return RAD_E_SHAPE;

    const long long qp = halo_row_pitch(q), sp = halo_row_pitch(sc);
    const long long yp = ob ? halo_row_pitch(ob) : 0;
    const long long xp = xo ? halo_row_pitch(xo) : 0;
    if (qp < 0 || sp < 0 || yp < 0 || xp < 0) return RAD_E_STRIDE;
    if (xo && ((xp % 8) || !halo_aligned(xo->data, 16))) return RAD_E_ALIGN;

    const float eps  = (float)halo_getf(a, "eps", 1e-6);
    const float wadd = (float)halo_getf(a, "wadd", 0.0);
    const int w_f32  = (w->dtype == RAD_F32) ? 1 : 0;
    const int ew_f32 = (ew->dtype == RAD_F32) ? 1 : 0;
    const int inv_given = halo_geti_or(a, "inv_given", 0) != 0 ? 1 : 0;
    const int chain = halo_geti_or(a, "chain", 0) != 0 ? 1 : 0;

    const long wcap = ar_window_elems(in);
    if (wcap <= 0) return RAD_E_SHAPE;
    long rows_w = (long)M;
    if (M * K > wcap) { rows_w = wcap / (long)K; if (rows_w < 1) return RAD_E_SHAPE; }

    const long long inv_bytes = inv_given ? 0 : (long long)align16((long)(T * (long long)sizeof(int)));
    const long inv_scratch = (!inv_given && a->scratch && a->scratch_bytes >= inv_bytes)
                                 ? (long)(uintptr_t)a->scratch
                                 : 0L;
    long ring_scratch = (a->scratch && a->scratch_bytes > inv_bytes)
                            ? ((long)(uintptr_t)a->scratch + (long)inv_bytes)
                            : 0L;
    long ring_bytes = ring_scratch ? (long)(a->scratch_bytes - inv_bytes) : 0L;
    if (ring_scratch && !halo_aligned((const void*)ring_scratch, 16)) {
        ring_scratch = 0L;
        ring_bytes = 0L;
    }

    int win_inv_given = inv_given;
    long win_so_base = halo_addr(so);
    if (rows_w < M && !inv_given) {
        if (!inv_scratch) return RAD_E_SCRATCH;
        if (halo_ar_gather_inv(inv_scratch, halo_addr(so), (long)T, (long)(uintptr_t)s) != 0)
            return RAD_E_DEVICE;
        win_inv_given = 1;
        win_so_base = inv_scratch;
    }

    HaloArCfg cfgv;
    halo_cfg_ar(a, &cfgv);
    const long gate = link_gate(a), early = in->host ? 0L : gate;
    const long ew_esize = ew_f32 ? 4L : 2L;
    const int overlap = halo_geti_or(a, "overlap", 0) != 0 ? 1 : 0;

    for (long r0 = 0; r0 < M; r0 += rows_w) {
        const long long mm = M - r0 < rows_w ? M - r0 : rows_w;
        const long words16 = (long)(mm * K * 2 / 16);
        int nbw = cfgv.nblocks > 0 ? cfgv.nblocks : nb_for(words16, in->nb_cap);
        if (nbw > (int)mm) nbw = (int)mm;
        if (overlap && cfgv.nblocks <= 0 && mm > 64 && nbw > 8) nbw = 8;
        if (nbw > in->max_blocks) nbw = in->max_blocks;
        if (nbw < 1) nbw = 1;
        const long ew_gate = (r0 + mm < M) ? 0L : early;
        const long so_ptr = win_inv_given ? (win_so_base + r0 * (long)top_k * 4L) : win_so_base;
        const int e = halo_ar_gather_rmsnorm_had_quant_i8g(
            in->peer_scratch[0], in->my_scratch, in->peer_flags[0], in->my_flags, in->my_seq,
            in->slot16, halo_addr(ye), halo_addr(ew) + r0 * (long)ew_ld * ew_esize, so_ptr,
            halo_addr(w), halo_addr(q) + r0 * (long)qp, halo_addr(sc) + r0 * (long)sp * 4L,
            ob ? halo_addr(ob) + r0 * (long)yp * 2L : 0L,
            xo ? halo_addr(xo) + r0 * (long)xp * 2L : 0L,
            (int)mm, (int)K, (int)top_k, eps, wadd, w_f32, ew_f32, win_inv_given,
            (int)ye_ld, (int)ew_ld, (int)yp, (int)xp, (int)qp, (int)sp,
            (long)(uintptr_t)s, nbw, 0, cfgv.drain, cfgv.acq,
            win_inv_given ? 0L : inv_scratch, ring_scratch, ring_bytes,
            (int)grp, (rows_w < M) ? 0 : chain, ew_gate, ew_gate ? in->gate_ctr : 0L);
        if (e != 0) return RAD_E_SHAPE;
    }
    return early ? RAD_LINK_ENDED : RAD_OK;
}
