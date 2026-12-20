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
