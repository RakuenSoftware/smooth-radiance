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
