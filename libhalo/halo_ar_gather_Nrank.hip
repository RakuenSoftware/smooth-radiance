#include "halo.h"
#include "halo_ar_wide.h"
#include "halo_chain.h"
#define RAD_AR_PFX     halo
#define RAD_AR_UPFX    HALO
#define RAD_AR_PEERS_T HaloArWidePeers
#include "../kernelcommon/rad_gpu_ar_gather_Nrank.h"

void halo_ar_gather_6rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                          long peer_scratch3, long peer_scratch4,
                          long peer_flags0, long peer_flags1, long peer_flags2,
                          long peer_flags3, long peer_flags4, long my_scratch,
                          long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,
                          long n_elem, long dtype, long rank, long row_elems, long stream,
                          long nblocks, long nthreads, long drain, long acq, long pub, long dpitch,
                          long spitch) {
  const long ps[5] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3, peer_scratch4};
  const long pf[5] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3, peer_flags4};
  /* No link gate at six ranks: the row answers 1, the engine releases by barrier. */
  ar_gather_wide_launch<6>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                           dtype, rank, row_elems, stream, nblocks, nthreads, drain, acq, pub,
                           0L, 0L, dpitch, spitch);
}
