// SPDX-License-Identifier: Apache-2.0
/* cu_nccl.h -- Optional zero-link-dependency dynamic dlopen("libnccl.so.2") wrapper for libcuda.
 *
 * Used strictly as an opt-in / large-message accelerator for non-graph-captured all_gather (raw
 * bytes, always bit-identical) and non-exact (exact=0) huge all_reduce when libnccl.so.2 is
 * installed on the host. When absent or disabled, every collective runs natively on
 * cu_collectives.cu's P2P / pinned host-mailbox kernels with zero dependency on NCCL.
 */
#ifndef CU_NCCL_H
#define CU_NCCL_H

#include <cuda_runtime.h>
#include <cstddef>

struct CuNcclComm;

/* Returns true if libnccl.so.2 is loadable and not disabled by RADIANCE_CUDA_NCCL=0. */
bool cu_nccl_available(void);

/* Returns true if RADIANCE_CUDA_NCCL=1 explicitly enables NCCL for non-exact all_reduce too. */
bool cu_nccl_ar_enabled(void);

/* Initialize a communicator for (tp_group, rank, world, dev). All ranks in tp_group must enter
 * together; returns nullptr if NCCL is unavailable or initialization fails (caller falls back to
 * native P2P/host-mailbox kernels). */
CuNcclComm* cu_nccl_comm_acquire(long long tp_group, int rank, int world, int dev);
void        cu_nccl_comm_release(CuNcclComm* comm);
void        cu_nccl_shutdown(void);

/* Returns 0 on success, -1 if unavailable/capturing/failed (caller falls back natively). */
int cu_nccl_all_gather_bytes(CuNcclComm* comm, const void* sendbuf, void* recvbuf,
                             size_t send_bytes, cudaStream_t stream);

/* dtype: 0=bf16, 1=f16, 2=f32. */
int cu_nccl_all_reduce_sum(CuNcclComm* comm, const void* sendbuf, void* recvbuf,
                           size_t numel, int dtype, cudaStream_t stream);

#endif /* CU_NCCL_H */
