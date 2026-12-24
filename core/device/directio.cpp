/* directio.cpp -- see directio.h for why the page cache is not wanted here. */
#include "directio.h"
#include "../rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#endif

namespace rad {
namespace {

/* Bounce buffer size; allocated on first misaligned use only. */
constexpr int64_t kBounceBytes = 1 << 20;
/* Large aligned O_DIRECT reads are split into async 1 MiB io_uring pieces (512-entry ring,
 * depth up to 128) so NVMe multi-queue bandwidth is saturated without extra threads. */
constexpr int64_t kAsyncPieceBytes = 1 << 20;
constexpr int     kAsyncMaxBatch   = 128;

inline void record_dio_bytes(int64_t bytes) {
    if (bytes <= 0) return;
    dio_progress.fetch_add((uint64_t)bytes, std::memory_order_relaxed);
    const int o = rad::engine_owner();
    if (o > 0)
        dio_progress_owner[(unsigned)o % kDioOwnerSlots].fetch_add((uint64_t)bytes,
                                                                   std::memory_order_relaxed);
}

#if defined(__linux__)
/* Minimal thread-local raw Linux io_uring ring (zero liburing dependency). Falls back cleanly
 * to synchronous pread when io_uring is blocked by seccomp or kernel policy. */
struct DioRing {
    int            fd        = -1;
    bool           tried     = false;
    bool           sqpoll    = false;
    unsigned       entries   = 0;
    void*          sq_mmap   = nullptr;
    size_t         sq_bytes  = 0;
    void*          cq_mmap   = nullptr;
    size_t         cq_bytes  = 0;
    io_uring_sqe*  sqes      = nullptr;
    size_t         sqe_bytes = 0;
    unsigned*      sq_tail   = nullptr;
    unsigned*      sq_mask   = nullptr;
    unsigned*      sq_flags  = nullptr;
    unsigned*      sq_array  = nullptr;
    unsigned*      cq_head   = nullptr;
    unsigned*      cq_tail   = nullptr;
    unsigned*      cq_mask   = nullptr;
    io_uring_cqe*  cqes      = nullptr;

    ~DioRing() { teardown(); }

    void teardown() {
        if (sqes && sqes != MAP_FAILED) ::munmap(sqes, sqe_bytes);
        if (cq_mmap && cq_mmap != MAP_FAILED && cq_mmap != sq_mmap) ::munmap(cq_mmap, cq_bytes);
        if (sq_mmap && sq_mmap != MAP_FAILED) ::munmap(sq_mmap, sq_bytes);
        if (fd >= 0) ::close(fd);
        fd = -1;
        sqpoll = false;
        sq_mmap = cq_mmap = nullptr;
        sqes = nullptr;
    }

    bool ready() {
        if (fd >= 0) return true;
        if (tried) return false;
        tried = true;
        io_uring_params p{};
        long rfd = -1;
        /* Privileged smoothLLM OS fast path: try SQPOLL (2 ms idle) for zero-syscall NVMe
         * submission, falling back cleanly to 512-entry SINGLE_ISSUER|COOP_TASKRUN or plain ring. */
        const char* sqp_env = std::getenv("RADIANCE_IO_URING_SQPOLL");
        const bool try_sqp = (!sqp_env || sqp_env[0] != '0');
#if defined(IORING_SETUP_SQPOLL)
        if (try_sqp) {
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 2;
            rfd = ::syscall(__NR_io_uring_setup, 512u, &p);
            if (rfd >= 0) sqpoll = true;
        }
#endif
        if (rfd < 0) {
            p = io_uring_params{};
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_COOP_TASKRUN)
            p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
            rfd = ::syscall(__NR_io_uring_setup, 512u, &p);
#endif
            if (rfd < 0) {
                p = io_uring_params{};
                rfd = ::syscall(__NR_io_uring_setup, 512u, &p);
            }
        }
        if (rfd < 0) return false;
        fd = (int)rfd;
        entries = p.sq_entries;
        sq_bytes = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_bytes = p.cq_off.cqes  + p.cq_entries * sizeof(io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_bytes > sq_bytes) sq_bytes = cq_bytes;
            cq_bytes = sq_bytes;
        }
        sq_mmap = ::mmap(nullptr, sq_bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_mmap == MAP_FAILED) { teardown(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_mmap = sq_mmap;
        } else {
            cq_mmap = ::mmap(nullptr, cq_bytes, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cq_mmap == MAP_FAILED) { teardown(); return false; }
        }
        sqe_bytes = p.sq_entries * sizeof(io_uring_sqe);
        sqes = static_cast<io_uring_sqe*>(
            ::mmap(nullptr, sqe_bytes, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { teardown(); return false; }

        auto* sb = static_cast<uint8_t*>(sq_mmap);
        auto* cb = static_cast<uint8_t*>(cq_mmap);
        sq_tail  = reinterpret_cast<unsigned*>(sb + p.sq_off.tail);
        sq_mask  = reinterpret_cast<unsigned*>(sb + p.sq_off.ring_mask);
        sq_flags = reinterpret_cast<unsigned*>(sb + p.sq_off.flags);
        sq_array = reinterpret_cast<unsigned*>(sb + p.sq_off.array);
        cq_head  = reinterpret_cast<unsigned*>(cb + p.cq_off.head);
        cq_tail  = reinterpret_cast<unsigned*>(cb + p.cq_off.tail);
        cq_mask  = reinterpret_cast<unsigned*>(cb + p.cq_off.ring_mask);
        cqes     = reinterpret_cast<io_uring_cqe*>(cb + p.cq_off.cqes);
        return true;
    }

    /* Submit `n` (<= kAsyncMaxBatch) exact reads and wait for all completions.
     * Returns RAD_OK, RAD_E_IO, or RAD_E_UNSUPPORTED if the ring is unavailable. */
    int read_exact_batch(int file_fd, const DirectRead* ops, int n) {
        if (n <= 0) return RAD_OK;
        if (!ready()) return RAD_E_UNSUPPORTED;

        int64_t done[kAsyncMaxBatch];
        for (int i = 0; i < n; ++i) done[i] = 0;

        int remaining = n;
        while (remaining > 0) {
            unsigned tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
            unsigned queued = 0;
            for (int i = 0; i < n; ++i) {
                if (done[i] >= ops[i].bytes) continue;
                const unsigned idx = tail & *sq_mask;
                io_uring_sqe* s = &sqes[idx];
                std::memset(s, 0, sizeof *s);
                s->opcode    = IORING_OP_READ;
                s->fd        = file_fd;
                s->off       = (uint64_t)(ops[i].off + done[i]);
                s->addr      = (uint64_t)(uintptr_t)((uint8_t*)ops[i].dst + done[i]);
                s->len       = (unsigned)std::min<int64_t>(ops[i].bytes - done[i], 0x7ffff000LL);
                s->user_data = (uint64_t)i;
                sq_array[idx] = idx;
                ++tail;
                ++queued;
            }
            if (queued == 0) break;
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

            unsigned to_submit = sqpoll ? 0u : queued;
            unsigned got = 0;
            int err = RAD_OK;
            while (got < queued) {
                unsigned eflags = IORING_ENTER_GETEVENTS;
#if defined(IORING_SQ_NEED_WAKEUP) && defined(IORING_ENTER_SQ_WAKEUP)
                if (sqpoll && (__atomic_load_n(sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP))
                    eflags |= IORING_ENTER_SQ_WAKEUP;
#endif
                const long rc = ::syscall(__NR_io_uring_enter, fd, to_submit,
                                          queued - got, eflags,
                                          nullptr, (size_t)0);
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    return RAD_E_IO;
                }
                if (rc > 0)
                    to_submit -= (unsigned)rc < to_submit ? (unsigned)rc : to_submit;

                unsigned h = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
                const unsigned tl = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                for (; h != tl; ++h) {
                    const io_uring_cqe& c = cqes[h & *cq_mask];
                    const int i = (int)c.user_data;
                    ++got;
                    if (c.res <= 0) {
                        err = RAD_E_IO;
                    } else {
                        done[i] += c.res;
                        record_dio_bytes(c.res);
                        if (done[i] >= ops[i].bytes) --remaining;
                    }
                }
                __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
            }
            if (err != RAD_OK) return err;
        }
        return RAD_OK;
    }
};

inline DioRing& dio_ring() {
    static thread_local DioRing r;
    return r;
}
#endif

int64_t align_down(int64_t v, int64_t a) { return v / a * a; }

/* Reads up to `bytes`, stopping at end of file. Returns the byte count, or a negative error. */
int64_t pread_some(int fd, void* dst, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        ssize_t r = ::pread(fd, (uint8_t*)dst + done, (size_t)(bytes - done), (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return RAD_E_IO;
        }
        if (r == 0) break;
        done += r;
    }
    return done;
}

/* Fill `bytes` exactly. A short pread inside the file is a torn read, not a smaller one: end of
 * file inside a range the caller said was there is an error. */
int pread_exact(int fd, void* dst, int64_t bytes, int64_t off) {
    const int64_t got = pread_some(fd, dst, bytes, off);
    if (got < 0) return (int)got;
    if (got != bytes) return RAD_E_IO;
    record_dio_bytes(bytes);
    return RAD_OK;
}

int pwrite_exact(int fd, const void* src, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        ssize_t w = ::pwrite(fd, (const uint8_t*)src + done, (size_t)(bytes - done),
                             (off_t)(off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return RAD_E_IO;
        }
        done += w;
    }
    return RAD_OK;
}

}  /* namespace */

DirectFile::~DirectFile() { close(); }

int DirectFile::open(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();

    const bool want_write = (flags & RAD_DIO_WRITE) != 0;
    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;
    /* O_RDWR whenever writing: a partial-block write reads the block first (see write_at). */
    int oflags = want_write ? O_RDWR : O_RDONLY;
    if (flags & RAD_DIO_CREATE) oflags |= O_CREAT;
    if (flags & RAD_DIO_TRUNC)  oflags |= O_TRUNC;

    fd_ = ::open(path, want_direct ? (oflags | O_DIRECT) : oflags, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 && (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        /* tmpfs and some network mounts refuse O_DIRECT outright. */
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, oflags, 0600);
            direct_ = false;
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Reads will go "
                         "through the page cache, which is a second copy of every byte and evicts "
                         "the weight pool's own pages.", path);
        } else {
            RAD_ERR("directio: cannot open %s with O_DIRECT: %s. The tier directory must be on a "
                    "filesystem that supports it.", path, std::strerror(errno));
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        RAD_ERR("directio: cannot open %s: %s", path, std::strerror(errno));
        return RAD_E_IO;
    }
    return RAD_OK;
}

int DirectFile::open_named(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
    close();

    const int base = O_CREAT | O_EXCL | O_RDWR;
    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;
    fd_ = ::open(path, want_direct ? (base | O_DIRECT) : base, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 &&
        (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        const int err = errno;
        /* Some filesystems (e.g. tmpfs) create the inode before rejecting O_DIRECT. */
        ::unlink(path);
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, base, 0600);
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Checkpoint I/O "
                         "will go through the page cache.", path);
        } else {
            RAD_ERR("directio: cannot create %s with O_DIRECT: %s. The checkpoint directory must "
                    "be on a filesystem that supports O_DIRECT.", path, std::strerror(err));
            errno = err;
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        const int err = errno;
        if (err != EEXIST) RAD_ERR("directio: cannot create %s: %s", path, std::strerror(err));
        errno = err;
        return RAD_E_IO;
    }
    return RAD_OK;
}

void DirectFile::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    direct_ = false;
    std::free(bounce_);
    bounce_ = nullptr;
    bounce_bytes_ = 0;
}

int64_t DirectFile::size() const {
    if (fd_ < 0) return -1;
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

int DirectFile::bounce_ready() {
    if (bounce_) return RAD_OK;
    void* p = nullptr;
    if (posix_memalign(&p, (size_t)alignment(), (size_t)kBounceBytes) != 0 || !p)
        return RAD_E_NOMEM;
    bounce_ = (uint8_t*)p;
    bounce_bytes_ = kBounceBytes;
    return RAD_OK;
}

/* ------------------------------------------------------------------ read */

int DirectFile::read_at(void* dst, int64_t off, int64_t bytes) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;

    /* Fast path: aligned direct reads >= 2 MiB fan out across async 1 MiB io_uring pieces to
     * saturate NVMe multi-queue bandwidth; smaller aligned reads take a single pread. */
    if (aligned) {
#if defined(__linux__)
        if (direct_ && bytes >= 2 * kAsyncPieceBytes) {
            DirectRead batch[kAsyncMaxBatch];
            int64_t pos = 0;
            while (pos < bytes) {
                int nb = 0;
                while (nb < kAsyncMaxBatch && pos < bytes) {
                    const int64_t chunk = std::min(kAsyncPieceBytes, bytes - pos);
                    batch[nb++] = DirectRead{ (uint8_t*)dst + pos, off + pos, chunk };
                    pos += chunk;
                }
                const int rc = dio_ring().read_exact_batch(fd_, batch, nb);
                if (rc == RAD_E_UNSUPPORTED) {
                    return pread_exact(fd_, dst, bytes, off);
                }
                if (rc != RAD_OK) return rc;
            }
            return RAD_OK;
        }
#endif
        return pread_exact(fd_, dst, bytes, off);
    }

    /* O_DIRECT rejects unaligned transfers with EINVAL, so read an aligned superset through the
     * bounce and copy out. This serves file tails and header/footer reads, never the mover; a
     * step-path read landing here indicates a layout bug. */
    RAD_TRY(bounce_ready());

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e <= s) continue;

        const int64_t got = pread_some(fd_, bounce_, span, base);
        if (got < 0) return (int)got;
        /* A short read is fine only if it still covers the requested slice. */
        if (got < e - base) return RAD_E_IO;
        std::memcpy((uint8_t*)dst + (s - off), bounce_ + (s - base), (size_t)(e - s));
    }
    return RAD_OK;
}

int DirectFile::read_batch(const DirectRead* ops, int count) {
    if (fd_ < 0) return RAD_E_STATE;
    if (count < 0) return RAD_E_INVAL;
    if (count == 0) return RAD_OK;
    if (!ops) return RAD_E_INVAL;

    const int64_t A = alignment();
    bool all_aligned = true;
    for (int i = 0; i < count; ++i) {
        if (!ops[i].dst || ops[i].off < 0 || ops[i].bytes < 0) return RAD_E_INVAL;
        if (ops[i].off > INT64_MAX - A || ops[i].bytes > INT64_MAX - ops[i].off - A)
            return RAD_E_INVAL;
        if (ops[i].bytes > 0 &&
            ((ops[i].off % A) != 0 || (ops[i].bytes % A) != 0 ||
             ((uintptr_t)ops[i].dst % (uintptr_t)A) != 0)) {
            all_aligned = false;
        }
    }

#if defined(__linux__)
    if (all_aligned) {
        DirectRead filtered[kAsyncMaxBatch];
        int i = 0;
        bool fallback = false;
        while (i < count) {
            int nb = 0;
            while (i < count && nb < kAsyncMaxBatch) {
                if (ops[i].bytes > 0) filtered[nb++] = ops[i];
                ++i;
            }
            if (nb == 0) continue;
            const int rc = dio_ring().read_exact_batch(fd_, filtered, nb);
            if (rc == RAD_E_UNSUPPORTED) {
                fallback = true;
                break;
            }
            if (rc != RAD_OK) return rc;
        }
        if (!fallback) return RAD_OK;
    }
#endif

    for (int i = 0; i < count; ++i) {
        if (ops[i].bytes > 0) RAD_TRY(read_at(ops[i].dst, ops[i].off, ops[i].bytes));
    }
    return RAD_OK;
}

void DirectFile::drop_page_cache(int64_t off, int64_t bytes) const {
    if (fd_ < 0 || direct_ || off < 0 || bytes <= 0) return;
#if defined(__linux__)
    (void)::posix_fadvise(fd_, (off_t)off, (off_t)bytes, POSIX_FADV_DONTNEED);
#endif
}

int DirectFile::keepalive_read(int64_t file_size) {
    if (fd_ < 0) return RAD_E_STATE;
    const int64_t A = alignment();
    if (file_size < A) return RAD_OK;
    const int64_t nblocks = file_size / A;
    /* SplitMix64 step for a pseudo-random block offset so the drive doesn't serve from internal
     * read-ahead cache. */
    uint64_t z = keepalive_seq_.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const int64_t off = (int64_t)(z % (uint64_t)nblocks) * A;
    alignas(4096) uint8_t scratch[4096];
    return pread_exact(fd_, scratch, A, off);
}

int DirectFile::read_covering(void* dst, int64_t off, int64_t bytes, int64_t need) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0 || need < 0 || need > bytes) return RAD_E_INVAL;
    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;
    if (!aligned) return read_at(dst, off, need);
    const int64_t got = pread_some(fd_, dst, bytes, off);
    if (got < 0) return (int)got;
    return got >= need ? RAD_OK : RAD_E_IO;
}

/* ------------------------------------------------------------------ write */

/* Aligned writes go straight through; anything else is a read-modify-write of whole blocks. */
int DirectFile::write_at(const void* src, int64_t off, int64_t bytes) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!src || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)src % (uintptr_t)A) == 0;
    if (aligned) return pwrite_exact(fd_, src, bytes, off);

    RAD_TRY(bounce_ready());
    const int64_t old_size = size();
    if (old_size < 0) return RAD_E_IO;

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        /* Read-modify-write the whole chunk, including fully covered interior blocks. The extra
         * reads are deliberate: this path is for correctness at boundaries, not throughput. */
        const int64_t got = pread_some(fd_, bounce_, span, base);
        if (got < 0) return (int)got;
        if (got < span) std::memset(bounce_ + got, 0, (size_t)(span - got));

        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e > s)
            std::memcpy(bounce_ + (s - base), (const uint8_t*)src + (s - off), (size_t)(e - s));
        RAD_TRY(pwrite_exact(fd_, bounce_, span, base));
    }

    /* The last chunk padded the file to a block boundary; truncate back to the real end. */
    const int64_t want = std::max(old_size, off + bytes);
    if (size() > want && ::ftruncate(fd_, (off_t)want) != 0) return RAD_E_IO;
    return RAD_OK;
}

int DirectFile::disk_is_rotational(const char* path) {
#if defined(__linux__)
    if (!path || !path[0]) return -1;
    struct stat st{};
    if (::stat(path, &st) != 0) return -1;
    char sys_path[128];
    std::snprintf(sys_path, sizeof sys_path, "/sys/dev/block/%u:%u/queue/rotational",
                  major(st.st_dev), minor(st.st_dev));
    FILE* f = std::fopen(sys_path, "r");
    if (!f) {
        std::snprintf(sys_path, sizeof sys_path, "/sys/dev/block/%u:%u/../queue/rotational",
                      major(st.st_dev), minor(st.st_dev));
        f = std::fopen(sys_path, "r");
    }
    if (!f) return -1;
    int v = -1;
    if (std::fscanf(f, "%d", &v) != 1) v = -1;
    std::fclose(f);
    return (v == 0 || v == 1) ? v : -1;
#else
    (void)path;
    return -1;
#endif
}

}  /* namespace rad */
