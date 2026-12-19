/* ckpt_store.h -- linear-state and sliding-window checkpoint snapshot store.
 *
 * Backs fixed-size checkpoint slots in pinned host RAM via HostArena (zero background threads,
 * single-threaded on the engine thread).
 */
#pragma once
#include "mem/host_range_lock.h"
#include "mem/hostarena.h"
#include "rad_core.h"

#include <cstdint>

namespace rad {

class CheckpointStore {
public:
    CheckpointStore() = default;
    ~CheckpointStore();
    CheckpointStore(const CheckpointStore&)            = delete;
    CheckpointStore& operator=(const CheckpointStore&) = delete;

    int  open(int64_t slot_bytes, int64_t cap_bytes);
    void close();

    bool             enabled() const      { return arena_.enabled(); }
    HostArena*       mem_arena()          { return &arena_; }
    const HostArena* mem_arena() const    { return &arena_; }
    int64_t          slot_bytes() const   { return arena_.slot_bytes(); }
    int64_t          capacity() const     { return arena_.capacity(); }
    int64_t          cap_bytes() const    { return arena_.cap_bytes(); }
    int64_t          pinned_bytes() const { return arena_.cap_bytes(); }

    int64_t used_slots() const { return arena_.used_slots(); }
    int64_t free_slots() const { return capacity() - used_slots(); }
    bool    full() const       { return used_slots() >= capacity(); }

    int32_t alloc() {
        const int32_t s = arena_.alloc();
        if (s >= 0 && mlock_on_) lock_.try_lock((uint64_t)s, arena_.at(s), (size_t)arena_.slot_bytes());
        return s;
    }
    void    free(int32_t slot) {
        if (slot >= 0 && mlock_on_) lock_.unlock((uint64_t)slot);
        arena_.free(slot);
    }
    bool    in_use(int32_t slot) const { return arena_.in_use(slot); }
    bool    is_pinned(int32_t slot) const { return arena_.is_pinned(slot); }
    void*   at(int32_t slot) const    { return arena_.at(slot); }
    void    drain()                   {}

    /* Optional dynamic mlock() protection for parked checkpoints (Basalt host_range_lock). */
    void set_mlock_enabled(bool on) { mlock_on_ = on; if (!on) lock_.unlock_all(); }
    int64_t trim_mlock_for_pressure() { return mlock_on_ ? lock_.trim_for_pressure() : 0; }
    HostRangeLock& range_lock() { return lock_; }

private:
    HostArena     arena_;
    HostRangeLock lock_;
    bool          mlock_on_ = false;
};

}  /* namespace rad */
