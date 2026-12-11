#pragma once

// F16P3 (s1, --fnfl-state-cache, default off): the RAM state cache. A slot's state (state_blob.h) is kept in host
// memory only when the GPU is about to lose it: the KV pool reclaims an idle slot for another, or a request diverges
// from what a slot holds and its next read overwrites it. A turn's release keeps the state on the GPU and dumps
// nothing. A later request whose prompt extends a kept prefix adopts it and reads only the rest.
//
// The budget is F16P2b's host budget (ck_pool.h host_budget: MemAvailable less the PLE table and 2 GiB) plus the
// cache's own bytes (MemAvailable already counts them as used), capped by the user's --cache-ram. The cache is the
// first host memory to go: the checkpoint pool sheds it, least recently used first, before it refuses a checkpoint,
// so the PLE table stays resident. Host only (fnfl-drive state-cache-test).

#include <cstdint>
#include <memory>
#include <vector>

namespace fn::runtime {

// a capture needs at least this many held tokens: a shorter prompt is cheaper to read again than to keep
constexpr int64_t state_capture_min_tokens = 1024;

enum class state_capture_reason { release, reclaim, diverge };

// whether the engine dumps a slot's state: on a reclaim or a divergence only, with at least the minimum held, and
// not when another slot still holds the same prefix or the cache already has it
bool state_capture_due(state_capture_reason why, int64_t held, bool other_slot_holds, bool cache_holds);

// the cache's ceiling: min(user, host_budget(mem_available, ple_bytes) + held_bytes); user < 0: no user cap
int64_t state_cache_ceiling(int64_t user_bytes, int64_t mem_available, uint64_t ple_bytes, int64_t held_bytes);

struct state_entry {
    std::vector<int32_t>                        tokens;  // the prefix the blob's rows stand for
    std::vector<int64_t>                        points;  // the blob's restore points (state_blob.h), positions
    std::shared_ptr<const std::vector<uint8_t>> blob;
    uint64_t                                    used = 0;  // the use order (larger: more recent)
};

// an entry and the restore point a prompt reaches in it
struct state_pick {
    const state_entry * e   = nullptr;
    int64_t             pos = 0;
};

class state_cache {
  public:
    // an entry with exactly these tokens
    bool holds(const int32_t * tok, int64_t n) const;
    // marks the entry with exactly these tokens as just used
    void touch(const int32_t * tok, int64_t n);
    // the deepest restore point, over every entry, whose prefix tok[0, n_max) carries and that lies past min_n;
    // e null when none
    state_pick deepest(const int32_t * tok, int64_t n_max, int64_t min_n) const;
    // least recently used entries dropped until bytes more fit under ceiling; false (nothing dropped) when bytes alone
    // exceed it
    bool make_room(int64_t bytes, int64_t ceiling);
    // the entry kept (an entry with the same tokens is replaced)
    void put(std::vector<int32_t> tokens, std::vector<int64_t> points, std::shared_ptr<const std::vector<uint8_t>> blob);
    // least recently used entries dropped until at least bytes are freed or the cache is empty; the bytes freed
    int64_t shed(int64_t bytes);
    int64_t held_bytes() const { return held_; }
    size_t  size() const { return e_.size(); }

  private:
    void drop(size_t i);

    std::vector<state_entry> e_;
    int64_t                  held_ = 0;
    uint64_t                 next_ = 1;
};

// state-cache-test (CPU only): prints its lines and returns true when they pass
bool state_cache_test();

}  // namespace fn::runtime
