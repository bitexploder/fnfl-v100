#pragma once

// F16P2b (BG3's host memory): the prefill checkpoints in pageable host memory, shared and bounded.
// A checkpoint is a blob of both cards' bytes, packed (each GDN layer's state, its live ME11 records only, its
// history; the PLE history; the draft's carry), in ordinary heap memory: no pinned allocation a checkpoint. The
// pool maps the book's entries (checkpoint_book, prefill.h) to blobs; two entries at the same position, token prefix
// and window hold one blob (the same prefix gives the same state). A budget bounds the distinct blobs' bytes:
// host_budget, the host's MemAvailable less the PLE table and 2 GiB (F16P3's RAM state cache takes the same budget).

#include <cstdint>
#include <memory>
#include <vector>

namespace fn::runtime {

// /proc/meminfo's MemAvailable in bytes, -1 when unreadable
int64_t host_mem_available();
// the host bytes the checkpoint pool (and F16P3's state cache) may hold: mem_available - ple_bytes - 2 GiB, at least
// 0; 0 when mem_available is unknown (-1)
int64_t host_budget(int64_t mem_available, uint64_t ple_bytes);

struct checkpoint_blob {
    int64_t              pos        = -1;
    uint64_t             key        = 0;  // the token prefix's key (prefill.h token_key)
    uint64_t             win_sig    = 0;  // the window's signature (the split's stages hold different layers)
    int32_t              gdn_steps  = 0;  // ME11: the live records a GDN layer holds
    int64_t              target_pos = 0;  // KVM1: l.n at capture (target tail keys: target_pos % 4 cells in ring)
    int64_t              draft_pos  = 0;  // KVM1: index_n at capture (draft tail keys: draft_pos % 4 cells in ring)
    std::vector<uint8_t> card[2];

    int64_t bytes() const { return int64_t(card[0].size() + card[1].size()); }
};

class checkpoint_pool {
  public:
    void    resize(int32_t entries) { e_.assign(size_t(entries), nullptr); }
    void    set_budget(int64_t bytes) { budget_ = bytes; }
    int64_t budget() const { return budget_; }
    // a blob some entry holds at (pos, key, win_sig), null when none
    std::shared_ptr<const checkpoint_blob> find(int64_t pos, uint64_t key, uint64_t win_sig) const;
    void                                   put(int32_t entry, std::shared_ptr<const checkpoint_blob> b);
    void                                   drop(int32_t entry);
    void                                   clear();
    const checkpoint_blob * at(int32_t entry) const;
    int32_t                 entries() const { return int32_t(e_.size()); }
    // the distinct blobs' bytes, and their count
    int64_t held_bytes() const;
    int32_t held_blobs() const;

  private:
    std::vector<std::shared_ptr<const checkpoint_blob>> e_;
    int64_t                                             budget_ = 0;
};

// pool-test (CPU only): dedup, drops, the budget's arithmetic; prints its lines and returns true when they pass
bool checkpoint_pool_test();

}  // namespace fn::runtime
