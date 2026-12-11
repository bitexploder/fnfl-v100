#include "fn/runtime/state_cache.h"

#include "fn/runtime/ck_pool.h"

#include <algorithm>

namespace fn::runtime {

bool state_capture_due(state_capture_reason why, int64_t held, bool other_slot_holds, bool cache_holds) {
    return why != state_capture_reason::release && held >= state_capture_min_tokens && !other_slot_holds &&
           !cache_holds;
}

int64_t state_cache_ceiling(int64_t user_bytes, int64_t mem_available, uint64_t ple_bytes, int64_t held_bytes) {
    const int64_t host = host_budget(mem_available, ple_bytes) + held_bytes;
    return user_bytes < 0 ? host : std::min(user_bytes, host);
}

namespace {

bool same(const std::vector<int32_t> & a, const int32_t * tok, int64_t n) {
    return int64_t(a.size()) == n && std::equal(a.begin(), a.end(), tok);
}

}  // namespace

bool state_cache::holds(const int32_t * tok, int64_t n) const {
    return std::any_of(e_.begin(), e_.end(), [&](const state_entry & e) { return same(e.tokens, tok, n); });
}

void state_cache::touch(const int32_t * tok, int64_t n) {
    for (state_entry & e : e_) {
        if (same(e.tokens, tok, n)) {
            e.used = next_++;
        }
    }
}

state_pick state_cache::deepest(const int32_t * tok, int64_t n_max, int64_t min_n) const {
    state_pick best;
    for (const state_entry & e : e_) {
        for (const int64_t pos : e.points) {
            if (pos <= min_n || pos > n_max || pos <= best.pos || pos > int64_t(e.tokens.size()) ||
                !std::equal(e.tokens.begin(), e.tokens.begin() + pos, tok)) {
                continue;
            }
            best = { &e, pos };
        }
    }
    return best;
}

void state_cache::drop(size_t i) {
    held_ -= int64_t(e_[i].blob->size());
    e_.erase(e_.begin() + std::ptrdiff_t(i));
}

bool state_cache::make_room(int64_t bytes, int64_t ceiling) {
    if (bytes > ceiling) {
        return false;
    }
    while (!e_.empty() && held_ + bytes > ceiling) {
        size_t lru = 0;
        for (size_t i = 1; i < e_.size(); ++i) {
            lru = e_[i].used < e_[lru].used ? i : lru;
        }
        drop(lru);
    }
    return true;
}

void state_cache::put(std::vector<int32_t>                        tokens,
                      std::vector<int64_t>                        points,
                      std::shared_ptr<const std::vector<uint8_t>> blob) {
    for (size_t i = 0; i < e_.size(); ++i) {
        if (e_[i].tokens == tokens) {
            drop(i);
            break;
        }
    }
    held_ += int64_t(blob->size());
    e_.push_back({ std::move(tokens), std::move(points), std::move(blob), next_++ });
}

int64_t state_cache::shed(int64_t bytes) {
    const int64_t before = held_;
    while (!e_.empty() && before - held_ < bytes) {
        size_t lru = 0;
        for (size_t i = 1; i < e_.size(); ++i) {
            lru = e_[i].used < e_[lru].used ? i : lru;
        }
        drop(lru);
    }
    return before - held_;
}

}  // namespace fn::runtime
