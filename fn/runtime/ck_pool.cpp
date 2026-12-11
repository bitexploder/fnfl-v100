#include "fn/runtime/ck_pool.h"

#include <algorithm>
#include <cstdio>
#include <set>

namespace fn::runtime {

int64_t host_mem_available() {
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return -1;
    }
    char      line[256];
    long long kib = -1;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::sscanf(line, "MemAvailable: %lld kB", &kib) == 1) {
            break;
        }
    }
    std::fclose(f);
    return kib < 0 ? -1 : int64_t(kib) * 1024;
}

int64_t host_budget(int64_t mem_available, uint64_t ple_bytes) {
    constexpr int64_t reserve = int64_t(2) << 30;
    if (mem_available < 0) {
        return 0;
    }
    return std::max<int64_t>(0, mem_available - int64_t(ple_bytes) - reserve);
}

std::shared_ptr<const checkpoint_blob> checkpoint_pool::find(int64_t pos, uint64_t key, uint64_t win_sig) const {
    for (const auto & b : e_) {
        if (b != nullptr && b->pos == pos && b->key == key && b->win_sig == win_sig) {
            return b;
        }
    }
    return nullptr;
}

void checkpoint_pool::put(int32_t entry, std::shared_ptr<const checkpoint_blob> b) {
    if (entry >= 0 && entry < entries()) {
        e_[size_t(entry)] = std::move(b);
    }
}

void checkpoint_pool::drop(int32_t entry) {
    put(entry, nullptr);
}

void checkpoint_pool::clear() {
    std::fill(e_.begin(), e_.end(), nullptr);
}

const checkpoint_blob * checkpoint_pool::at(int32_t entry) const {
    return entry >= 0 && entry < entries() ? e_[size_t(entry)].get() : nullptr;
}

int64_t checkpoint_pool::held_bytes() const {
    std::set<const checkpoint_blob *> seen;
    int64_t                           n = 0;
    for (const auto & b : e_) {
        if (b != nullptr && seen.insert(b.get()).second) {
            n += b->bytes();
        }
    }
    return n;
}

int32_t checkpoint_pool::held_blobs() const {
    std::set<const checkpoint_blob *> seen;
    for (const auto & b : e_) {
        if (b != nullptr) {
            seen.insert(b.get());
        }
    }
    return int32_t(seen.size());
}

bool checkpoint_pool_test() {
    bool       ok   = true;
    const auto line = [&](const char * name, bool pass) {
        std::printf("pool-test: %s: %s\n", name, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    };
    checkpoint_pool p;
    p.resize(6);
    const auto blob = [](int64_t pos, uint64_t key, uint64_t sig, size_t n) {
        auto b = std::make_shared<checkpoint_blob>();
        b->pos = pos;
        b->key = key;
        b->win_sig = sig;
        b->card[0].assign(n, 1);
        b->card[1].assign(n, 2);
        return b;
    };
    p.put(0, blob(8192, 11, 7, 100));
    line("a blob held", p.held_bytes() == 200 && p.held_blobs() == 1 && p.at(0) != nullptr);
    // another owner's entry at the same prefix and window shares it
    auto shared = p.find(8192, 11, 7);
    p.put(3, shared);
    line("dedup: two entries, one blob", shared != nullptr && p.held_blobs() == 1 && p.held_bytes() == 200);
    line("another key, position or window is not found",
         p.find(8192, 12, 7) == nullptr && p.find(16384, 11, 7) == nullptr && p.find(8192, 11, 8) == nullptr);
    p.drop(0);
    line("a shared blob stays while an entry holds it", p.held_blobs() == 1 && p.at(3) != nullptr);
    p.drop(3);
    line("dropped by its last entry", p.held_blobs() == 0 && p.held_bytes() == 0);
    p.put(1, blob(16384, 13, 7, 50));
    p.put(2, blob(20000, 14, 7, 30));
    p.clear();
    line("clear", p.held_blobs() == 0);
    const int64_t g = int64_t(1) << 30;
    line("budget: MemAvailable - PLE - 2 GiB, floored at 0, 0 when unknown",
         host_budget(100 * g, uint64_t(27) * uint64_t(g)) == 71 * g &&
             host_budget(10 * g, uint64_t(9) * uint64_t(g)) == 0 && host_budget(-1, 0) == 0);
    std::printf("pool-test: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace fn::runtime
