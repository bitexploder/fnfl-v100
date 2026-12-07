#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace fn::runtime {

// Request-local prompt proposals only. The target sampler, not this index,
// decides what is emitted. Never index generated or uncommitted tokens.
class edit_lookup {
public:
    static constexpr int32_t max_tokens = 4;
    struct proposal {
        std::array<int32_t, max_tokens> tokens{};
        int32_t count = 0;
        size_t start = 0;
    };

    void reset(const int32_t * prompt, size_t size) {
        index_.clear();
        prompt_.clear();
        cursor_.reset();
        cooldown_ = 0;
        verified_ = 0;
        if (!prompt || size < 5) return;
        prompt_.assign(prompt, prompt + size);
        for (size_t i = 3; i + 1 < size; ++i) {
            const int32_t * p = &prompt_[i - 3];
            if (p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[3] >= 0 && p[4] >= 0) {
                index_[key(p)].push_back(i);
            }
        }
    }

    proposal find(const std::vector<int32_t> & ledger, int32_t limit) const {
        if (cooldown_ || ledger.size() < 3 || limit < 2) return {};
        const int32_t * tail = &ledger[ledger.size() - 3];
        if (tail[0] < 0 || tail[1] < 0 || tail[2] < 0) return {};
        const auto it = index_.find(key(tail));
        if (it == index_.end()) return {};
        const auto & positions = it->second;
        if (cursor_) {
            auto pos = std::lower_bound(positions.begin(), positions.end(), *cursor_);
            for (int n = 0; n < 16 && pos != positions.end() && *pos - *cursor_ <= 512; ++n, ++pos) {
                if (auto p = match(tail, *pos, limit); p.count) return p;
            }
        }
        for (size_t n = 0; n < std::min<size_t>(16, positions.size()); ++n) {
            if (auto p = match(tail, positions[n], limit); p.count) return p;
        }
        return {};
    }

    void observe(const proposal & p, int32_t accepted) {
        if (accepted > 0) cursor_ = p.start + static_cast<size_t>(accepted);
        if (accepted < 2) cooldown_ = 3;
    }

    void fallback() {
        if (cooldown_ > 0) --cooldown_;
        verified_ = 0;
    }

    void observe_verified(const proposal & p, int32_t accepted, const int32_t * output, int32_t count) {
        observe(p, accepted);
        if (p.count < 2 || accepted != p.count || count != accepted + 1 ||
            p.start + size_t(count) > prompt_.size() ||
            !std::equal(output, output + count, prompt_.data() + p.start)) {
            verified_ = 0;
            return;
        }
        if (p.start != next_verified_) verified_ = 0;
        verified_ = std::min(64, verified_ + count);
        next_verified_ = p.start + count;
    }

    bool wide_ready(const proposal & p) const {
        return p.count >= 2 && verified_ >= 12 && p.start == next_verified_;
    }

    std::vector<int32_t> extend(const proposal & p, int32_t limit) const {
        std::vector<int32_t> out;
        if (p.count < 2) return out;
        for (size_t i = p.start; i < prompt_.size() && prompt_[i] >= 0 &&
             static_cast<int32_t>(out.size()) < limit; ++i) {
            out.push_back(prompt_[i]);
        }
        return out;
    }

private:
    static uint64_t key(const int32_t * p) {
        uint64_t h = 14695981039346656037ull;
        for (int j = 0; j < 3; ++j) h = (h ^ static_cast<uint32_t>(p[j])) * 1099511628211ull;
        return h;
    }

    proposal match(const int32_t * tail, size_t i, int32_t limit) const {
        if (!std::equal(tail, tail + 3, &prompt_[i - 3])) return {};
        proposal p;
        p.start = i;
        for (; p.count < std::min(limit, max_tokens) && i < prompt_.size() && prompt_[i] >= 0; ++i) {
            p.tokens[p.count++] = prompt_[i];
        }
        return p;
    }

    std::unordered_map<uint64_t, std::vector<size_t>> index_;
    std::vector<int32_t> prompt_;
    std::optional<size_t> cursor_;
    int32_t cooldown_ = 0;
    int32_t verified_ = 0;
    size_t next_verified_ = 0;
};

} // namespace fn::runtime
