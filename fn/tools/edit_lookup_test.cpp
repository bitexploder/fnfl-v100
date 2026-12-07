#include "fn/runtime/edit_lookup.h"

#include <cassert>
#include <iostream>

using fn::runtime::edit_lookup;

int main() {
    edit_lookup lookup;
    const std::vector<int32_t> prompt{1,2,3,4,5,6,7,8,90,91, 11,12,13,14,15,16,17,18,
                                      -1, 11,12,13,24,25,26,27,28};
    assert(!lookup.find({1,2,3}, 4).count);
    lookup.reset(prompt.data(), prompt.size());
    auto first = lookup.find({1,2,3}, 4);
    assert(first.count == 4 && first.tokens[0] == 4 && first.tokens[3] == 7);
    lookup.observe(first, 4);
    assert(lookup.find({5,6,7}, 3).tokens[0] == 8);
    // Re-lock on the duplicate nearest the accepted source, after novel output.
    assert(lookup.find({700,11,12,13}, 4).tokens[0] == 14);
    assert(!lookup.find({700,701,702}, 4).count);
    assert(!lookup.find({1,2,3}, 1).count);
    // Don't draft across non-text rows or the end of the prompt.
    assert(lookup.find({14,15,16}, 4).count == 2);
    assert(!lookup.find({15,16,17}, 4).count);
    assert(!lookup.find({26,27,28}, 4).count);
    lookup.observe(first, 0);
    for (int i = 0; i < 3; ++i) {
        assert(!lookup.find({1,2,3}, 4).count);
        lookup.fallback();
    }
    assert(lookup.find({1,2,3}, 4).count == 4);
    const std::vector<int32_t> next_prompt{11,12,13,77,78};
    lookup.reset(next_prompt.data(), next_prompt.size());
    assert(lookup.find({11,12,13}, 4).tokens[0] == 77);
    assert(!lookup.find({1,2,3}, 4).count);
    std::vector<int32_t> long_prompt;
    for (int32_t id = 0; id < 100; ++id) long_prompt.push_back(id);
    lookup.reset(long_prompt.data(), long_prompt.size());
    for (int32_t pos = 3; pos < 18; pos += 5) {
        auto p = lookup.find({pos - 3, pos - 2, pos - 1}, 4);
        assert(!lookup.wide_ready(p));
        lookup.observe_verified(p, 4, long_prompt.data() + pos, 5);
    }
    auto continuation = lookup.find({15,16,17}, 4);
    assert(lookup.wide_ready(continuation));
    assert(!lookup.wide_ready(lookup.find({30,31,32}, 4)));
    const int32_t edited[] = {18,19,20,21,999};
    lookup.observe_verified(continuation, 4, edited, 5);
    assert(!lookup.wide_ready(lookup.find({20,21,22}, 4)));
    std::cout << "edit_lookup: copy, re-lock, fallback, bounds and request isolation PASS\n";
}
