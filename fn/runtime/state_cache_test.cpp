// state-cache-test (F16P3 s1, CPU only): the RAM state cache's behavior without a card. The blob plan at FNFL's shapes
// (48 layers, the draft, KV8 at 262,144 cells), its compact size against keberhart s1's layout, a pooled slot's
// eligibility, adopt's refusals, the budget's ceiling and LRU order, and when the engine captures a slot's state.

#include "fn/model/state.h"
#include "fn/runtime/state_blob.h"
#include "fn/runtime/state_cache.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace fn::runtime {

namespace {

constexpr int64_t gib = int64_t(1) << 30;
constexpr int64_t mib = int64_t(1) << 20;

int failures = 0;

void expect(bool ok, const std::string & behavior) {
    std::printf("state-cache-test: %s %s\n", ok ? "PASS" : "FAIL", behavior.c_str());
    failures += ok ? 0 : 1;
}

// the classes a resident two-card slot reserves (fn/model/state.cpp), as the engine's plan reads them
struct slot_shapes {
    model::state_params              sp;
    std::vector<model::buffer_class> classes;

    slot_shapes(int64_t cells, bool q8, bool draft = true, bool draft_kv_q8 = false, bool idx_f16 = false) {
        sp.n_cells         = int32_t(cells);
        sp.ple_conv_kernel = 4;
        sp.ple_ngram       = 3;
        sp.kv_q8           = q8;
        sp.draft_kv_q8     = draft_kv_q8;
        sp.idx_f16         = idx_f16;
        classes            = model::state_classes(sp);
        if (!draft) {
            for (model::buffer_class & c : classes) {
                if (c.name == "draft KV (F16)" || c.name == "draft index (SP2)") {
                    c.name += " (not reserved here)";
                }
            }
        }
    }

    const model::buffer_class * find(const char * name) const {
        for (const model::buffer_class & c : classes) {
            if (c.name == name) {
                return &c;
            }
        }
        return nullptr;
    }

    // the plan input at n rows with points restore points; mapped_cells >= 0: a pooled slot whose per-cell parts hold
    // that many cells
    state_plan_in plan_in(int64_t n, int64_t mapped_cells = -1, int32_t points = 1) const {
        state_plan_in in;
        in.cells    = sp.n_cells;
        in.n        = n;
        in.n_points = points;
        for (const char * name : state_class_names()) {
            const model::buffer_class * bc = find(name);
            in.classes.push_back(bc);
            in.live.emplace_back();
            for (size_t p = 0; bc != nullptr && p < bc->parts.size(); ++p) {
                std::array<int64_t, 2> live = { bc->parts[p].bytes[0], bc->parts[p].bytes[1] };
                const bool per_cell = state_part_dump_mode(name, bc->parts[p].name) == state_part_mode::rows ||
                                      state_part_dump_mode(name, bc->parts[p].name) == state_part_mode::summary_tiles;
                if (mapped_cells >= 0 && per_cell) {
                    for (int64_t & b : live) {
                        b = b / in.cells * mapped_cells;
                    }
                }
                in.live.back().push_back(live);
            }
        }
        const int64_t ck = model::checkpoint_bytes(sp);
        for (int32_t k = 0; k < points; ++k) {
            in.ck_bytes[size_t(k)] = { ck, ck };
        }
        return in;
    }
};

// what keberhart s1 dumps at n rows: the checkpoint's full layout a card, the rows, and the summaries, GDN state and
// convolution histories whole
int64_t upstream_bytes(const slot_shapes & s, int64_t n) {
    int64_t total = 2 * model::checkpoint_bytes(s.sp);
    for (const model::buffer_class & c : s.classes) {
        const bool travels = c.name == "target KV (K0)" || c.name == "target index keys and summaries" ||
                             c.name == "draft KV (F16)" || c.name == "draft index (SP2)" || c.name == "GDN state" ||
                             c.name == "convolution histories";
        for (size_t p = 0; travels && p < c.parts.size(); ++p) {
            const state_part_mode m = state_part_dump_mode("", c.parts[p].name);
            for (int32_t card = 0; card < 2; ++card) {
                const int64_t cap = c.parts[p].bytes[card];
                total += m == state_part_mode::skip ? 0 : m == state_part_mode::rows ? cap / s.sp.n_cells * n : cap;
            }
        }
    }
    return total;
}

int64_t class_bytes(const std::vector<state_blob_sec> & secs, int32_t cls) {
    int64_t n = 0;
    for (const state_blob_sec & s : secs) {
        n += s.cls == cls ? s.bytes : 0;
    }
    return n;
}

int32_t class_index(const char * name) {
    const auto & names = state_class_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (std::strcmp(names[i], name) == 0) {
            return int32_t(i);
        }
    }
    return -1;
}

// a header and table written as a dump writes them (the payload is the device's; not needed here)
std::vector<uint8_t> written(const state_blob_head & h, const std::vector<state_blob_sec> & secs) {
    std::vector<uint8_t> b(size_t(state_blob_table_bytes(int32_t(secs.size()))));
    state_blob_write(b.data(), h, secs);
    return b;
}

void blob_plan_at_fnfl_shapes() {
    const slot_shapes           s(262144, true);
    std::vector<state_blob_sec> secs;
    int64_t                     total = 0;
    std::string                 err;
    const bool planned = state_blob_plan(s.plan_in(100000, -1, 2), secs, total, err);
    expect(planned, "a 48-layer KV8 slot with the draft plans a blob at 100,000 of 262,144 rows, two restore points");

    state_blob_head h;
    h.fmt      = int32_t(state_kv_fmt::q8);
    h.cells    = 262144;
    h.n        = 100000;
    h.n_points = 2;
    h.point[0] = { 100000, 0x1234abcdull, 99996, 3, 0 };
    h.point[1] = { 99500, 0x5678ef01ull, 99496, 0, 0 };
    const std::vector<uint8_t> b = written(h, secs);
    state_blob_head             h2;
    std::vector<state_blob_sec> s2;
    const bool read = state_blob_read(b.data(), total, h2, s2, err);
    expect(read && h2.n == h.n && h2.n_points == 2 && h2.point[0].key == h.point[0].key &&
               h2.point[1].pos == h.point[1].pos && h2.point[0].index_n == h.point[0].index_n &&
               h2.point[0].gdn_steps == 3 && s2.size() == secs.size() &&
               std::memcmp(s2.data(), secs.data(), sizeof(state_blob_sec) * secs.size()) == 0,
           "the blob's header, restore points and section table read back exactly as written");

    const int64_t kv_rows = class_bytes(secs, class_index("target KV (K0)"));
    const model::buffer_class * kv = s.find("target KV (K0)");
    expect(kv_rows == (kv->requested(0) + kv->requested(1)) / 262144 * 100000,
           "the target KV travels as its first 100,000 rows (KV8 codes and scale rows) on both cards");
    expect(class_bytes(secs, class_index("GDN state")) == 0 && class_bytes(secs, class_index("convolution histories")) == 0,
           "the GDN state and the convolution histories never travel (the checkpoint section holds what a restore reads)");

    int64_t sum_prefix = -1, sum_cap = -1;
    for (const state_blob_sec & x : secs) {
        if (x.cls == class_index("target index keys and summaries") &&
            state_part_dump_mode("", s.find("target index keys and summaries")->parts[size_t(x.part)].name) ==
                state_part_mode::summary_tiles) {
            sum_prefix = x.bytes;
            sum_cap    = x.cap;
            break;
        }
    }
    // 100,000 rows: 25,000 blocks, 782 tiles of 32 blocks (16 KiB each) of the capacity's 2,048
    expect(sum_prefix == int64_t(782) * 16384 && sum_cap == int64_t(2048) * 16384,
           "a summaries part travels as the 782 tiles that cover 100,000 rows, not the capacity's 2,048");

    bool aligned = true;
    for (const state_blob_sec & x : secs) {
        aligned = aligned && x.offset % state_sec_align == 0;
    }
    expect(aligned && secs[0].cls == state_sec_checkpoint && secs[0].part == 0 && secs[2].cls == state_sec_checkpoint &&
               secs[2].part == 1 && secs[3].card == 1 && secs[4].cls != state_sec_checkpoint,
           "both restore points' checkpoints (both cards) come first and every section starts 64-byte aligned");
}

void compact_against_upstream() {
    const slot_shapes s(262144, true);
    std::string       err;
    for (const int64_t n : { int64_t(1024), int64_t(32768), int64_t(200000) }) {
        std::vector<state_blob_sec> secs;
        int64_t                     one = 0, two = 0;
        state_blob_plan(s.plan_in(n, -1, 1), secs, one, err);
        state_blob_plan(s.plan_in(n, -1, 2), secs, two, err);
        const int64_t theirs = upstream_bytes(s, n);
        std::printf("state-cache-test: blob at %6lld rows: %7.1f MiB (one restore point), %7.1f MiB (two); keberhart "
                    "s1's layout %7.1f MiB\n",
                    (long long) n, double(one) / mib, double(two) / mib, double(theirs) / mib);
        if (n == 1024) {
            // the GDN banks (2 a layer), records and six convolution versions dominate a short prompt's upstream blob
            expect(one * 4 < theirs && two * 2 < theirs,
                   "at 1,024 rows the compact blob is under a quarter of keberhart s1's (under half with two points)");
        }
        if (n == 200000) {
            expect(two < theirs, "at 200,000 rows the compact blob with two points is still smaller than keberhart s1's");
        }
    }
}

void pooled_slot_eligibility() {
    const slot_shapes           s(262144, true);
    std::vector<state_blob_sec> secs;
    int64_t                     total = 0;
    std::string                 err;
    // MU1: two pages of 16,384 cells mapped of the slot's 262,144
    expect(state_blob_plan(s.plan_in(20000, 32768), secs, total, err),
           "a pooled slot that maps 32,768 cells of its 262,144 travels with its 20,000 rows");
    err.clear();
    expect(!state_blob_plan(s.plan_in(20000, 16384), secs, total, err) && err.find("holds") != std::string::npos,
           "a pooled slot whose 16,384 mapped cells do not cover 20,000 rows is refused");
}

void adopt_refusals() {
    const slot_shapes           s(262144, true);
    std::vector<state_blob_sec> secs;
    int64_t                     total = 0;
    std::string                 err;
    state_blob_plan(s.plan_in(5000), secs, total, err);
    state_blob_head h;
    h.fmt      = int32_t(state_kv_fmt::q8);
    h.cells    = 262144;
    h.n        = 5000;
    h.n_points = 1;
    h.point[0] = { 5000, 1, 5000, 0, 0 };

    expect(state_blob_adopt_check(h, secs, s.plan_in(1), state_kv_fmt::q8, err),
           "adopt accepts a blob into a slot of the same shape");
    expect(state_blob_adopt_check(h, secs, s.plan_in(1, 16384), state_kv_fmt::q8, err),
           "adopt accepts a blob into a pooled slot whose mapped pages cover its rows");
    expect(!state_blob_adopt_check(h, secs, s.plan_in(1, 0), state_kv_fmt::q8, err),
           "adopt refuses a pooled slot whose pages were not mapped for the rows");
    expect(!state_blob_adopt_check(h, secs, s.plan_in(1), state_kv_fmt::bf16, err),
           "adopt refuses a blob dumped in the other KV format");
    expect(!state_blob_adopt_check(h, secs, s.plan_in(1), state_kv_fmt::q8, err, state_draft_kv_fmt::q8,
                                   state_idx_fmt::f32),
           "adopt refuses a blob dumped in the other draft KV format (KVM1)");
    expect(!state_blob_adopt_check(h, secs, s.plan_in(1), state_kv_fmt::q8, err, state_draft_kv_fmt::f16,
                                   state_idx_fmt::f16),
           "adopt refuses a blob dumped in the other index summary format (KVM1)");
    // KVM1 Stage 2A + 2B: Q8 draft KV + FP16 tile-interleaved summaries plan, prefix and round-trip
    {
        const slot_shapes           sk(262144, true, true, true, true);
        std::vector<state_blob_sec> ksecs;
        int64_t                     ktotal = 0;
        const bool kplanned = state_blob_plan(sk.plan_in(100000, -1, 2), ksecs, ktotal, err);
        int64_t c0_bytes = -1, c1_bytes = -1;
        for (const state_blob_sec & x : ksecs) {
            if (x.cls == class_index("target index keys and summaries")) {
                if (x.card == 0) {
                    c0_bytes = x.bytes;
                } else {
                    c1_bytes = x.bytes;
                }
            }
        }
        // 782 tiles of 32 blocks; both cards hold 6 target + 1 draft = 7 layers -> even stride S = 8
        expect(kplanned && c0_bytes == int64_t(782) * 8 * 8192 && c1_bytes == int64_t(782) * 8 * 8192,
               "KVM1 idx_f16 plans combined index summaries (f16) with 782 tiles (S=8 on both cards)");
        state_blob_head kh;
        kh.fmt          = int32_t(state_kv_fmt::q8);
        kh.draft_kv_fmt = int32_t(state_draft_kv_fmt::q8);
        kh.idx_fmt      = int32_t(state_idx_fmt::f16);
        kh.cells        = 262144;
        kh.n            = 100000;
        kh.n_points     = 2;
        kh.point[0]     = { 100000, 0x1111ull, 99999, 0, 0 };
        kh.point[1]     = { 6003, 0x2222ull, 6002, 0, 0 };  // pos % 4 != 0, index_n == pos - 1 (KVM1)
        const std::vector<uint8_t> kb = written(kh, ksecs);
        state_blob_head            kh2;
        std::vector<state_blob_sec> ks2;
        expect(state_blob_read(kb.data(), ktotal, kh2, ks2, err) && kh2.point[1].pos == 6003 &&
                   kh2.point[1].index_n == 6002 &&
                   state_blob_adopt_check(kh2, ks2, sk.plan_in(1, -1, 2), state_kv_fmt::q8, err,
                                          state_draft_kv_fmt::q8, state_idx_fmt::f16),
               "KVM1 blob with pos % 4 != 0 (6003) and index_n == pos - 1 adopts with matching Q8/F16 formats");
    }
    const slot_shapes other(131072, true);
    expect(!state_blob_adopt_check(h, secs, other.plan_in(1), state_kv_fmt::q8, err),
           "adopt refuses a blob from a slot of another capacity");
    const slot_shapes nodraft(262144, true, false);
    expect(!state_blob_adopt_check(h, secs, nodraft.plan_in(1), state_kv_fmt::q8, err),
           "adopt refuses a blob whose table is not this engine's plan (the draft is not reserved here)");

    std::vector<uint8_t>        b = written(h, secs);
    state_blob_head             h2;
    std::vector<state_blob_sec> s2;
    b[0] ^= 0xff;
    expect(!state_blob_read(b.data(), total, h2, s2, err), "a blob with another magic is refused");
    std::vector<state_blob_sec> swapped = secs;
    std::swap(swapped[0].offset, swapped[2].offset);
    const std::vector<uint8_t> b2 = written(h, swapped);
    expect(!state_blob_read(b2.data(), total, h2, s2, err), "a section table out of order is refused");
}

uint64_t key_of(const std::vector<int32_t> & t, int64_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int64_t i = 0; i < n; ++i) {
        for (int32_t b = 0; b < 4; ++b) {
            h = (h ^ ((uint32_t(t[size_t(i)]) >> (8 * b)) & 0xffu)) * 0x100000001b3ull;
        }
    }
    return h;
}

void restore_point_choice() {
    // a slot that read a 6,000-token prompt and answered it: its state at 6,040, its prompt-end checkpoint at 6,000
    std::vector<int32_t> slot(6040);
    for (size_t i = 0; i < slot.size(); ++i) {
        slot[i] = int32_t(1000 + i);
    }
    state_blob_head h;
    h.n        = 6040;
    h.n_points = 2;
    h.point[0] = { 6040, key_of(slot, 6040), 6040, 2, 0 };
    h.point[1] = { 6000, key_of(slot, 6000), 6000, 0, 0 };

    std::vector<int32_t> spliced = slot;  // BG2 spliced the answer back: the prompt extends the whole slot
    spliced.push_back(7);
    expect(state_blob_point(h, spliced.data(), int64_t(spliced.size()), int64_t(spliced.size()) - 1) == 0,
           "a follow-up that carries the generated answer reaches the state at n");
    std::vector<int32_t> rerendered(slot.begin(), slot.begin() + 6000);  // the template re-rendered the answer
    rerendered.insert(rerendered.end(), { 5, 6, 7, 8 });
    expect(state_blob_point(h, rerendered.data(), int64_t(rerendered.size()), int64_t(rerendered.size()) - 1) == 1,
           "a follow-up whose template re-renders the answer reaches the prompt-end restore point");
    std::vector<int32_t> other = slot;
    other[100] = -1;
    expect(state_blob_point(h, other.data(), int64_t(other.size()), int64_t(other.size())) == -1,
           "a prompt that differs before the prompt's end reaches no restore point");
    expect(state_blob_point(h, spliced.data(), int64_t(spliced.size()), 6020) == 1,
           "a restore point past the adoptable prefix (the prompt's first image) is not taken");

    const slot_shapes           s(262144, true);
    std::vector<state_blob_sec> secs;
    int64_t                     total = 0;
    std::string                 err;
    state_blob_plan(s.plan_in(100000), secs, total, err);
    bool rows_ok = true, tiles_ok = true;
    for (const state_blob_sec & x : secs) {
        if (x.cls < 0) {
            continue;
        }
        const char *          name = state_class_names()[size_t(x.cls)];
        const std::string &   part = s.find(name)->parts[size_t(x.part)].name;
        const state_part_mode m    = state_part_dump_mode(name, part);
        const int64_t         up   = state_sec_bytes_at(x, name, part, 262144, 60000);
        rows_ok  = rows_ok && (m != state_part_mode::rows || up == x.cap / 262144 * 60000);
        tiles_ok = tiles_ok && (m != state_part_mode::summary_tiles || up == int64_t(469) * 16384);
    }
    expect(rows_ok && tiles_ok,
           "an adopt at 60,000 of the blob's 100,000 rows uploads 60,000 rows and the 469 summary tiles that cover them");
}

std::shared_ptr<const std::vector<uint8_t>> blob_of(int64_t bytes) {
    return std::make_shared<const std::vector<uint8_t>>(size_t(bytes));
}

std::vector<int32_t> prompt(int32_t first, int64_t n) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        t[size_t(i)] = first + int32_t(i);
    }
    return t;
}

void budget_and_lru() {
    expect(state_cache_ceiling(-1, 100 * gib, uint64_t(30 * gib), 5 * gib) == 73 * gib,
           "the ceiling is MemAvailable less the PLE table and 2 GiB, plus the bytes the cache already holds");
    expect(state_cache_ceiling(8 * gib, 100 * gib, uint64_t(30 * gib), 5 * gib) == 8 * gib,
           "--cache-ram caps the ceiling");
    expect(state_cache_ceiling(-1, 20 * gib, uint64_t(30 * gib), 0) == 0,
           "a host whose PLE table takes MemAvailable leaves the cache no room");

    state_cache c;
    c.put(prompt(0, 2000), {2000}, blob_of(300 * mib));
    c.put(prompt(10, 2000), {2000}, blob_of(300 * mib));
    c.put(prompt(20, 2000), {2000}, blob_of(300 * mib));
    c.touch(prompt(0, 2000).data(), 2000);  // the oldest entry used again
    expect(c.make_room(400 * mib, gib) && c.size() == 2 && c.holds(prompt(0, 2000).data(), 2000) &&
               !c.holds(prompt(10, 2000).data(), 2000),
           "making room drops the least recently used entry, and a touched entry outlives an older untouched one");
    expect(!c.make_room(2 * gib, gib) && c.size() == 2, "a blob larger than the ceiling is refused and nothing is dropped");
    c.put(prompt(0, 2000), {2000}, blob_of(100 * mib));
    expect(c.size() == 2 && c.held_bytes() == 400 * mib, "keeping the same prompt again replaces its entry");
    expect(c.shed(50 * mib) == 300 * mib && c.size() == 1 && c.holds(prompt(0, 2000).data(), 2000),
           "the checkpoint pool's shed frees the least recently used entry first");
}

void prefix_choice() {
    state_cache                c;
    const std::vector<int32_t> conv = prompt(100, 9000);
    c.put(std::vector<int32_t>(conv.begin(), conv.begin() + 3000), { 3000 }, blob_of(mib));
    c.put(std::vector<int32_t>(conv.begin(), conv.begin() + 6000), { 6000, 4000 }, blob_of(mib));
    c.put(prompt(5, 7000), { 7000 }, blob_of(mib));
    state_pick e = c.deepest(conv.data(), 8999, 0);
    expect(e.e != nullptr && e.pos == 6000, "the deepest restore point the prompt carries is offered");
    e = c.deepest(conv.data(), 8999, 6000);
    expect(e.e == nullptr, "no restore point is offered when the slot already holds as much of the prompt");
    e = c.deepest(conv.data(), 5000, 0);
    expect(e.e != nullptr && e.pos == 4000 && e.e->tokens.size() == 6000,
           "a prompt that stops short of an entry's state at n reaches its earlier restore point");
    e = c.deepest(prompt(7, 9000).data(), 8999, 0);
    expect(e.e == nullptr, "an entry that is not a prefix of the prompt is not offered");
}

void capture_trigger() {
    using r = state_capture_reason;
    expect(!state_capture_due(r::release, 50000, false, false), "a turn's release never dumps (the state stays on the GPU)");
    expect(state_capture_due(r::reclaim, 1024, false, false), "a KV pool reclaim of 1,024 held tokens dumps");
    expect(state_capture_due(r::diverge, 50000, false, false), "a divergence that overwrites 50,000 held tokens dumps");
    expect(!state_capture_due(r::reclaim, 1023, false, false), "fewer than 1,024 held tokens are not worth a dump");
    expect(!state_capture_due(r::reclaim, 50000, true, false), "a prefix another slot still holds is not dumped");
    expect(!state_capture_due(r::diverge, 50000, false, true), "a prefix the cache already holds is not dumped again");
}

}  // namespace

bool state_cache_test() {
    failures = 0;
    blob_plan_at_fnfl_shapes();
    compact_against_upstream();
    pooled_slot_eligibility();
    adopt_refusals();
    restore_point_choice();
    budget_and_lru();
    prefix_choice();
    capture_trigger();
    std::printf("state-cache-test: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0;
}

}  // namespace fn::runtime
