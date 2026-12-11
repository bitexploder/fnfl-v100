#include "fn/runtime/state_blob.h"

#include "fn/kernels/qsa/qsa.h"

#include <algorithm>
#include <cstring>

namespace fn::runtime {

// F16P3 (s1): adapted from keberhart's fnfl-v100-draft-substitution s1 (5c73996, fn/runtime/state_blob.cpp): the
// section table and its checks; the checkpoint sections, the compact summaries and the table-equality adopt are new.

const std::vector<const char *> & state_class_names() {
    static const std::vector<const char *> names = {
        "target KV (K0)", "target index keys and summaries", "draft KV (F16)", "draft index (SP2)",
        "GDN state",      "convolution histories",
    };
    return names;
}

namespace {

// the part name's last word ("L10 K" ends in "K"; a bare "K" is not a row part)
bool last_word(const std::string & name, const char * w) {
    const size_t n = std::strlen(w);
    return name.size() > n && name[name.size() - n - 1] == ' ' && name.compare(name.size() - n, n, w) == 0;
}

int64_t align_up(int64_t v) {
    return (v + state_sec_align - 1) / state_sec_align * state_sec_align;
}

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

}  // namespace

state_part_mode state_part_dump_mode(const std::string & cls, const std::string & part) {
    if (cls == "GDN state" || cls == "convolution histories" || cls == "index key rings") {
        return state_part_mode::skip;  // the checkpoint section holds what a restore reads of them
    }
    if (last_word(part, "copy")) {
        return state_part_mode::skip;  // the draft indexer's weight copies belong to the load
    }
    if (last_word(part, "summaries") || part == "index summaries (f16)") {
        return state_part_mode::summary_tiles;
    }
    if (last_word(part, "K") || last_word(part, "V") || last_word(part, "keys") || last_word(part, "scales")) {
        return state_part_mode::rows;
    }
    return state_part_mode::whole;
}

int64_t state_summary_prefix(int64_t cap, int64_t cells, int64_t n) {
    const int64_t tile_cells = int64_t(fn::qsa::ratio) * fn::qsa::tile_blocks;
    const int64_t tiles      = ceil_div(cells / fn::qsa::ratio, fn::qsa::tile_blocks);
    if (tiles < 1 || cap % tiles != 0) {
        return -1;
    }
    return std::min(tiles, ceil_div(n, tile_cells)) * (cap / tiles);
}

int64_t state_blob_table_bytes(int32_t n_secs) {
    return align_up(int64_t(sizeof(state_blob_head)) + int64_t(n_secs) * int64_t(sizeof(state_blob_sec)));
}

bool state_blob_plan(const state_plan_in & in, std::vector<state_blob_sec> & secs, int64_t & total, std::string & err) {
    secs.clear();
    total = 0;
    const auto & names = state_class_names();
    if (in.cells < 1 || in.n < 1 || in.n > in.cells) {
        err = "state blob: " + std::to_string(in.n) + " rows outside 1 .. " + std::to_string(in.cells);
        return false;
    }
    if (in.classes.size() != names.size() || (!in.live.empty() && in.live.size() != names.size())) {
        err = "state blob: the class list is not state_class_names()'s";
        return false;
    }
    if (in.n_points < 1 || in.n_points > state_max_points) {
        err = "state blob: " + std::to_string(in.n_points) + " restore points";
        return false;
    }
    for (int32_t k = 0; k < in.n_points; ++k) {
        for (int32_t c = 0; c < 2; ++c) {
            const int64_t b = in.ck_bytes[size_t(k)][size_t(c)];
            if (b > 0) {
                secs.push_back({ state_sec_checkpoint, k, c, 0, b, b, 0 });
            }
        }
    }
    for (size_t i = 0; i < names.size(); ++i) {
        const model::buffer_class * bc = in.classes[i];
        if (bc == nullptr) {
            continue;
        }
        for (size_t p = 0; p < bc->parts.size(); ++p) {
            const state_part_mode mode = state_part_dump_mode(names[i], bc->parts[p].name);
            if (mode == state_part_mode::skip) {
                continue;
            }
            for (int32_t c = 0; c < 2; ++c) {
                const int64_t cap = bc->parts[p].bytes[c];
                if (cap <= 0) {
                    continue;
                }
                int64_t bytes = cap;
                if (mode == state_part_mode::rows) {
                    if (cap % in.cells != 0) {
                        err = std::string("state blob: ") + names[i] + " / " + bc->parts[p].name + " (" +
                              std::to_string(cap) + " bytes) is not whole rows of " + std::to_string(in.cells) + " cells";
                        return false;
                    }
                    bytes = cap / in.cells * in.n;
                } else if (mode == state_part_mode::summary_tiles) {
                    bytes = state_summary_prefix(cap, in.cells, in.n);
                    if (bytes < 0) {
                        err = std::string("state blob: ") + names[i] + " / " + bc->parts[p].name +
                              " is not whole summary tiles";
                        return false;
                    }
                }
                // F16P3 fix 1: a pooled part holds its mapped pages only; it travels when they cover the rows
                const int64_t live =
                    in.live.empty() || in.live[i].empty() ? cap : in.live[i][p][size_t(c)];
                if (live >= 0 && live < bytes) {
                    err = std::string("state blob: ") + names[i] + " / " + bc->parts[p].name + " card " +
                          std::to_string(c) + " holds " + std::to_string(live) + " bytes, the " +
                          std::to_string(in.n) + " rows need " + std::to_string(bytes);
                    return false;
                }
                if (bytes > 0) {
                    secs.push_back({ int32_t(i), int32_t(p), c, 0, cap, bytes, 0 });
                }
            }
        }
    }
    int64_t off = state_blob_table_bytes(int32_t(secs.size()));
    for (state_blob_sec & s : secs) {
        s.offset = off;
        off      = align_up(off + s.bytes);
    }
    total = off;
    return true;
}

int64_t state_sec_bytes_at(const state_blob_sec & s, const char * cls, const std::string & part, int64_t cells,
                           int64_t pos) {
    switch (state_part_dump_mode(cls, part)) {
        case state_part_mode::rows:
            return s.cap / cells * pos;
        case state_part_mode::summary_tiles:
            return state_summary_prefix(s.cap, cells, pos);
        case state_part_mode::whole:
            return s.bytes;
        case state_part_mode::skip:
            break;
    }
    return 0;
}

int32_t state_blob_point(const state_blob_head & head, const int32_t * tok, int64_t n_tok, int64_t n_max) {
    int32_t best = -1;
    for (int32_t k = 0; k < head.n_points && k < state_max_points; ++k) {
        const state_point & p = head.point[k];
        if (p.pos < 1 || p.pos > n_max || p.pos > n_tok || (best >= 0 && p.pos <= head.point[best].pos)) {
            continue;
        }
        // prefill.h token_key: FNV-1a over each token's four bytes
        uint64_t h = 0xcbf29ce484222325ull;
        for (int64_t i = 0; i < p.pos; ++i) {
            const uint32_t v = static_cast<uint32_t>(tok[i]);
            for (int32_t b = 0; b < 4; ++b) {
                h = (h ^ ((v >> (8 * b)) & 0xffu)) * 0x100000001b3ull;
            }
        }
        best = h == p.key ? k : best;
    }
    return best;
}

void state_blob_write(uint8_t * dst, const state_blob_head & head, const std::vector<state_blob_sec> & secs) {
    state_blob_head h = head;
    h.n_secs          = int32_t(secs.size());
    std::memcpy(dst, &h, sizeof h);
    if (!secs.empty()) {
        std::memcpy(dst + sizeof h, secs.data(), sizeof(state_blob_sec) * secs.size());
    }
}

bool state_blob_read(const uint8_t *               blob,
                     int64_t                       total,
                     state_blob_head &             head,
                     std::vector<state_blob_sec> & secs,
                     std::string &                 err) {
    secs.clear();
    if (blob == nullptr || total < int64_t(sizeof head)) {
        err = "state blob: shorter than its header";
        return false;
    }
    std::memcpy(&head, blob, sizeof head);
    if (head.magic != state_blob_magic || head.version != state_blob_version) {
        err = "state blob: not a state blob of this version";
        return false;
    }
    if (head.n_secs < 0 || head.n_secs > 4096 || total < state_blob_table_bytes(head.n_secs)) {
        err = "state blob: its table does not fit";
        return false;
    }
    if (head.cells < 1 || head.n < 1 || head.n > head.cells || head.n_points < 1 || head.n_points > state_max_points) {
        err = "state blob: n outside 1 .. cells, or no restore point";
        return false;
    }
    for (int32_t k = 0; k < head.n_points; ++k) {
        if (head.point[k].pos < 1 || head.point[k].pos > head.n || (k == 0 && head.point[k].pos != head.n)) {
            err = "state blob: restore point " + std::to_string(k) + " outside the rows";
            return false;
        }
    }
    secs.resize(size_t(head.n_secs));
    if (head.n_secs > 0) {
        std::memcpy(secs.data(), blob + sizeof head, sizeof(state_blob_sec) * secs.size());
    }
    int64_t prev = state_blob_table_bytes(head.n_secs);
    for (const state_blob_sec & s : secs) {
        if (s.bytes < 0 || s.offset < prev || s.offset % state_sec_align != 0 || s.offset + s.bytes > total) {
            err = "state blob: a section is not aligned, in order and inside the blob";
            return false;
        }
        prev = s.offset + s.bytes;
    }
    return true;
}

bool state_blob_adopt_check(const state_blob_head &             head,
                            const std::vector<state_blob_sec> & secs,
                            state_plan_in                       in,
                            state_kv_fmt                        fmt,
                            std::string &                       err,
                            state_draft_kv_fmt                  draft_kv_fmt,
                            state_idx_fmt                       idx_fmt) {
    if (head.fmt != int32_t(fmt)) {
        err = "state blob: dumped in KV format " + std::to_string(head.fmt) + ", this engine's is " +
              std::to_string(int32_t(fmt));
        return false;
    }
    if (head.draft_kv_fmt != int32_t(draft_kv_fmt)) {
        err = "state blob: dumped in draft KV format " + std::to_string(head.draft_kv_fmt) + ", this engine's is " +
              std::to_string(int32_t(draft_kv_fmt));
        return false;
    }
    if (head.idx_fmt != int32_t(idx_fmt)) {
        err = "state blob: dumped in index summary format " + std::to_string(head.idx_fmt) + ", this engine's is " +
              std::to_string(int32_t(idx_fmt));
        return false;
    }
    if (head.cells != in.cells) {
        err = "state blob: a slot of " + std::to_string(head.cells) + " cells into one of " + std::to_string(in.cells);
        return false;
    }
    in.n        = head.n;
    in.n_points = head.n_points;
    std::vector<state_blob_sec> want;
    int64_t                     total = 0;
    if (!state_blob_plan(in, want, total, err)) {
        return false;
    }
    if (want.size() != secs.size()) {
        err = "state blob: " + std::to_string(secs.size()) + " sections, this engine plans " +
              std::to_string(want.size());
        return false;
    }
    for (size_t k = 0; k < want.size(); ++k) {
        const state_blob_sec & a = want[k];
        const state_blob_sec & b = secs[k];
        if (a.cls != b.cls || a.part != b.part || a.card != b.card || a.cap != b.cap || a.bytes != b.bytes) {
            err = "state blob: section " + std::to_string(k) + " differs from this engine's plan (class " +
                  std::to_string(b.cls) + " part " + std::to_string(b.part) + " card " + std::to_string(b.card) + ")";
            return false;
        }
    }
    return true;
}

}  // namespace fn::runtime
