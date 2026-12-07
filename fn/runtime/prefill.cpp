#include "fn/runtime/prefill.h"

#include "fn/kernels/head/head.h"
#include "fn/kernels/ple/ple.h"
#include "fn/model/pass.h"
#include "fn/model/state.h"
#include "fn/xchg/slow.h"

#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace fn::runtime {

namespace {

constexpr int32_t E = ple_input; // 2,560 PLE input values a row
constexpr int64_t gdn_bytes = int64_t(model::gdn_heads_card) * model::gdn_head_dim * model::gdn_head_dim * 4;
// ME11: a checkpoint's GDN layer holds one bank and one record set's capacity (5 steps)
constexpr int64_t rec_set_bytes = model::gdn_record_bytes / 2;
constexpr int64_t rec_step_bytes = model::gdn_record_step_bytes;
constexpr int64_t conv_bytes = int64_t(model::gdn_conv_channels_card) * model::gdn_conv_history * 4;
constexpr int64_t ple_hist_bytes = fn::ple::hist_version_floats * 4;
constexpr int64_t carry_bytes = int64_t(4) * 1280 * 4;
static_assert(pf_chunk_rows == model::prefill_stage_rows, "a staging slot holds one chunk");
static_assert(pf_chunk_rows == 2 * pf_half_rows && pf_chunk_rows <= pf_span, "FC-PF3's chunk and halves");
static_assert(pf_split_rows <= pf_half_rows && pf_cached_split_rows <= pf_half_rows && pf_half_rows % 64 == 0,
              "a split chunk's halves");
static_assert(pf_half_rows % pf_slice_rows == 0 && pf_span % pf_slice_rows == 0, "slices tile the halves");

using clk = std::chrono::steady_clock;

bool fail(std::string & err, const std::string & what) {
    err = what;
    return false;
}

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e != cudaSuccess) {
        err = std::string("prefill: ") + what + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

double since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

bool check_prompt_rows(model::prompt_path & path, const model::prompt_chunk & chunk, target & t, std::string & err) {
    const char * check = std::getenv("FNFL_TEST_PREFILL_ROWS");
    if (check == nullptr || check[0] != '1' || check[1] != '\0' || chunk.rows < 2) return true;
    const int32_t rows = std::min(chunk.rows, 16);
    const int32_t first = chunk.rows - rows;
    const char * trace = std::getenv("FNFL_TEST_PREFILL_TRACE");
    std::vector<int32_t> tested;
    for (int32_t i = first; i < chunk.rows; i += fn::head::max_rows) {
        const int32_t tile = std::min(fn::head::max_rows, chunk.rows - i);
        int32_t batched[fn::head::max_rows] = {};
        if (!path.head_input(chunk, i, tile, err) || !t.prompt_greedy(tile, batched, err)) return false;
        if (trace != nullptr && trace[0] == '1' && trace[1] == '\0') {
            tested.insert(tested.end(), batched, batched + tile);
        }
        for (int32_t j = 0; j < tile; ++j) {
            int32_t scalar = -1;
            if (!path.head_input(chunk, i + j, 1, err) || !t.test_prompt_greedy(1, &scalar, err)) return false;
            if (batched[j] != scalar) {
                return fail(err, "prefill head: batched and scalar greedy disagree at row " + std::to_string(i + j));
            }
        }
    }
    fprintf(stderr, "FNFL prefill head test: %d batched greedy IDs match scalar\n", rows);
    if (!tested.empty()) {
        std::string line = "FNFL prefill head trace: " + std::to_string(chunk.start + first);
        for (int32_t id : tested) line += " " + std::to_string(id);
        fprintf(stderr, "%s\n", line.c_str());
    }
    return true;
}

} // namespace

uint64_t token_key(const int32_t * tok, int64_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(tok[i]);
        for (int32_t b = 0; b < 4; ++b) {
            h = (h ^ ((v >> (8 * b)) & 0xffu)) * 0x100000001b3ull;
        }
    }
    return h;
}

checkpoint_book::checkpoint_book(int32_t owners, int32_t per_owner)
    : owners_(std::max(owners, 1)), per_(std::max(per_owner, 1)), e_(size_t(owners_) * size_t(per_)) {
    for (size_t i = 0; i < e_.size(); ++i) {
        e_[i].owner = static_cast<int32_t>(i / size_t(per_));
    }
}

int32_t checkpoint_book::slot_for(int64_t pos, int32_t owner) const {
    if (!owned(owner)) {
        return -1;
    }
    const int32_t lo = owner * per_;
    int32_t at = -1, end = -1, empty = -1, oldest = lo;
    for (int32_t i = lo; i < lo + per_; ++i) {
        const pf_checkpoint & c = e_[size_t(i)];
        if (c.pos == pos) {
            at = i;
        }
        if (c.pos >= 0 && c.pos % pf_span != 0) {
            end = i;
        }
        if (c.pos < 0 && empty < 0) {
            empty = i;
        }
        if (c.age < e_[size_t(oldest)].age) {
            oldest = i;
        }
    }
    if (at >= 0) {
        return at;
    }
    if (pos % pf_span != 0 && end >= 0) {
        return end; // the keep rule: one prompt-end checkpoint, the newest
    }
    return empty >= 0 ? empty : oldest;
}

void checkpoint_book::record(int32_t slot, int64_t pos, uint64_t key, int32_t owner) {
    if (slot < 0 || slot >= entries() || slot / per_ != owner) {
        return;
    }
    pf_checkpoint & c = e_[size_t(slot)];
    c.pos = pos;
    c.key = key;
    c.age = next_age_++;
}

int32_t checkpoint_book::latest(int64_t n, int32_t owner) const {
    if (!owned(owner)) {
        return -1;
    }
    int32_t best = -1;
    for (int32_t i = owner * per_; i < (owner + 1) * per_; ++i) {
        const pf_checkpoint & c = e_[size_t(i)];
        if (c.pos >= 0 && c.pos <= n && (best < 0 || c.pos > e_[size_t(best)].pos)) {
            best = i;
        }
    }
    return best;
}

void checkpoint_book::drop(int32_t slot) {
    if (slot >= 0 && slot < entries()) {
        e_[size_t(slot)].pos = -1;
        e_[size_t(slot)].key = 0;
        e_[size_t(slot)].age = 0;
    }
}

void checkpoint_book::drop_after(int64_t n, int32_t owner) {
    for (int32_t i = owned(owner) ? owner * per_ : 0; owned(owner) && i < (owner + 1) * per_; ++i) {
        if (e_[size_t(i)].pos > n) {
            drop(i);
        }
    }
}

void checkpoint_book::clear() {
    for (int32_t i = 0; i < entries(); ++i) {
        drop(i);
    }
}

void checkpoint_book::clear_owner(int32_t owner) {
    drop_after(-1, owner);
}

int32_t checkpoint_book::count() const {
    int32_t n = 0;
    for (const pf_checkpoint & c : e_) {
        n += c.pos >= 0 ? 1 : 0;
    }
    return n;
}

int32_t checkpoint_book::count_owner(int32_t owner) const {
    int32_t n = 0;
    for (int32_t i = owned(owner) ? owner * per_ : 0; owned(owner) && i < (owner + 1) * per_; ++i) {
        n += e_[size_t(i)].pos >= 0 ? 1 : 0;
    }
    return n;
}

int32_t choose_checkpoint(checkpoint_book &            book,
                          const std::vector<int32_t> & all,
                          int64_t                      n_reuse,
                          int32_t                      owner,
                          const image_rows *           images) {
    // at least the last token is processed, so its logits exist (FC-PF1's rule for nothing new)
    const int64_t keep = std::min<int64_t>(n_reuse, static_cast<int64_t>(all.size()) - 1);
    int32_t slot = -1;
    while (keep > 0 && (slot = book.latest(keep, owner)) >= 0) {
        const int64_t p = book.at(slot).pos;
        if (book.at(slot).key == (images != nullptr ? images->key(all.data(), p) : token_key(all.data(), p))) {
            return slot;
        }
        book.drop(slot); // its prefix is not the prompt's
    }
    return -1;
}

prefiller::~prefiller() {
    join();
    for (int32_t c = 0; c < 2 && m_ != nullptr; ++c) {
        cudaSetDevice(m_->device[c]);
        for (int32_t s = 0; s < 2; ++s) {
            if (uploaded_[s][c] != nullptr) {
                cudaEventDestroy(static_cast<cudaEvent_t>(uploaded_[s][c]));
            }
            if (read_[s][c] != nullptr) {
                cudaEventDestroy(static_cast<cudaEvent_t>(read_[s][c]));
            }
            if (half_[s][c] != nullptr) {
                cudaEventDestroy(static_cast<cudaEvent_t>(half_[s][c]));
            }
        }
        if (copy_[c] != nullptr) {
            cudaStreamSynchronize(static_cast<cudaStream_t>(copy_[c]));
            cudaStreamDestroy(static_cast<cudaStream_t>(copy_[c]));
        }
        for (void *& e : uev_[c]) {
            if (e != nullptr) {
                cudaEventDestroy(static_cast<cudaEvent_t>(e));
                e = nullptr;
            }
        }
    }
    for (float *& h : host_) {
        if (h != nullptr) {
            cudaFreeHost(h);
            h = nullptr;
        }
    }
    if (lane_host_ != nullptr) {
        cudaFreeHost(lane_host_);
        lane_host_ = nullptr;
    }
}

bool prefiller::init(target & t, model::model & m, std::string & err) {
    m_ = &m;
    const model::reserved_class * ck = m.state_class("prefill checkpoints (PF1)");
    const model::reserved_class * st = m.state_class("prefill staging (PF1)");
    // BG3: the checkpoint class holds each slot's book (model::prefill_checkpoints_per_slot entries a slot)
    const int32_t per_slot = model::prefill_checkpoints_per_slot(m.n_cells);
    const int32_t n_owner = std::max(m.n_slots, 1);
    if (ck == nullptr || st == nullptr || (int64_t)ck->plan.parts.size() != int64_t(n_owner) * per_slot ||
        st->plan.parts.size() != 2) {
        return fail(err, "prefill: the checkpoint and staging classes (PF1) are not reserved (" +
                             std::to_string(n_owner) + " slots x " + std::to_string(per_slot) + " checkpoints)");
    }
    book_ = checkpoint_book(n_owner, per_slot);
    ck_.assign(size_t(n_owner) * size_t(per_slot), std::array<uint8_t *, 2>{nullptr, nullptr});
    ck_gdn_steps_.assign(ck_.size(), 0);
    model::state_params sp;
    sp.ple_conv_kernel = m.ple_conv_kernel;
    sp.ple_ngram = m.ple_ngram;
    sp.win    = m.win;  // TTTS1: the box's GDN layers, its PLE history (layer 1) and the draft's carry (the head)
    ck_bytes_ = model::checkpoint_bytes(sp);
    if (ck_bytes_ != m.win.gdn_layers() * (gdn_bytes + rec_set_bytes + conv_bytes) +
                         (m.win.ple() ? ple_hist_bytes : 0) + (m.win.head ? carry_bytes : 0)) {
        return fail(err, "prefill: a checkpoint's size is not the PLE history's and the GDN states' (FC-ST1)");
    }
    for (int32_t c = 0; c < 2; ++c) {
        for (int32_t i = 0; i < int32_t(ck_.size()); ++i) {
            ck_[size_t(i)][size_t(c)] = ck->part_ptr(i, c);
            if (ck_[size_t(i)][size_t(c)] == nullptr || ck->plan.parts[size_t(i)].bytes[c] != ck_bytes_) {
                return fail(err, "prefill: checkpoint " + std::to_string(i) + " is not reserved on card " +
                                     std::to_string(c));
            }
        }
        for (int32_t s = 0; s < 2; ++s) {
            if (m.single && c == 1) {
                dev_[s][1] = dev_[s][0];
                continue;
            }
            // the staging part is pf_chunk_rows x 2,560 F32, 256-byte aligned (state.cpp)
            dev_[s][c] = reinterpret_cast<float *>(st->part_ptr(s, c));
            if (dev_[s][c] == nullptr || st->plan.parts[s].bytes[c] < int64_t(pf_chunk_rows) * E * 4) {
                return fail(err, "prefill: staging slot " + std::to_string(s) + " is not reserved");
            }
        }
        cudaStream_t s = nullptr;
        if (!cuda_ok(cudaSetDevice(m.device[c]), "device", err) ||
            !cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "copy stream", err)) {
            return false;
        }
        copy_[c] = s;
        for (int32_t k = 0; k < 2; ++k) {
            cudaEvent_t a = nullptr, b = nullptr, h = nullptr;
            if (!cuda_ok(cudaEventCreateWithFlags(&a, cudaEventDisableTiming), "event", err) ||
                !cuda_ok(cudaEventCreateWithFlags(&b, cudaEventDisableTiming), "event", err) ||
                !cuda_ok(cudaEventCreateWithFlags(&h, cudaEventDisableTiming), "event", err)) {
                return false;
            }
            uploaded_[k][c] = a;
            read_[k][c] = b;
            half_[k][c] = h;
        }
        // MUP2: the units' timing events (a step's unit boundaries on each card's compute stream)
        for (void *& e : uev_[c]) {
            cudaEvent_t ev = nullptr;
            if (!cuda_ok(cudaEventCreate(&ev), "unit event", err)) {
                return false;
            }
            e = ev;
        }
    }
    for (float *& h : host_) {
        void * p = nullptr;
        if (!cuda_ok(cudaHostAlloc(&p, size_t(pf_chunk_rows) * E * 4, cudaHostAllocPortable), "pinned staging", err)) {
            return false;
        }
        h = static_cast<float *>(p);
    }
    // PB1: the bulk path (its arena, the replicas filled card to card, its copy streams and events)
    pp_                       = std::make_unique<model::prompt_path>();
    model::pass_card *  pc[2] = { &t.card(0), &t.card(1) };
    model::draft_card * dc[2] = { t.draft_on() ? &t.draft(0) : nullptr, t.draft_on() ? &t.draft(1) : nullptr };
    const model::expert_service * x = t.card(0).c.ex_service;
    if (x != nullptr && x->helper_cpus() != nullptr) {
        helper_cpus_ = *x->helper_cpus();
    }
    return pp_->init(m, pc, dc, err);
}

bool prefiller::set_options(int32_t short_read, int32_t chunk_rows, std::string & err) {
    if (short_read < 0 || short_read > pf_chunk_rows || chunk_rows < 256 || chunk_rows > pf_chunk_rows ||
        chunk_rows % 256 != 0) {
        return fail(err, "prefill: a short read outside 0 .. 8,192 or a chunk outside 256 .. 8,192 in 256s");
    }
    short_read_ = short_read;
    chunk_rows_ = chunk_rows;
    return true;
}

void prefiller::loan_spans(const std::vector<pf_chunk> & plan, std::vector<model::byte_span> & out) const {
    int32_t rows[2] = {0, 0};
    for (size_t k = 0; k < plan.size(); ++k) {
        rows[k % 2] = std::max(rows[k % 2], plan[k].rows);
    }
    for (int32_t sl = 0; sl < 2; ++sl) {
        for (int32_t c = 0; c < (m_->single ? 1 : 2) && rows[sl] > 0; ++c) {
            out.push_back({dev_[sl][c], int64_t(rows[sl]) * E * 4});
        }
    }
    if (bulk_) {
        pp_->arena_spans(out);
    }
}

bool prefiller::loan_check(std::string & err) {
    const model::expert_service * x = pp_ != nullptr ? pp_->service() : nullptr;
    if (x == nullptr || !x->prompt_lent()) {
        const std::vector<model::byte_span> none;
        return x == nullptr || pp_->loan_check(none, err);
    }
    // the largest chunk in both staging slots, the arena laid out for it (MX3: the cached one-half bound)
    std::vector<pf_chunk> two(2);
    two[0].rows = two[1].rows = chunk_rows_;
    if (!pp_->layout(chunk_rows_, pf_max_half(chunk_rows_, legacy_ ? pf_split_rows : pf_cached_split_rows), err)) {
        return false;
    }
    std::vector<model::byte_span> spans;
    loan_spans(two, spans);
    return pp_->loan_check(spans, err);
}

// ME3: a known-token short read: forced target rounds of at most five rows (the windows, through the expert service
// like decode, no prompt buffer and no loan), each followed by the draft's catch-up, stopping at every multiple of
// 8,192 for its checkpoint as the bulk path does; the handoff state as the forced path's
bool prefiller::run_short(target & t, pf_run_stats & s, std::string & err) {
    model::expert_service * x = t.card(0).c.ex_service;
    struct marker {
        model::expert_service * x;
        ~marker() { x->set_short_read(false); }
    } mk{x};
    x->set_short_read(true);
    round_result r;
    const int64_t to = s.to;
    while (t.slot().u > 0) {
        const int32_t B = pf_short_rows(t.slot().n, t.slot().u);
        if (!t.forced(B, r, err)) {
            return false;
        }
        ++s.rounds;
        if (t.draft_on()) {
            if (!t.draft_catchup(B, r, err)) {
                return false;
            }
            ++s.catchups;
        }
        const int64_t pos = t.slot().n;
        if (checkpoint_due(pos, to) && !t.images().cuts(pos)) {  // VIS1: none inside an image
            const int32_t slot = book_.slot_for(pos, t.slot_index());
            if (!save(t, slot, err)) {
                book_.drop(slot);
                return false;
            }
            book_.record(slot, pos, t.prompt_key(tok_.data(), pos), t.slot_index());
            ++s.checkpoints;
        }
    }
    const ledger & e = t.slot();
    if (e.n != to || e.u != 0 || !e.retained || e.o != 0 || (t.draft_on() && t.draft_n() != to)) {
        return fail(err, "prefill: the short read's handoff state is not N = L, U = 0, retained, O = 0 and the draft "
                         "at N");
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "checkpoints", err)) {
            return false;
        }
    }
    return true;
}

bool prefiller::gather_rows(const ple_params & p, const uint8_t * table, const std::vector<int32_t> & tok,
                            int64_t start, int32_t rows, float * e, std::string & err) {
    if (table == nullptr || e == nullptr || start < 0 || rows < 1 || start + rows > static_cast<int64_t>(tok.size())) {
        return fail(err, "prefill gather: rows outside the tokens");
    }
    // every group's pages are hinted before the first gather (the reads queue together); then the groups are
    // gathered. Each group is a decode round's call: the rows are the decode path's bitwise (the indices take a row's
    // predecessors from the tokens, whichever group they fall in)
    std::vector<int32_t> idx(size_t(rows) * ple_heads);
    for (int32_t g = 0; g < rows; g += pf_slice_rows) {
        const int32_t n = std::min(pf_slice_rows, rows - g);
        const int64_t pos = start + g;
        int32_t n_ranges = 0;
        if (!ple_indices(p, tok.data(), pos, tok.data() + pos, n, idx.data() + size_t(g) * ple_heads)) {
            return fail(err, "prefill gather: PLE indices at " + std::to_string(pos));
        }
        if (!ple_prefetch(p, table, idx.data() + size_t(g) * ple_heads, n, n_ranges, err)) {
            return false;
        }
    }
    for (int32_t g = 0; g < rows; g += pf_slice_rows) {
        const int32_t n = std::min(pf_slice_rows, rows - g);
        if (!ple_gather(p, table, idx.data() + size_t(g) * ple_heads, n, e + size_t(g) * E)) {
            return fail(err, "prefill gather: PLE gather at " + std::to_string(start + g));
        }
    }
    return true;
}

uint64_t pf_helper_affinity(const std::vector<int32_t> & cpus, bool apply) {
    if (!cpus.empty() && apply) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (const int32_t cpu : cpus) {
            CPU_SET(cpu, &set);
        }
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    cpu_set_t got;
    CPU_ZERO(&got);
    uint64_t mask = 0;
    if (pthread_getaffinity_np(pthread_self(), sizeof(got), &got) == 0) {
        for (int32_t cpu = 0; cpu < 64; ++cpu) {
            mask |= CPU_ISSET(cpu, &got) ? uint64_t(1) << cpu : 0;
        }
    }
    return mask;
}

void prefiller::start_gather(const ple_params & p, int32_t s, const pf_chunk & c, const std::vector<int32_t> * tok) {
    gathered_.store(false, std::memory_order_relaxed);
    gather_ok_ = false;
    gather_err_.clear();
    gather_tok_ = tok != nullptr ? tok : &tok_;
    gather_ = std::thread([this, &p, s, c] {
        // ME3: the helpers' mask (expert_service::helper_cpus), not the decode thread's CPU this thread inherits; the
        // mask read back either way (ME3's base arm keeps the inherited one)
        gather_mask_ = pf_helper_affinity(helper_cpus_, !legacy_);
        const auto t0 = clk::now();
        gather_ok_ = gather_rows(p, m_->ple_table, *gather_tok_, c.start, c.rows, host_[s], gather_err_);
        gather_s_ = since(t0);
        gathered_.store(true, std::memory_order_release);
    });
}

void prefiller::join() {
    if (gather_.joinable()) {
        gather_.join();
    }
}

bool prefiller::upload(int32_t s, int32_t rows, std::string & err) {
    for (int32_t c = 0; c < (m_->single ? 1 : 2); ++c) {
        cudaStream_t cs = static_cast<cudaStream_t>(copy_[c]);
        // the device slot's last readers (the rounds of the chunk two back) complete before it is overwritten
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(read_[s][c]), 0), "wait readers", err) ||
            !cuda_ok(cudaMemcpyAsync(dev_[s][c], host_[s], size_t(rows) * E * 4, cudaMemcpyHostToDevice, cs),
                     "staging upload", err) ||
            !cuda_ok(cudaEventRecord(static_cast<cudaEvent_t>(uploaded_[s][c]), cs), "record upload", err)) {
            return false;
        }
    }
    return true;
}

bool prefiller::save(target & t, int32_t slot, std::string & err) {
    if (slot < 0 || size_t(slot) >= ck_.size()) {
        return fail(err, "prefill: checkpoint entry " + std::to_string(slot) + " (the slot's book)");
    }
    const uint32_t cur = t.slot().cur; // version 0 is slot cur (SR1)
    // ME11: the committed GDN matrix is the selector's bank with its k live records; both are copied with k
    const uint32_t gsel = t.slot().gdn;
    const int64_t bank = fn::round::gdn_bank(gsel), set = fn::round::gdn_set(gsel);
    const int32_t steps = fn::round::gdn_steps(gsel);
    ck_gdn_steps_[size_t(slot)] = steps;
    for (int32_t c = 0; c < 2; ++c) {
        model::pass_card & p = t.card(c);
        cudaStream_t s = static_cast<cudaStream_t>(t.stream(c));
        uint8_t * q = ck_[size_t(slot)][size_t(c)];
        int64_t off = 0;
        int32_t gdn = 0;
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err)) {
            return false;
        }
        for (const model::layer_state & st : p.s) {
            if (st.gdn == nullptr) {
                continue;
            }
            ++gdn;
            if (!cuda_ok(cudaMemcpyAsync(q + off, reinterpret_cast<const uint8_t *>(st.gdn) + bank * gdn_bytes,
                                         size_t(gdn_bytes), cudaMemcpyDefault, s),
                         "checkpoint GDN state", err) ||
                (steps > 0 &&
                 !cuda_ok(cudaMemcpyAsync(q + off + gdn_bytes,
                                          reinterpret_cast<const uint8_t *>(st.rec) + set * rec_set_bytes,
                                          size_t(steps * rec_step_bytes), cudaMemcpyDefault, s),
                          "checkpoint GDN records", err)) ||
                !cuda_ok(cudaMemcpyAsync(q + off + gdn_bytes + rec_set_bytes,
                                         reinterpret_cast<const uint8_t *>(st.conv) + cur * conv_bytes,
                                         size_t(conv_bytes), cudaMemcpyDefault, s),
                         "checkpoint GDN history", err)) {
                return false;
            }
            off += gdn_bytes + rec_set_bytes + conv_bytes;
        }
        if (gdn != m_->win.gdn_layers() ||
            (p.ple_hist != nullptr &&
             !cuda_ok(cudaMemcpyAsync(q + off, reinterpret_cast<const uint8_t *>(p.ple_hist) + cur * ple_hist_bytes,
                                      size_t(ple_hist_bytes), cudaMemcpyDefault, s),
                      "checkpoint PLE history", err))) {
            return err.empty() ? fail(err, "prefill: not the window's GDN layers") : false;
        }
        off += p.ple_hist != nullptr ? ple_hist_bytes : 0;  // TTTS1: the PLE history is the front's
        if (t.draft_on() &&
            !cuda_ok(cudaMemcpyAsync(q + off, t.draft(c).carry_prev, size_t(carry_bytes), cudaMemcpyDefault, s),
                     "checkpoint retained carry", err)) {
            return false;
        }
    }
    return true;
}

bool prefiller::load(target & t, int32_t slot, std::string & err) {
    if (slot < 0 || size_t(slot) >= ck_.size()) {
        return fail(err, "prefill: checkpoint entry " + std::to_string(slot) + " (the slot's book)");
    }
    const uint32_t cur = t.slot().cur; // 0 after rewind
    const int32_t steps =
        ck_gdn_steps_[size_t(slot)]; // ME11: into bank 0 and set 0 (target::restored sets the selector)
    for (int32_t c = 0; c < 2; ++c) {
        model::pass_card & p = t.card(c);
        cudaStream_t s = static_cast<cudaStream_t>(t.stream(c));
        const uint8_t * q = ck_[size_t(slot)][size_t(c)];
        int64_t off = 0;
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err)) {
            return false;
        }
        for (const model::layer_state & st : p.s) {
            if (st.gdn == nullptr) {
                continue;
            }
            if (!cuda_ok(cudaMemcpyAsync(st.gdn, q + off, size_t(gdn_bytes), cudaMemcpyDefault, s),
                         "restore GDN state", err) ||
                (steps > 0 && !cuda_ok(cudaMemcpyAsync(st.rec, q + off + gdn_bytes, size_t(steps * rec_step_bytes),
                                                       cudaMemcpyDefault, s),
                                       "restore GDN records", err)) ||
                !cuda_ok(cudaMemcpyAsync(reinterpret_cast<uint8_t *>(st.conv) + cur * conv_bytes,
                                         q + off + gdn_bytes + rec_set_bytes, size_t(conv_bytes), cudaMemcpyDefault, s),
                         "restore GDN history", err)) {
                return false;
            }
            off += gdn_bytes + rec_set_bytes + conv_bytes;
        }
        if (p.ple_hist != nullptr &&
            !cuda_ok(cudaMemcpyAsync(reinterpret_cast<uint8_t *>(p.ple_hist) + cur * ple_hist_bytes, q + off,
                                     size_t(ple_hist_bytes), cudaMemcpyDefault, s),
                     "restore PLE history", err)) {
            return false;
        }
        off += p.ple_hist != nullptr ? ple_hist_bytes : 0;
        if ((t.draft_on() &&
             !cuda_ok(cudaMemcpyAsync(t.draft(c).carry_prev, q + off, size_t(carry_bytes), cudaMemcpyDefault, s),
                      "restore retained carry", err)) ||
            !cuda_ok(cudaStreamSynchronize(s), "restore", err)) {
            return false;
        }
    }
    return true;
}

bool prefiller::checkpoint_now(target & t, std::string & err) {
    const ledger & l = t.slot();
    if (l.n < 1) {
        return fail(err, "checkpoint_now: nothing processed");
    }
    const int32_t slot = book_.slot_for(l.n, t.slot_index());
    if (!save(t, slot, err)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "checkpoint", err)) {
            return false;
        }
    }
    book_.record(slot, l.n, t.prompt_key(l.tok.data(), l.n), t.slot_index());
    return true;
}

bool prefiller::begin(target & t, const std::vector<int32_t> & all, int64_t n_reuse, int64_t & from,
                      std::string & err) {
    from = 0;
    if (all.empty() || n_reuse < 0) {
        return fail(err, "prefill: no tokens");
    }
    const int32_t owner = t.slot_index(); // MU1: the slot's checkpoints only
    const int32_t slot  = choose_checkpoint(book_, all, n_reuse, owner, t.images().empty() ? nullptr : &t.images());
    if (slot < 0) {
        book_.clear_owner(owner);
        if (!t.reset(err)) {
            return false;
        }
        t.set_prompt(all);
        return true;
    }
    const int64_t c = book_.at(slot).pos;
    if (!t.rewind(err) || !load(t, slot, err) || !t.restored(c, all, ck_gdn_steps_[size_t(slot)], err)) {
        book_.clear_owner(owner); // the slot's state is unknown
        return false;
    }
    book_.drop_after(c, owner); // the re-prefill rewrites the state past c
    from = c;
    return true;
}

bool prefiller::stage_decode_chunk(target & t, const std::vector<int32_t> & suffix, bool draft, std::string & err) {
    const auto & l = t.slot();
    const int32_t rows = static_cast<int32_t>(suffix.size()) + 1;
    if (m_->single || m_->kv_host || m_->pool != nullptr || !m_->win.whole() || !t.images().empty() ||
        t.card(0).c.ex_service != nullptr || busy_[0] >= 0 || l.u != 1 || l.pending < 0 ||
        t.draft_n() != l.n || rows > 64) {
        return fail(err, "shadow burst: unsupported slot or geometry");
    }
    std::vector<int32_t> tokens(l.tok);
    tokens.insert(tokens.end(), suffix.begin(), suffix.end());
    join();
    model::pass_card * cards[2] = {&t.card(0), &t.card(1)};
    model::draft_card * drafts[2] = {&t.draft(0), &t.draft(1)};
    pp_->bind(cards, drafts);
    cont_job_[0] = -1;
    dev_tag_job_[0] = -1;
    if (!gather_rows(t.ple(), m_->ple_table, tokens, l.n, rows, host_[0], err) || !upload(0, rows, err)) return false;
    for (int32_t c = 0; c < 2; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamWaitEvent(static_cast<cudaStream_t>(t.stream(c)),
                      static_cast<cudaEvent_t>(uploaded_[0][c]), 0), "shadow upload", err)) return false;
    }
    model::prompt_chunk chunk;
    chunk.seq = seq_++;
    chunk.start = l.n;
    chunk.rows = chunk.half[0] = rows;
    chunk.tok = tokens.data() + l.n;
    chunk.e[0] = dev_[0][0];
    chunk.e[1] = dev_[0][1];
    chunk.draft = draft;
    if (!pp_->run_start(l.cur, err) || !pp_->chunk(chunk, err)) return false;
    for (int32_t c = 0; c < 2; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "shadow forward", err)) return false;
    }
    if (!pp_->check_errors(err)) return false;
    return true;
}

bool prefiller::publish_decode_trial(target & t, const std::vector<int32_t> & output, std::string & err) {
    if (output.empty() || output.size() > 64) return fail(err, "burst publish: invalid output size");
    model::prompt_chunk chunk;
    chunk.rows = static_cast<int32_t>(output.size());
    return pp_->publish(chunk, err) && t.commit_decode_prefix(output, 1, err);
}

bool prefiller::replay_decode_prefix(target & t, const std::vector<int32_t> & output, std::string & err) {
    if (output.empty()) return fail(err, "burst replay: no decided output");
    const std::vector<int32_t> suffix(output.begin(), output.end() - 1);
    return stage_decode_chunk(t, suffix, true, err) && publish_decode_trial(t, output, err);
}

bool prefiller::shadow_scores(target & t, const std::vector<int32_t> & proposal, std::vector<int32_t> & ids,
                              std::string & err, bool prepare_draft) {
    if (!stage_decode_chunk(t, proposal, prepare_draft, err)) return false;
    model::prompt_chunk chunk;
    const int32_t rows = chunk.rows = static_cast<int32_t>(proposal.size()) + 1;
    ids.resize(rows);
    for (int32_t r = 0; r < rows; r += fn::head::max_rows) {
        const int32_t tile = std::min(rows - r, fn::head::max_rows);
        if (!pp_->head_input(chunk, r, tile, err) || !t.prompt_greedy(tile, ids.data() + r, err)) return false;
    }
    return true;
}

bool prefiller::run(target & t, pf_run_stats * st, std::string & err, const prefill_progress & progress) {
    const auto t0 = clk::now();
    const ledger & l = t.slot();
    const int64_t from = l.n, to = static_cast<int64_t>(l.tok.size());
    if (from >= to || l.u != to - from) {
        return fail(err, "prefill: no unprocessed prompt rows (N " + std::to_string(from) + ", L " +
                             std::to_string(to) + ")");
    }
    if (t.draft_on() && t.draft_n() != from) {
        return fail(err, "prefill: the draft is not at N before the prompt");
    }
    if (busy_[0] >= 0) {
        return fail(err, "prefill: slot " + std::to_string(busy_[0]) + "'s chunk is in progress in the main arena");
    }
    {
        // MU1: the prompt path runs this slot's chunks (one slot: the same frame as at init)
        model::pass_card * pc[2] = {&t.card(0), &t.card(1)};
        model::draft_card * dc[2] = {t.draft_on() ? &t.draft(0) : nullptr, t.draft_on() ? &t.draft(1) : nullptr};
        pp_->bind(pc, dc);
        cont_job_[0] = -1; // the run's run_start rebuilds the arena's predecessor and history
        dev_tag_job_[0] = dev_tag_job_[1] = -1;
    }
    // ME3: a known-token short read (with the expert service, not the base arm): no staging, arena or loan. MX3: with
    // the expert service (not the base arm) a chunk of at most 4,096 rows runs as one half (the ring and its routing)
    model::expert_service * const xs = t.card(0).c.ex_service;
    const int32_t split = xs != nullptr && !legacy_ ? pf_cached_split_rows : pf_split_rows;
    const std::vector<pf_chunk> plan = plan_chunks(from, to, legacy_ ? pf_chunk_rows : chunk_rows_, split);
    tok_ = l.tok;
    pf_run_stats local;
    pf_run_stats & s = st != nullptr ? *st : local;
    s = pf_run_stats();
    s.from = from;
    s.to = to;
    s.t0             = t0;
    // VIS1: image rows read on the bulk prompt path only (the short read's and the forced path's rounds take no planes)
    const bool img   = t.images().any_image(from, to);
    if (img && !bulk_) {
        return fail(err, "prefill: image rows on the forced path (the bulk path reads images)");
    }
    if (!img && pf_short_read(from, to, short_read_, xs != nullptr, legacy_)) {
        s.short_read = true;
        const bool ok = run_short(t, s, err);
        s.wall_s      = since(t0);
        s.ready_s     = ok ? s.wall_s : -1;
        return ok;
    }
    // the staging thread is joined on every exit
    struct joiner {
        prefiller * p;
        ~joiner() { p->join(); }
    } jn{this};
    const ple_params & pp = t.ple();
    // ME2b: one card with the expert cache lends PF1's staging and PB1's arena to the pool between prompts. Borrowed
    // here, before their first write (the staging upload below, run_bulk's run_start); returned after the last reader
    // (the head input, the forced path's rounds and draft catch-up, the staging copies): on success below, on every
    // other exit by the guard after the failure path has drained the streams (prompt_hold drains the device again)
    struct holder {
        model::prompt_path * pp;
        bool on = false;
        ~holder() {
            std::string e;
            if (on && !pp->hold(false, e)) {
                std::fprintf(stderr, "prefill: the prompt region was not returned: %s\n", e.c_str());
            }
        }
    } hd{ pp_.get() };
    // ME3: the sized loan: with a lent region the arena laid out for the plan's largest chunk and half (a prefix of
    // the arena), then the spans the prompt writes (its staging slots' rows, the layout) borrowed before the first
    // writer (the staging upload below, run_bulk's run_start); the base arm borrows the whole region at the full
    // layout. Nothing lent: the zone's staging only
    std::vector<model::byte_span> spans;
    const bool lent = xs != nullptr && xs->prompt_lent();
    if (lent) {
        int32_t rc = 0, rh = 0;
        for (const pf_chunk & ch : plan) {
            rc = std::max(rc, ch.rows);
            rh = std::max({rh, ch.half[0], ch.half[1]});
        }
        if (legacy_) {
            rc = pf_chunk_rows;
            rh = pf_half_rows;
        }
        if (!pp_->layout(rc, rh, err)) {
            return false;
        }
        loan_spans(plan, spans);
    }
    s.layout_rows = pp_->layout_rows();
    s.layout_half = pp_->layout_half();
    s.loan_span_bytes = lent && legacy_ ? -1 : 0;
    for (const model::byte_span & x : spans) {
        s.loan_span_bytes += lent && !legacy_ ? x.bytes : 0;
    }
    // ME4: a run of one-half chunks stages through the ring (prompt_plan.h); one with a two-half chunk, the layer buffers.
    // MX3: the ring is sized by the run's largest chunk
    if (xs != nullptr) {
        bool one = true;
        int32_t rc = 0;
        for (const pf_chunk & ch : plan) {
            one = one && ch.half[1] == 0;
            rc = std::max(rc, ch.rows);
        }
        xs->set_prompt_ring(one && bulk_ && !legacy_ ? rc : 0);
    }
    if (!pp_->hold(true, err, lent && legacy_ ? nullptr : &spans)) {
        return false;
    }
    hd.on = true;
    for (int32_t c = 0; c < 2; ++c) {
        for (int32_t k = 0; k < 2; ++k) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaEventSynchronize(static_cast<cudaEvent_t>(uploaded_[k][c])), "host slot", err)) {
                return false;
            }
        }
    }
    if (m_->win.ple()) {  // TTTS1: the PLE rows are the front's; a back stage stages none
        start_gather(pp, 0, plan[0]);
        join();
        if (!gather_ok_) {
            return fail(err, gather_err_);
        }
        if (!upload(0, plan[0].rows, err)) {
            return false;
        }
    }
    s.bulk        = bulk_;
    const bool ok = bulk_ ? run_bulk(t, s, plan, progress, t0, err) : run_forced(t, s, plan, progress, err);
    s.helper_mask = gather_mask_;
    if (ok) {
        hd.on = false;
        if (!pp_->hold(false, err)) {
            return false;
        }
        s.wall_s  = since(t0);
        s.ready_s = s.wall_s;
        return true;
    }
    s.wall_s = since(t0);
    // a failure: both cards drained before the caller decides the slot's fate (the joiner joins the staging thread)
    for (int32_t c = 0; c < 2; ++c) {
        cudaSetDevice(m_->device[c]);
        cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c)));
        cudaStreamSynchronize(static_cast<cudaStream_t>(copy_[c]));
    }
    return false;
}

bool prefiller::run_forced(target &                      t,
                           pf_run_stats &                s,
                           const std::vector<pf_chunk> & plan,
                           const prefill_progress &      progress,
                           std::string &                 err) {
    const int64_t      from = s.from, to = s.to;
    const ple_params & pp = t.ple();
    round_result r;
    for (size_t k = 0; k < plan.size(); ++k) {
        const pf_chunk & ch = plan[k];
        const int32_t sl = static_cast<int32_t>(k % 2);
        pf_chunk_stats cs;
        cs.c = ch;
        cs.gather_s  = gather_s_;
        bool next_up = k + 1 >= plan.size();
        if (!next_up) {
            // the next chunk's pinned slot is free once its last upload (the chunk before this one) completed
            for (int32_t c = 0; c < 2; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaEventSynchronize(static_cast<cudaEvent_t>(uploaded_[1 - sl][c])), "host slot", err)) {
                    return false;
                }
            }
            start_gather(pp, 1 - sl, plan[k + 1]);
        }
        const auto tc = clk::now();
        for (int32_t c = 0; c < 2; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaStreamWaitEvent(static_cast<cudaStream_t>(t.stream(c)),
                                             static_cast<cudaEvent_t>(uploaded_[sl][c]), 0),
                         "wait staging", err)) {
                return false;
            }
        }
        int32_t row = 0;
        for (int32_t h = 0; h < 2; ++h) {
            const int32_t end = row + ch.half[h];
            while (row < end) {
                // FC-PF3's boundary, Stage 1: the decode pass over a slice of the half
                const int32_t B = std::min(pf_slice_rows, end - row);
                const float * e[2] = {dev_[sl][0] + size_t(row) * E, dev_[sl][1] + size_t(row) * E};
                if (!t.forced_staged(B, e, r, err)) {
                    return false;
                }
                ++s.rounds;
                if (t.draft_on()) {
                    if (!t.draft_catchup(B, r, err)) {
                        return false;
                    }
                    ++s.catchups;
                }
                row += B;
                if (!next_up && gathered_.load(std::memory_order_acquire)) {
                    join();
                    if (!gather_ok_ || !upload(1 - sl, plan[k + 1].rows, err)) {
                        return gather_ok_ ? false : fail(err, gather_err_);
                    }
                    next_up = true;
                }
            }
            for (int32_t c = 0; c < 2 && ch.half[h] > 0; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(
                        cudaEventRecord(static_cast<cudaEvent_t>(half_[h][c]), static_cast<cudaStream_t>(t.stream(c))),
                        "record half", err)) {
                    return false;
                }
            }
        }
        for (int32_t c = 0; c < 2; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(
                    cudaEventRecord(static_cast<cudaEvent_t>(read_[sl][c]), static_cast<cudaStream_t>(t.stream(c))),
                    "record readers", err)) {
                return false;
            }
        }
        const int64_t pos = ch.start + ch.rows;
        if (t.slot().n != pos || (t.draft_on() && t.draft_n() != pos)) {
            return fail(err,
                        "prefill: chunk at " + std::to_string(ch.start) + " did not end at " + std::to_string(pos));
        }
        if (checkpoint_due(pos, to) && !t.images().cuts(pos)) {  // VIS1: none inside an image
            const int32_t slot = book_.slot_for(pos, t.slot_index());
            if (!save(t, slot, err)) {
                book_.drop(slot);
                return false;
            }
            book_.record(slot, pos, t.prompt_key(tok_.data(), pos), t.slot_index());
            cs.checkpoint = slot;
            ++s.checkpoints;
        }
        cs.compute_s = since(tc);
        if (!next_up) {
            const auto tw = clk::now();
            join();
            if (!gather_ok_ || !upload(1 - sl, plan[k + 1].rows, err)) {
                return gather_ok_ ? false : fail(err, gather_err_);
            }
            cs.stall_s = since(tw); // the next chunk's rows were not staged by this chunk's end: the wait for them
        }
        s.chunks.push_back(cs);
        if (progress && k + 1 < plan.size() && !progress(from, pos, to)) {
            // stopped: the chunk's rounds and checkpoint finish before the caller forgets the slot's state
            for (int32_t c = 0; c < 2; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "stop", err)) {
                    return false;
                }
            }
            s.stopped = pos;
            return fail(err, "prefill: stopped at " + std::to_string(pos));
        }
    }
    // the handoff (FC-PF2): every prompt row processed, the last one's logits retained, the draft at N
    const ledger & e = t.slot();
    if (e.n != to || e.u != 0 || !e.retained || e.o != 0 || (t.draft_on() && t.draft_n() != to)) {
        return fail(err, "prefill: the handoff state is not N = L, U = 0, retained, O = 0 and the draft at N");
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "checkpoints", err)) {
            return false;
        }
    }
    return true;
}

bool prefiller::run_bulk(target & t, pf_run_stats & s, const std::vector<pf_chunk> & plan,
                         const prefill_progress & progress, clk::time_point t0, std::string & err) {
    const int32_t nc = m_->single ? 1 : 2;
    const int64_t from = s.from, to = s.to;
    const ple_params & pp = t.ple();
    if (!pp_->run_start(t.slot().cur, err)) {
        return false;
    }
    model::prompt_chunk last;
    for (size_t k = 0; k < plan.size(); ++k) {
        const pf_chunk & ch = plan[k];
        const int32_t    sl = static_cast<int32_t>(k % 2);
        pf_chunk_stats   cs;
        cs.c         = ch;
        cs.gather_s = gather_s_;
        const bool ple     = m_->win.ple();  // TTTS1: a back stage stages no PLE rows
        bool       next_up = k + 1 >= plan.size() || !ple;
        if (!next_up) {
            for (int32_t c = 0; c < nc; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaEventSynchronize(static_cast<cudaEvent_t>(uploaded_[1 - sl][c])), "host slot", err)) {
                    return false;
                }
            }
            start_gather(pp, 1 - sl, plan[k + 1]);
        }
        const auto tc = clk::now();
        for (int32_t c = 0; c < nc && ple; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaStreamWaitEvent(static_cast<cudaStream_t>(t.stream(c)),
                                             static_cast<cudaEvent_t>(uploaded_[sl][c]), 0),
                         "wait staging", err)) {
                return false;
            }
        }
        model::prompt_chunk pc;
        pc.index   = static_cast<int64_t>(k);
        pc.seq     = seq_++;
        pc.start   = ch.start;
        pc.rows    = ch.rows;
        pc.half[0] = ch.half[0];
        pc.half[1] = ch.half[1];
        pc.tok     = tok_.data() + ch.start;
        pc.e[0]    = dev_[sl][0];
        pc.e[1]    = dev_[sl][1];
        pc.draft   = t.draft_on();
        pc.more    = k + 1 < plan.size();
        // MUP1 piece 5: rotary positions are cells plus the slot's offset; VIS1: the image ledger's planes and rows
        if (!chunk_positions(t, 0, pc, false, err)) return false;
        const char * trial_mode = std::getenv("FNFL_TEST_DISCARD_BURST");
        const bool sweep = trial_mode && std::string(trial_mode) == "sweep";
        if (trial_mode && (sweep || (trial_mode[0] == '1' && trial_mode[1] == '\0')) && pc.start > 0 &&
            !m_->single && !m_->kv_host && t.card(0).c.ex_service == nullptr && m_->win.whole() && t.images().empty()) {
          for (int32_t width : {16, 32, 64, 128, 256}) {
            if (width > pc.rows || (!sweep && width != 16)) break;
            const auto trial_start = clk::now();
            model::prompt_chunk trial = pc;
            trial.rows = trial.half[0] = width;
            trial.half[1] = 0;
            trial.more = false;
            std::vector<int32_t> tokens(pc.tok, pc.tok + width);
            // Disturb the forward pass. PLE input is intentionally left staged for the real chunk;
            // this throwaway path tests isolation, not greedy decisions on the mutated input.
            tokens[width / 2] = tokens[width / 2] == 0 ? 1 : 0;
            trial.tok = tokens.data();
            if (!pp_->chunk(trial, err)) return false;
            for (int32_t c = 0; c < 2; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "trial join", err)) {
                    return false;
                }
            }
            if (!pp_->check_errors(err)) return false;
            const double forward_ms = since(trial_start) * 1e3;
            if (sweep) {
                for (int32_t r = 0; r < width; r += fn::head::max_rows) {
                    const int32_t tile = std::min(width - r, fn::head::max_rows);
                    int32_t ids[fn::head::max_rows];
                    if (!pp_->head_input(trial, r, tile, err) || !t.prompt_greedy(tile, ids, err)) return false;
                }
            }
            const double scored_ms = since(trial_start) * 1e3;
            // No prompt_commit or publish: committed selectors and MTP carry are still the
            // original ones. Rebuild the arena; replay overwrites speculative suffix cells.
            if (!pp_->run_start(t.slot().cur, err)) return false;
            pc.seq = seq_++;
            fprintf(stderr, "FNFL discard burst test: start %lld; rows %d; forward %.3f ms; scored %.3f ms; total %.3f ms\n",
                    static_cast<long long>(pc.start), width, forward_ms, scored_ms, since(trial_start) * 1e3);
          }
        }
        if (!t.prompt_begin(err) || !chunk_window(t, *pp_, pc, err)) {
            return false;
        }
        for (int32_t c = 0; c < nc; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(
                    cudaEventRecord(static_cast<cudaEvent_t>(read_[sl][c]), static_cast<cudaStream_t>(t.stream(c))),
                    "record readers", err)) {
                return false;
            }
        }
        // the chunk's end: both cards joined, then its errors, then its publication (nothing published on a failure)
        for (int32_t c = 0; c < nc; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "chunk join", err)) {
                return false;
            }
        }
        s.last_join_s    = since(t0);
        if (!pp_->check_errors(err) || !t.prompt_commit(ch.rows, model::prompt_last_version(pc), err) ||
            !pp_->publish(pc, err) || (m_->win.head && !check_prompt_rows(*pp_, pc, t, err))) {
            return false;
        }
        ++s.rounds;
        const int64_t pos = ch.start + ch.rows;
        if (t.slot().n != pos || (t.draft_on() && t.draft_n() != pos)) {
            return fail(err,
                        "prefill: chunk at " + std::to_string(ch.start) + " did not end at " + std::to_string(pos));
        }
        if (checkpoint_due(pos, to) && !t.images().cuts(pos)) {  // VIS1: none inside an image
            const int32_t slot = book_.slot_for(pos, t.slot_index());
            if (!save(t, slot, err)) {
                book_.drop(slot);
                return false;
            }
            book_.record(slot, pos, t.prompt_key(tok_.data(), pos), t.slot_index());
            cs.checkpoint = slot;
            ++s.checkpoints;
        }
        cs.compute_s = since(tc);
        if (!next_up) {
            const auto tw = clk::now();
            join();
            if (!gather_ok_ || !upload(1 - sl, plan[k + 1].rows, err)) {
                return gather_ok_ ? false : fail(err, gather_err_);
            }
            cs.stall_s = since(tw);
        }
        s.chunks.push_back(cs);
        last = pc;
        if (progress && k + 1 < plan.size() && !progress(from, pos, to)) {
            // stopped (BG1): the chunk's publication and checkpoint finish before the caller forgets the slot's state
            for (int32_t c = 0; c < 2; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "stop", err)) {
                    return false;
                }
            }
            s.stopped = pos;
            return fail(err, "prefill: stopped at " + std::to_string(pos));
        }
    }
    // the handoff (FC-PF2): the last row's head (its logits retained), every row processed, the draft at N; TTTS1: a
    // front stage's ledger only (the head is the back's)
    if (m_->win.head ? !pp_->head_input(last, err) || !t.prompt_head(err) : !t.front_prompt_handoff(err)) {
        return false;
    }
    const ledger & e = t.slot();
    if (e.n != to || e.u != 0 || !e.retained || e.o != 0 || (t.draft_on() && t.draft_n() != to)) {
        return fail(err, "prefill: the handoff state is not N = L, U = 0, retained, O = 0 and the draft at N");
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "checkpoints", err)) {
            return false;
        }
    }
    return true;
}

bool prefiller::chunk_window(target & t, model::prompt_path & pp, model::prompt_chunk & c, std::string & err) {
    const model::window & w = m_->win;
    if (w.lo == 0 && w.head) {
        // the whole model (or split-test's one-box window): one chunk as before
        return w.whole() ? pp.chunk(c, err) :
                           pp.chunk_begin(c, err) && pp.chunk_layers(c, w.lo, w.hi + 1, err) && pp.chunk_end(c, err);
    }
    if (stage_ == nullptr) {
        return fail(err, "prefill: a split stage without its crossing (set_stage)");
    }
    if (!pp.chunk_begin(c, err) || (w.lo > 0 && !stage_->in(t, pp, c, err)) ||
        !pp.chunk_layers(c, w.lo, w.hi + 1, err)) {
        return false;
    }
    return w.head ? pp.chunk_end(c, err) : stage_->out(t, pp, c, err);
}

// ---- MU1: the multi-slot engine's resumable reads ----

bool prefiller::init_lane(target & t, std::string & err) {
    const model::reserved_class * st = m_->state_class("other-reader staging (MU1)");
    if (st == nullptr || m_->state_class("other-reader arena (MU1)") == nullptr) {
        return fail(err, "prefill: the other-reader lane's classes are not reserved (MU1)");
    }
    for (int32_t c = 0; c < 2; ++c) {
        lane_dev_[c] = reinterpret_cast<float *>(st->part_ptr(0, c));
        if (lane_dev_[c] == nullptr || st->plan.parts[0].bytes[c] < int64_t(model::lane_rows) * E * 4) {
            return fail(err, "prefill: the other-reader lane's staging is not reserved");
        }
    }
    void * h = nullptr;
    if (!cuda_ok(cudaHostAlloc(&h, size_t(model::lane_rows) * E * 4, cudaHostAllocPortable), "lane staging", err)) {
        return false;
    }
    lane_host_ = static_cast<float *>(h);
    pp2_ = std::make_unique<model::prompt_path>();
    model::pass_card * pc[2] = {&t.card(0), &t.card(1)};
    model::draft_card * dc[2] = {t.draft_on() ? &t.draft(0) : nullptr, t.draft_on() ? &t.draft(1) : nullptr};
    return pp2_->init(*m_, pc, dc, err, "other-reader arena (MU1)", model::lane_rows, model::lane_half_rows);
}

int32_t prefiller::lane_rows(int32_t lane) const {
    return lane == 0 ? chunk_rows_ : lane == 1 && pp2_ != nullptr ? model::lane_rows : 0;
}

bool prefiller::resident(target & t) const {
    return m_->pool != nullptr && !m_->single && !m_->kv_host && t.card(0).c.ex_service == nullptr;
}

int32_t prefiller::staged(int64_t id, int64_t chunk) const {
    for (int32_t k = 0; k < 2; ++k) {
        if (dev_tag_job_[k] == id && dev_tag_chunk_[k] == chunk) {
            return k;
        }
    }
    return -1;
}

bool prefiller::pump(std::string & err) {
    if (!gather_.joinable() || !gathered_.load(std::memory_order_acquire)) {
        return true;
    }
    join();
    const int32_t sl = gather_slot_;
    const int64_t job = gather_tag_job_, chunk = gather_tag_chunk_;
    gather_tag_job_ = gather_tag_chunk_ = -1;
    if (job < 0 || !gather_ok_ || sl == live_stage_) {
        return true; // forgotten or failed (the chunk's start gathers again and reports a failure)
    }
    if (!upload(sl, gather_rows_, err)) {
        return false;
    }
    dev_tag_job_[sl] = job;
    dev_tag_chunk_[sl] = chunk;
    return true;
}

bool prefiller::prefetch(target & t, const pf_job * now, const pf_job * next, std::string & err) {
    // SSF1: the PLE host prefetch never waits by design; a slow one is a trace line
    const auto   t0 = clk::now();
    const bool   ok = prefetch_rows(t, now, next, err);
    const double s  = since(t0);
    if (fn::xchg::slow::due(s)) {
        fn::xchg::slow::line("read prefetch", s, "next slot " + std::to_string(next != nullptr ? next->slot : -1));
    }
    return ok;
}

bool prefiller::prefetch_rows(target & t, const pf_job * now, const pf_job * next, std::string & err) {
    if (!resident(t)) {
        return true;
    }
    want_job_ = next != nullptr ? next->id : 0; // job ids start at 1: 0 follows nobody
    if (!pump(err)) {
        return false;
    }
    if (next == nullptr || !next->live || next->short_read) {
        return true;
    }
    // the job's next chunk: after the one in progress; after the one about to start when it follows itself
    size_t k = next->group >= 0 ? next->chunk + 1 : next->chunk;
    if (next == now && next->group < 0 &&
        (staged(next->id, int64_t(k)) >= 0 || (gather_tag_job_ == next->id && gather_tag_chunk_ == int64_t(k)))) {
        ++k;
    }
    if (k >= next->plan.size() || next->plan[k].rows > chunk_rows_ || staged(next->id, int64_t(k)) >= 0 ||
        (gather_tag_job_ == next->id && gather_tag_chunk_ == int64_t(k)) || gather_.joinable()) {
        return true; // nothing to stage, staged, being gathered, or the staging thread busy (a later call)
    }
    // the slot: not the lane-0 chunk's in progress, not the one holding the current turn's chunk about to start; an
    // empty one first
    const int32_t keep =
        now != nullptr && now->live && now->group < 0 ? staged(now->id, int64_t(now->chunk)) : int32_t(-1);
    int32_t sl = -1;
    for (int32_t s = 0; s < 2; ++s) {
        if (s != live_stage_ && s != keep && (sl < 0 || (dev_tag_job_[sl] >= 0 && dev_tag_job_[s] < 0))) {
            sl = s;
        }
    }
    if (sl < 0) {
        return true;
    }
    for (int32_t c = 0; c < 2; ++c) {
        // the pinned slot's last upload completed (never a wait here: a later call)
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err)) {
            return false;
        }
        const cudaError_t q = cudaEventQuery(static_cast<cudaEvent_t>(uploaded_[sl][c]));
        if (q == cudaErrorNotReady) {
            return true;
        }
        if (!cuda_ok(q, "host slot", err)) {
            return false;
        }
    }
    // the device slot's old rows are no longer staged: its next upload replaces them
    dev_tag_job_[sl] = dev_tag_chunk_[sl] = -1;
    start_gather(t.ple(), sl, next->plan[k], &next->tok);
    gather_tag_job_ = next->id;
    gather_tag_chunk_ = int64_t(k);
    gather_slot_ = sl;
    gather_rows_ = next->plan[k].rows;
    return true;
}

void prefiller::forget_job(int64_t id) {
    if (gather_tag_job_ == id) {
        join(); // the staging thread reads the job's tokens
        gather_tag_job_ = gather_tag_chunk_ = -1;
    }
    for (int32_t k = 0; k < 2; ++k) {
        if (dev_tag_job_[k] == id) {
            dev_tag_job_[k] = dev_tag_chunk_[k] = -1;
        }
    }
}

bool prefiller::job_start(target &      t,
                          pf_job &      j,
                          int32_t       layers,
                          pf_mode       mode,
                          bool          budgeted,
                          double        budget_ms,
                          std::string & err) {
    const auto       t0 = clk::now();
    const pf_chunk & ch = j.plan[j.chunk];
    const int32_t lane = busy_[0] < 0 && ch.rows <= lane_rows(0)                      ? 0
                         : busy_[1] < 0 && pp2_ != nullptr && ch.rows <= lane_rows(1) ? 1
                                                                                      : -1;
    if (lane < 0) {
        return fail(err, "prefill: no lane free for slot " + std::to_string(j.slot) + "'s chunk of " +
                             std::to_string(ch.rows) + " rows (lane 0: slot " + std::to_string(busy_[0]) +
                             ", lane 1: slot " + std::to_string(busy_[1]) + ")");
    }
    if (layers < 1 || layers > fn::n_layer) {
        return fail(err, "prefill: a layer group of " + std::to_string(layers) + " layers");
    }
    model::prompt_path & pp = lane == 0 ? *pp_ : *pp2_;
    model::pass_card * pc[2] = {&t.card(0), &t.card(1)};
    model::draft_card * dc[2] = {t.draft_on() ? &t.draft(0) : nullptr, t.draft_on() ? &t.draft(1) : nullptr};
    pp.bind(pc, dc);
    const ple_params & pl = t.ple();
    const float * e[2] = {nullptr, nullptr};
    // MXMU1: with the expert service each chunk takes and returns its own loan (job_hold, job_release); on one card the
    // lent region holds PF1's staging and PB1's arena, which the pool refills between chunks
    model::expert_service * const xs = t.card(0).c.ex_service;
    const bool lent = xs != nullptr && xs->prompt_lent();
    const bool res = resident(t);
    if (!m_->win.ple()) {
        // TTTS1: a back stage stages no PLE rows (the chunk's e is unread)
        e[0]    = dev_[0][0];
        e[1]    = dev_[0][1];
        j.stage = -1;
    } else if (lane == 0) {
        // the running gather (another job's next chunk, or this one's): finished before its slots are reused. FMU1
        // (resident TP): only this chunk's gather is waited for; another job's keeps running into its own slot (a
        // finished one is uploaded and tagged)
        if (!res || (gather_tag_job_ == j.id && gather_tag_chunk_ == int64_t(j.chunk))) {
            join();
        } else if (!pump(err)) {
            return false;
        }
        const bool joined_mine = gather_tag_job_ == j.id && gather_tag_chunk_ == int64_t(j.chunk) && gather_ok_;
        int32_t d = staged(j.id, int64_t(j.chunk));
        bool up = false;
        if (d < 0 && joined_mine) {
            d = gather_slot_; // its rows are in host_[d]
            up = true;
        } else if (d < 0) {
            // FMU1: not the running gather's slot, nor (when free) the one staged for the job to follow
            d = !res                                                   ? 0
                : gather_.joinable()                                   ? 1 - gather_slot_
                : dev_tag_job_[0] >= 0 && dev_tag_job_[0] == want_job_ ? 1
                                                                       : 0;
            for (int32_t c = 0; c < 2; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaEventSynchronize(static_cast<cudaEvent_t>(uploaded_[d][c])), "host slot", err)) {
                    return false;
                }
            }
            if (!gather_rows(pl, m_->ple_table, j.tok, ch.start, ch.rows, host_[d], err)) {
                return false;
            }
            up = true;
        }
        // the loan before the staging slot's upload: no write enters the lent region while it is not held
        if ((xs != nullptr && !job_hold(t, pp, ch, d, j, err)) || (up && !upload(d, ch.rows, err))) {
            return false;
        }
        dev_tag_job_[d] = j.id;
        dev_tag_chunk_[d] = int64_t(j.chunk);
        if (!res || joined_mine) {
            gather_tag_job_ = gather_tag_chunk_ = -1;
        }
        for (int32_t c = 0; c < 2; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaStreamWaitEvent(static_cast<cudaStream_t>(t.stream(c)),
                                             static_cast<cudaEvent_t>(uploaded_[d][c]), 0),
                         "wait staging", err)) {
                return false;
            }
            e[c] = dev_[d][c];
        }
        j.stage = d;
    } else {
        // the lane's one staging slot: its last reader (the lane's previous chunk) completed at that chunk's end.
        // FMU1 (resident TP): rows P staged in a main-lane slot are copied on the cards (the slot's readers recorded)
        const int32_t d = res ? staged(j.id, int64_t(j.chunk)) : int32_t(-1);
        if (d < 0 && !gather_rows(pl, m_->ple_table, j.tok, ch.start, ch.rows, lane_host_, err)) {
            return false;
        }
        for (int32_t c = 0; c < 2; ++c) {
            cudaStream_t s = static_cast<cudaStream_t>(t.stream(c));
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                (d < 0 &&
                 !cuda_ok(cudaMemcpyAsync(lane_dev_[c], lane_host_, size_t(ch.rows) * E * 4, cudaMemcpyHostToDevice, s),
                          "lane staging upload", err)) ||
                (d >= 0 &&
                 (!cuda_ok(cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(uploaded_[d][c]), 0), "wait staging", err) ||
                  !cuda_ok(
                      cudaMemcpyAsync(lane_dev_[c], dev_[d][c], size_t(ch.rows) * E * 4, cudaMemcpyDeviceToDevice, s),
                      "lane staging copy", err) ||
                  !cuda_ok(cudaEventRecord(static_cast<cudaEvent_t>(read_[d][c]), s), "record readers", err)))) {
                return false;
            }
            e[c] = lane_dev_[c];
        }
        if (d >= 0) {
            dev_tag_job_[d] = dev_tag_chunk_[d] = -1;
        }
        j.stage = -1;
    }
    const double staging_s = since(t0);
    // the lane's arena holds this job's predecessor and PLE history only when its last chunk there was this job's
    // previous one; otherwise they are rebuilt from the slot's committed state (run_start, both cards drained). MXMU1:
    // a lent arena is the pool's between chunks, so every chunk rebuilds them
    if (lent || cont_job_[lane] != j.id || cont_pos_[lane] != ch.start) {
        for (int32_t c = 0; c < 2; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "run start", err)) {
                return false;
            }
        }
        if (!pp.run_start(t.slot().cur, err)) {
            return false;
        }
    }
    cont_job_[lane] = -1; // a chunk in progress: its arena is no continuation until the chunk's end
    if (!t.prompt_begin(err)) {
        return false;
    }
    // SSF1: the chunk's start (PLE staging, then the arena's run start) as a trace line when slow; its gather ahead
    // below never waits on more than the pinned slot's upload
    const double start_s = since(t0);
    if (fn::xchg::slow::due(start_s)) {
        fn::xchg::slow::line("read chunk start", start_s,
                             "slot " + std::to_string(j.slot) + " chunk " + std::to_string(j.chunk) + " lane " +
                                 std::to_string(lane) + ": PLE staging " + std::to_string(staging_s) +
                                 " s, run start " + std::to_string(start_s - staging_s) + " s");
    }
    model::prompt_chunk & c = j.pc;
    c = model::prompt_chunk();
    c.index = static_cast<int64_t>(j.chunk);
    c.seq = seq_++;
    c.start = ch.start;
    c.rows = ch.rows;
    c.half[0] = ch.half[0];
    c.half[1] = ch.half[1];
    c.tok = j.tok.data() + ch.start;
    c.e[0] = e[0];
    c.e[1] = e[1];
    c.draft = t.draft_on();
    // MUP1 piece 5: rotary positions are cells plus the slot's offset; VIS1: the image ledger's planes and rows
    if (!chunk_positions(t, lane, c, true, err)) {
        return false;
    }
    // MXMU1: the loan ends with the chunk, so nothing is staged ahead for the next one
    c.more = xs == nullptr && j.chunk + 1 < j.plan.size();
    j.lane = lane;
    j.group = 0;
    // FMU1 (resident TP): the chunk's geometry by mode (pf_mode); else MU1's groups of `layers` layers. TTTS1: over the
    // window's layers. MUP2: writers mode with a budget runs units, (layer, sublayer, piece) and the end; the pieces
    // chosen here from the budget where the chunk's layers start (the whole model or the front), else from the crossing
    // (the back). Writers mode without a budget keeps FMU1's 1-layer groups: the split's back runs a reader that has no
    // writers (the server's shared mode, the leader's interleaved chunk) that way, as before MUP2
    const int32_t n_win     = m_->win.hi - m_->win.lo + 1;
    j.units                 = res && mode == pf_mode::writers && budgeted;
    j.layers    = !res || mode == pf_mode::shared ? std::min(layers, n_win) : mode == pf_mode::lone ? n_win : 1;
    j.end_group = res && mode == pf_mode::writers;
    // (TEST: test_piece_rows sets the pieces in every mode, so a lone or shared read runs them too)
    if ((j.units || piece_rows_test_ != 0) && m_->win.lo == 0) {
        bool          below = false;
        const int32_t r     = choose_piece_rows(ch, budget_ms, below);
        // PRD1 item 12: serving's floor is on the pieces made (the test's sizes are correctness cases only)
        if (!model::prompt_set_pieces(c, r, err, piece_rows_test_ != 0 ? 0 : pf_piece_floor_rows)) {
            return false;
        }
        j.below_floor = j.below_floor || below;
    }
    j.groups    = j.units ? units_of(j) : (n_win + j.layers - 1) / j.layers + (j.end_group ? 1 : 0);
    busy_[lane] = j.slot;
    if (lane == 0) {
        live_stage_ = j.stage;
    }
    // FMU1 (resident TP): only while this job is the one to follow its turn (prefetch), and not over a running gather
    // (it stages another job's chunk in the other slot)
    const bool ahead = !res || ((want_job_ < 0 || want_job_ == j.id) && !gather_.joinable());
    if (lane == 0 && m_->win.ple() && j.chunk + 1 < j.plan.size() && ahead &&
        !(gather_tag_job_ == j.id && gather_tag_chunk_ == int64_t(j.chunk + 1))) {
        // the job's next chunk's rows gathered on the staging thread while this chunk computes (run_bulk's pipeline)
        const int32_t sl = 1 - j.stage;
        for (int32_t k = 0; k < 2; ++k) {
            if (!cuda_ok(cudaSetDevice(m_->device[k]), "device", err) ||
                !cuda_ok(cudaEventSynchronize(static_cast<cudaEvent_t>(uploaded_[sl][k])), "host slot", err)) {
                return false;
            }
        }
        if (dev_tag_job_[sl] == j.id && dev_tag_chunk_[sl] == int64_t(j.chunk + 1)) {
            return true; // already staged
        }
        if (res) {
            dev_tag_job_[sl] = dev_tag_chunk_[sl] = -1; // its next upload replaces the old rows
        }
        start_gather(pl, sl, j.plan[j.chunk + 1], &j.tok);
        gather_tag_job_ = j.id;
        gather_tag_chunk_ = int64_t(j.chunk + 1);
        gather_slot_ = sl;
        gather_rows_ = j.plan[j.chunk + 1].rows;
    }
    return true;
}

bool prefiller::job_finish_chunk(target & t, pf_job & j, bool & done, std::string & err) {
    done = false;
    const pf_chunk & ch = j.plan[j.chunk];
    model::prompt_path & pp = j.lane == 0 ? *pp_ : *pp2_;
    // MUP2: the chunk commits its last piece's version (the halves' 1 or 2)
    if (!pp.check_errors(err) || !t.prompt_commit(ch.rows, model::prompt_last_version(j.pc), err) ||
        !pp.publish(j.pc, err) || (m_->win.head && !check_prompt_rows(pp, j.pc, t, err))) {
        return false;
    }
    ++j.stats.rounds;
    const int64_t pos = ch.start + ch.rows;
    if (t.slot().n != pos || (t.draft_on() && t.draft_n() != pos)) {
        return fail(err, "prefill: chunk at " + std::to_string(ch.start) + " did not end at " + std::to_string(pos));
    }
    pf_chunk_stats cs;
    cs.c = ch;
    if (checkpoint_due(pos, j.to) && !t.images().cuts(pos)) {  // VIS1: none inside an image
        const int32_t slot = book_.slot_for(pos, j.slot);
        const auto    ts   = clk::now();
        if (!save(t, slot, err)) {
            book_.drop(slot);
            return false;
        }
        const double save_s = since(ts);
        if (fn::xchg::slow::due(save_s)) {
            fn::xchg::slow::line("checkpoint save", save_s,
                                 "slot " + std::to_string(j.slot) + " at " + std::to_string(pos) + " (entry " +
                                     std::to_string(slot) + ")");
        }
        book_.record(slot, pos, t.prompt_key(j.tok.data(), pos), j.slot);
        cs.checkpoint = slot;
        ++j.checkpoints;
        ++j.stats.checkpoints;
    }
    // the publication's and the checkpoint's copies complete before the lane or the entry is reused (and before the
    // step returns: a step's work is complete). FMU1 (resident TP): stream order gives both, as in run_bulk: every
    // later reader of the slot's state, the lane's arena and the checkpoint (the job's next chunk, any slot's round, a
    // restore, the other lane's chunk) runs on the same compute streams, and a reclaim or trim drains them first
    // (work/FMU1/notes/wait-account.md, W10)
    const bool res = resident(t);
    const auto te  = clk::now();
    for (int32_t c = 0; c < 2 && !res; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "chunk end", err)) {
            return false;
        }
    }
    model::expert_service * const xs = t.card(0).c.ex_service;
    const bool lent = xs != nullptr && xs->prompt_lent();
    if (j.lane == 0) {
        live_stage_ = -1; // the chunk's staging slot: its last readers recorded at the chunk's end
    }
    if (res) {
        // FMU1: the next chunk's gather is not waited for here (its start, or a finished gather's upload, takes it)
        if (!pump(err)) {
            return false;
        }
    } else if (j.lane == 0 && gather_tag_job_ == j.id && gather_tag_chunk_ == int64_t(j.chunk + 1)) {
        const auto tw = clk::now();
        join();
        if (!gather_ok_) {
            return fail(err, gather_err_);
        }
        // MXMU1: a lent staging slot is uploaded by the next chunk's job_start, under its loan (the rows stay in the
        // pinned host slot, tagged as the gather left them)
        if (!lent) {
            if (!upload(gather_slot_, j.plan[j.chunk + 1].rows, err)) {
                return false;
            }
            dev_tag_job_[gather_slot_] = j.id;
            dev_tag_chunk_[gather_slot_] = int64_t(j.chunk + 1);
            gather_tag_job_ = gather_tag_chunk_ = -1;
        }
        cs.stall_s = since(tw);
    }
    const double end_s = since(te);
    if (fn::xchg::slow::due(end_s)) {
        fn::xchg::slow::line("read chunk end", end_s,
                             "slot " + std::to_string(j.slot) + " chunk " + std::to_string(j.chunk) +
                                 ": the next chunk's PLE gather joined " + std::to_string(cs.stall_s) + " s");
    }
    j.stats.chunks.push_back(cs);
    cont_job_[j.lane] = lent ? -1 : j.id;
    cont_pos_[j.lane] = pos;
    busy_[j.lane] = -1;
    const model::prompt_chunk last = j.pc;
    j.lane = -1;
    j.group = -1;
    ++j.chunk;
    ++j.chunks_done;
    j.committed = pos;
    // PRD1 item 14: a cancel due at the last chunk's end stops there as at any chunk's end (the chunk and its
    // checkpoint kept, no handoff): the read ends cancelled, not done
    if (j.chunk < j.plan.size() || j.cancel_due()) {
        return job_release(t, err); // MXMU1: the chunk's loan back before any other slot's work
    }
    // the handoff (FC-PF2): the last row's head (its logits retained), every row processed, the draft at N
    model::prompt_path & hp = &pp == pp_.get() ? *pp_ : *pp2_;
    if (m_->win.head ? !hp.head_input(last, err) || !t.prompt_head(err) : !t.front_prompt_handoff(err)) {
        return false;
    }
    const ledger & e = t.slot();
    if (e.n != j.to || e.u != 0 || !e.retained || e.o != 0 || (t.draft_on() && t.draft_n() != j.to)) {
        return fail(err, "prefill: the handoff state is not N = L, U = 0, retained, O = 0 and the draft at N");
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "handoff", err)) {
            return false;
        }
    }
    done = true;
    return job_release(t, err); // MXMU1: after the head input, the arena's last reader
}

void prefiller::job_plan(int64_t                 from,
                         int64_t                 to,
                         bool                    cached,
                         std::vector<pf_chunk> & plan,
                         bool &                  short_read,
                         bool                    images) const {
    // as run(): MX3's one-half chunks with the expert service (not the base arm); ME3's short read (VIS1: never over
    // image rows)
    const int32_t split = cached && !legacy_ ? pf_cached_split_rows : pf_split_rows;
    plan = plan_chunks(from, to, legacy_ ? pf_chunk_rows : chunk_rows_, split);
    short_read          = !images && pf_short_read(from, to, short_read_, cached, legacy_);
}

bool prefiller::chunk_positions(target & t, int32_t lane, model::prompt_chunk & c, bool sliced, std::string & err) {
    const image_rows & l = t.images();
    if (l.empty()) {
        c.rope_off = t.pos_offset();
        return true;
    }
    l.chunk(c.start, c.rows, img_chunk_);
    c.rope_off = img_chunk_.rope_off;
    if (!img_chunk_.images) {
        return true;
    }
    if (images_ == nullptr) {
        return fail(err, "prefill: image rows at cell " + std::to_string(c.start) + " and no vision projector");
    }
    return images_->fill(t, lane, img_chunk_, c, sliced, err);
}

bool prefiller::job_hold(target & t, model::prompt_path & pp, const pf_chunk & ch, int32_t d, pf_job & j,
                         std::string & err) {
    model::expert_service * const xs = t.card(0).c.ex_service;
    if (held_job_ >= 0) {
        return fail(err, "prefill: job " + std::to_string(held_job_) + "'s chunk holds the prompt loan");
    }
    // as run(), for this chunk: the arena laid out for it (a prefix), the spans it writes (its staging slot's rows and
    // the layout) borrowed; the base arm the whole region at the full layout. MX3: a one-half chunk stages through the
    // ring, sized by the chunk
    std::vector<model::byte_span> spans;
    const bool lent = xs->prompt_lent();
    if (lent) {
        const int32_t rc = legacy_ ? pf_chunk_rows : ch.rows;
        const int32_t rh = legacy_ ? pf_half_rows : std::max(ch.half[0], ch.half[1]);
        if (!pp.layout(rc, rh, err)) {
            return false;
        }
        for (int32_t c = 0; c < (m_->single ? 1 : 2); ++c) {
            spans.push_back({dev_[d][c], int64_t(ch.rows) * E * 4});
        }
        pp.arena_spans(spans);
    }
    xs->set_prompt_ring(ch.half[1] == 0 && bulk_ && !legacy_ ? ch.rows : 0);
    if (!pp.hold(true, err, lent && legacy_ ? nullptr : &spans)) {
        xs->set_prompt_ring(0);
        return false;
    }
    held_job_ = j.id;
    j.stats.layout_rows = std::max(j.stats.layout_rows, pp.layout_rows());
    j.stats.layout_half = std::max(j.stats.layout_half, pp.layout_half());
    int64_t loan = lent && legacy_ ? -1 : 0; // the largest chunk's loan (run's: -1 for the base arm's whole region)
    for (const model::byte_span & x : spans) {
        loan += lent && !legacy_ ? x.bytes : 0;
    }
    j.stats.loan_span_bytes = loan < 0 ? loan : std::max(j.stats.loan_span_bytes, loan);
    return true;
}

bool prefiller::job_release(target & t, std::string & err) {
    if (held_job_ < 0) {
        return true;
    }
    model::expert_service * const xs = t.card(0).c.ex_service;
    held_job_ = -1;
    if (xs != nullptr && xs->prompt_lent()) {
        // the pool refills the lent staging slots: no device slot holds a chunk's rows after the return
        dev_tag_job_[0] = dev_tag_job_[1] = dev_tag_chunk_[0] = dev_tag_chunk_[1] = -1;
    }
    return pp_->hold(false, err);
}

// ---- MUP2: a writers-mode chunk's units and their budget ----

namespace {

// the fixed part of a unit's time, which a piece pays whatever its rows: about 1.85 ms a layer a piece over two
// sublayers [D, MUP1 Load 1's front fit: 89.7 ms + 0.131 ms a row over 26 layers, less the conversion], so a unit
// predicted at other rows scales only the rest
constexpr double unit_fixed_ms = 0.9;
}  // namespace

int32_t pf_piece_rows(int32_t rh, double budget_ms, const std::function<double(int32_t)> & worst, bool & below_floor) {
    below_floor     = false;
    const double wh = budget_ms < 0 ? -1.0 : worst(rh);
    if (budget_ms < 0 || wh < 0 || wh <= budget_ms || rh <= pf_piece_floor_rows) {
        return 0;
    }
    for (int32_t r = (rh - 1) / model::prompt_piece_grid * model::prompt_piece_grid; r >= pf_piece_floor_rows;
         r -= model::prompt_piece_grid) {
        const double w = worst(r);
        if (w >= 0 && w <= budget_ms) {
            return r;
        }
    }
    below_floor = true;
    return pf_piece_floor_rows;
}

const char * pf_unit_name(pf_unit u) {
    switch (u) {
        case pf_unit::gdn:
            return "gdn";
        case pf_unit::qsa:
            return "qsa";
        case pf_unit::ffn:
            return "ffn";
        default:
            return "end";
    }
}

double prefiller::predict(pf_unit k, int32_t rows) const {
    const int32_t i = static_cast<int32_t>(k);
    if (unit_ms_[i] < 0 || unit_rows_[i] < 1 || rows < 1) {
        return -1.0;
    }
    const double c0 = std::min(unit_ms_[i], unit_fixed_ms);
    return c0 + (unit_ms_[i] - c0) * double(rows) / double(unit_rows_[i]);
}

int32_t prefiller::units_of(const pf_job & j) const {
    return (m_->win.hi - m_->win.lo + 1) * 2 * model::prompt_pieces(j.pc) + 1;
}

pf_unit prefiller::unit_at(const pf_job & j, int32_t u, int32_t & l, int32_t & sub, int32_t & piece) const {
    const int32_t np = model::prompt_pieces(j.pc);
    const int32_t nl = (m_->win.hi - m_->win.lo + 1) * 2 * np;
    if (u >= nl) {
        l     = m_->win.hi + 1;
        sub   = 0;
        piece = 0;
        return pf_unit::end;
    }
    l     = m_->win.lo + u / (2 * np);
    sub   = (u / np) % 2;
    piece = u % np;
    return sub == 1                                                 ? pf_unit::ffn :
           l % fn::full_attn_interval == fn::full_attn_interval - 1 ? pf_unit::qsa :
                                                                      pf_unit::gdn;
}

int32_t prefiller::choose_piece_rows(const pf_chunk & ch, double budget_ms, bool & below_floor) const {
    below_floor = false;
    if (piece_rows_test_ != 0) {
        return piece_rows_test_ < 0 ? 0 : piece_rows_test_;
    }
    const auto worst = [&](int32_t r) {
        return worst_unit(r);
    };
    return pf_piece_rows(std::max(ch.half[0], ch.half[1]), budget_ms, worst, below_floor);
}

double prefiller::worst_unit(int32_t rows) const {
    double w = 0;
    for (const pf_unit k : { pf_unit::gdn, pf_unit::qsa, pf_unit::ffn }) {
        const double p = predict(k, rows);
        if (p < 0) {
            return -1.0;
        }
        w = std::max(w, p);
    }
    return w;
}

bool prefiller::units_step(target &          t,
                           pf_job &          j,
                           const pf_budget * budget,
                           int32_t           max_units,
                           int32_t &         ran,
                           std::string &     err) {
    ran                         = 0;
    j.last_minimum              = false;
    model::prompt_path & pp     = j.lane == 0 ? *pp_ : *pp2_;
    const int32_t        nc     = 2;
    const double         b      = budget != nullptr && !budget->floor ? budget->budget_ms : -1.0;
    const int32_t        L0     = m_->win.lo;
    const bool           split = !(L0 == 0 && m_->win.head);
    // PRD1 item 8: the follower's idle drain (floor and lagged) launches one unit a call with no join: before unit
    // i it waits for unit i - 2's end (at most two in flight); the units are joined and accounted by units_settle (a
    // command's arrival, the chunk's end unit, a full event ring, or any other step of this job)
    bool                 lagged = budget != nullptr && budget->floor && budget->lagged;
    if (drain_n_ > 0 && (!lagged || drain_job_ != j.id || drain_n_ >= pf_max_step_units)) {
        if (!units_settle(err)) {
            return false;
        }
    }
    double     planned = 0;
    const auto mark    = [&](int32_t i) {
        for (int32_t c = 0; c < nc; ++c) {
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaEventRecord(static_cast<cudaEvent_t>(uev_[c][i]), static_cast<cudaStream_t>(t.stream(c))),
                         "unit event", err)) {
                return false;
            }
        }
        return true;
    };
    if (split && stage_ == nullptr) {
        return fail(err, "prefill: a split stage without its crossing (set_stage)");
    }
    while (ran < pf_max_step_units && j.group < j.groups) {
        if (j.group == 0) {
            // the chunk's begin (its embedding, or the back's crossing, which names the pieces) before its first unit
            if (!pp.chunk_begin(j.pc, err) || (L0 > 0 && !stage_->in(t, pp, j.pc, err))) {
                return false;
            }
            j.groups = units_of(j);
            for (int32_t q = 0; q < model::prompt_pieces(j.pc); ++q) {
                const int32_t r = model::prompt_piece_rows(j.pc, q);
                j.piece_min     = j.piece_min == 0 ? r : std::min(j.piece_min, r);
                j.piece_max     = std::max(j.piece_max, r);
                // PRD1 item 12: a budget miss, a half kept whole whose largest unit is predicted over B
                const int32_t r0    = model::prompt_piece_r0(j.pc, q);
                const bool    whole = (r0 == 0 && r == j.pc.half[0]) || (r0 == j.pc.half[0] && r == j.pc.half[1]);
                const double  w     = b >= 0 && whole ? worst_unit(r) : -1.0;
                j.budget_misses += w > b ? 1 : 0;
            }
        }
        int32_t       l = 0, sub = 0, q = 0;
        const pf_unit k = unit_at(j, j.group, l, sub, q);
        const int32_t r = k == pf_unit::end ? j.pc.rows : model::prompt_piece_rows(j.pc, q);
        const double  p = predict(k, r);
        // the next unit runs while its prediction fits the budget's rest; the first always (measured if unknown).
        // PRD1 item 8: with no budget (a chunk begun in units whose writers left) up to max_units, the server's slice
        // (APF1: pace::unit_runs, the host-checked rule)
        if (!pace::unit_runs(ran, budget != nullptr, b, planned, p, lagged, max_units)) {
            break;
        }
        if (ran == 0 && budget != nullptr && !budget->floor) {
            // APF1: the step's progress unit alone would already pass the budget (zero, unknown, or predicted over)
            j.last_minimum = b < 0 || p < 0 || p > b;
        }
        if (lagged && k == pf_unit::end) {
            // the chunk's end runs joined, as every finish: the drain's units first
            if (drain_n_ > 0 && !units_settle(err)) {
                return false;
            }
            lagged = false;
        }
        const int32_t i = (lagged ? drain_n_ : 0) + ran;  // the unit's place in the event ring
        if (i == 0 && !mark(0)) {
            return false;
        }
        if (lagged && i >= 2) {
            // the lagged wait: unit i - 2 ended (its end event is boundary i - 1), so units i - 1 and i are in flight
            for (int32_t c = 0; c < nc; ++c) {
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaEventSynchronize(static_cast<cudaEvent_t>(uev_[c][i - 1])), "drain wait", err)) {
                    return false;
                }
            }
        }
        if (k == pf_unit::end) {
            if (m_->win.head ? !pp.chunk_end(j.pc, err) : !stage_->out(t, pp, j.pc, err)) {
                return false;
            }
            if (j.lane == 0 && j.stage >= 0) {
                for (int32_t c = 0; c < nc; ++c) {
                    // the staging slot's last readers: the device slot is overwritten only after them (upload)
                    if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                        !cuda_ok(cudaEventRecord(static_cast<cudaEvent_t>(read_[j.stage][c]),
                                                 static_cast<cudaStream_t>(t.stream(c))),
                                 "record readers", err)) {
                        return false;
                    }
                }
            }
        } else if (!pp.chunk_piece(j.pc, l, sub, q, err)) {
            return false;
        }
        step_kind_[i] = k;
        step_rows_[i] = r;
        planned += std::max(p, 0.0);
        ++ran;
        ++j.group;
        if (!mark(i + 1)) {
            return false;
        }
    }
    if (lagged) {
        drain_n_ += ran;
        drain_job_ = ran > 0 || drain_n_ > 0 ? j.id : -1;
        drain_     = &j;
        drain_pp_  = &pp;
        drain_t_   = &t;
        drain_launched_ += ran;
        return true;
    }
    return units_join(t, j, pp, ran, budget, err);
}

bool prefiller::units_settle(std::string & err) {
    if (drain_n_ == 0) {
        return true;
    }
    pf_budget fl;
    fl.floor        = true;
    const int32_t n = drain_n_;
    drain_n_        = 0;
    drain_job_      = -1;
    return units_join(*drain_t_, *drain_, *drain_pp_, n, &fl, err);
}

int32_t prefiller::units_in_flight() const {
    int32_t n = 0;
    for (int32_t i = 0; i < drain_n_; ++i) {
        bool busy = false;
        for (int32_t c = 0; c < 2; ++c) {
            cudaSetDevice(m_->device[c]);
            busy = busy || cudaEventQuery(static_cast<cudaEvent_t>(uev_[c][i + 1])) == cudaErrorNotReady;
        }
        n += busy ? 1 : 0;
    }
    return n;
}

bool prefiller::units_join(target &             t,
                           pf_job &             j,
                           model::prompt_path & pp,
                           int32_t              ran,
                           const pf_budget *    budget,
                           std::string &        err) {
    const int32_t nc = 2;
    // the step's work complete on both cards (compute and the lane's copy streams), then each unit's time: the slower
    // card's between its boundary events, the next prediction of its kind. SSF1: the join is a trace line when slow
    const auto tj = clk::now();
    for (int32_t c = 0; c < nc && ran > 0; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "unit join", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(pp.copy_stream(c))), "unit join", err)) {
            return false;
        }
    }
    const double join_s = since(tj);
    if (fn::xchg::slow::due(join_s)) {
        fn::xchg::slow::line("read group join", join_s,
                             "slot " + std::to_string(j.slot) + " chunk " + std::to_string(j.chunk) + ", " +
                                 std::to_string(ran) + " units");
    }
    double gpu = 0;
    for (int32_t i = 0; i < ran; ++i) {
        float ms = 0;
        for (int32_t c = 0; c < nc; ++c) {
            float e = 0;
            if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                !cuda_ok(cudaEventElapsedTime(&e, static_cast<cudaEvent_t>(uev_[c][i]),
                                              static_cast<cudaEvent_t>(uev_[c][i + 1])),
                         "unit time", err)) {
                return false;
            }
            ms = std::max(ms, e);
        }
        unit_ms_[static_cast<int32_t>(step_kind_[i])]   = ms;
        unit_rows_[static_cast<int32_t>(step_kind_[i])] = step_rows_[i];
        gpu += ms;
    }
    if (ran > 0) {
        j.units_run += ran;
        j.unit_steps += 1;
        j.most_units = std::max(j.most_units, ran);
        j.unit_ms += gpu;
        if (budget != nullptr && budget->floor) {
            j.floor_units += ran;
            j.floor_ms += gpu;
        } else if (budget != nullptr && budget->budget_ms >= 1e29) {
            // a lone step finishing a units chunk (no budget)
        } else if (budget != nullptr && budget->budget_ms >= 0) {
            j.budget_n += 1;
            j.budget_ms_sum += budget->budget_ms;
            j.budget_zero += budget->budget_ms <= 0 ? 1 : 0;
            j.pause_ms = budget->pause_ms;
        } else if (budget != nullptr) {
            j.budget_unknown += 1;
            j.pause_ms = budget->pause_ms;
        }
    }
    return true;
}

pf_step prefiller::job_step(target &          t,
                            pf_job &          j,
                            int32_t           n_groups,
                            int32_t           layers,
                            std::string &     err,
                            pf_mode           mode,
                            const pf_budget * budget) {
    const auto t0 = clk::now();
    if (!j.live || j.slot != t.slot_index()) {
        err = "prefill: no live job on slot " + std::to_string(t.slot_index());
        return pf_step::error;
    }
    if (j.group < 0) {
        if (j.cancel_due()) {
            return pf_step::cancelled; // BG1: no chunk started; the completed ones and their checkpoints stay
        }
        if (j.short_read && j.chunk == 0) {
            // MXMU1: ME3's known-token short read in one step (the windows, no staging, arena or loan), as run()
            if (held_job_ >= 0) {
                err = "prefill: a short read while job " + std::to_string(held_job_) + "'s chunk holds the prompt loan";
                return pf_step::error;
            }
            tok_ = j.tok;
            j.stats.short_read = true;
            const bool ok = run_short(t, j.stats, err);
            const double dt = since(t0);
            ++j.steps;
            j.service_s += dt;
            j.longest_step_s = std::max(j.longest_step_s, dt);
            j.stats.wall_s = j.service_s;
            if (!ok) {
                job_abandon(t, j);
                return pf_step::error;
            }
            j.chunk = j.plan.size();
            j.chunks_done = static_cast<int32_t>(j.plan.size());
            j.committed = j.to;
            j.checkpoints = j.stats.checkpoints;
            return pf_step::done;
        }
        if (j.chunk >= j.plan.size() ||
            !job_start(t, j, layers, mode, budget != nullptr,
                       budget != nullptr && !budget->floor ? budget->budget_ms : -1.0, err)) {
            if (err.empty()) {
                err = "prefill: the job has no chunk left";
            }
            job_abandon(t, j);
            return pf_step::error;
        }
    }
    model::prompt_path & pp = j.lane == 0 ? *pp_ : *pp2_;

    // APF1 Part 4: the step's routes into the job's account, on every exit
    struct route_acc {
        pf_job &                               j;
        const model::prompt_path &             pp;
        const model::prompt_path::route_counts r0;

        ~route_acc() {
            const model::prompt_path::route_counts & r = pp.route_count();
            model::prompt_path::route_counts &       d = j.routes;
            const int64_t n = r.graph_units + r.eager_units - r0.graph_units - r0.eager_units;
            d.add_since(r, r0);
            if (n > 0) {
                const int32_t g = pp.route().rung;
                j.rung_min      = j.rung_min == 0 ? g : std::min(j.rung_min, g);
                j.rung_max      = std::max(j.rung_max, g);
            }
        }
    } racc{ j, pp, pp.route_count() };
    // FMU1 (resident TP): a lone step runs the chunk's remaining groups and its finish; a writers-mode chunk's end
    // group and finish are steps of their own (FMU2: a step of several 1-layer groups stops before the end group)
    const bool lone = mode == pf_mode::lone && resident(t);
    // VIS1 Stage B: the chunk's images encode before its first group, a slice a step of as many encoder blocks as the
    // step's groups have layers (writers' rounds run between the steps); a lone step encodes them all, then runs on
    if (j.group == 0 && images_ != nullptr && images_->pending(j.lane)) {
        bool ok = images_->encode_step(j.lane, lone ? INT32_MAX : std::max(1, n_groups) * j.layers, err);
        while (ok && lone && images_->pending(j.lane)) {
            ok = images_->encode_step(j.lane, INT32_MAX, err);
        }
        if (!ok) {
            job_abandon(t, j);
            return pf_step::error;
        }
        if (!lone) {
            const double dt = since(t0);
            ++j.steps;
            j.service_s += dt;
            j.longest_step_s = std::max(j.longest_step_s, dt);
            j.last_group_s   = -1.0;
            j.stats.wall_s   = j.service_s;
            return pf_step::yielded;
        }
    }
    const int32_t n = lone ? j.groups : std::max(1, n_groups);
    int32_t ran = 0;
    // MUP2: a units chunk's step (it joins both cards itself); a lone step finishes one that began in units
    if (j.units && !lone && j.group < j.groups) {
        if (!units_step(t, j, budget, n, ran, err)) {
            job_abandon(t, j);
            return pf_step::error;
        }
    } else if (j.units && lone) {
        pf_budget whole;
        whole.budget_ms = 1e30;
        while (j.group < j.groups) {
            int32_t r = 0;
            if (!units_step(t, j, &whole, pf_max_step_units, r, err)) {
                job_abandon(t, j);
                return pf_step::error;
            }
            ran += r;
        }
    }
    while (!j.units && ran < n && j.group < j.groups) {
        const bool end_only = j.end_group && j.group == j.groups - 1;
        if (end_only && ran > 0 && !lone) {
            break;
        }
        // TTTS1: the window's layers [L0, L1); a back stage takes its crossing after chunk_begin, a front stage sends
        // its crossing at the end in place of the target's end and the draft
        const int32_t L0 = m_->win.lo, L1 = m_->win.hi + 1;
        const int32_t lo    = end_only ? L1 : L0 + j.group * j.layers;
        const int32_t hi    = end_only ? L1 : std::min(L1, lo + j.layers);
        const bool    end   = end_only || (!j.end_group && hi == L1);
        const bool    split = !(L0 == 0 && m_->win.head);
        if (split && stage_ == nullptr) {
            err = "prefill: a split stage without its crossing (set_stage)";
            job_abandon(t, j);
            return pf_step::error;
        }
        if ((j.group == 0 && (!pp.chunk_begin(j.pc, err) || (L0 > 0 && !stage_->in(t, pp, j.pc, err)))) ||
            (lo < hi && !pp.chunk_layers(j.pc, lo, hi, err)) ||
            (end && (m_->win.head ? !pp.chunk_end(j.pc, err) : !stage_->out(t, pp, j.pc, err)))) {
            job_abandon(t, j);
            return pf_step::error;
        }
        if (end && j.lane == 0 && j.stage >= 0) {
            for (int32_t c = 0; c < 2; ++c) {
                // the staging slot's last readers: the device slot is overwritten only after them (upload)
                if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
                    !cuda_ok(cudaEventRecord(static_cast<cudaEvent_t>(read_[j.stage][c]),
                                             static_cast<cudaStream_t>(t.stream(c))),
                             "record readers", err)) {
                    job_abandon(t, j);
                    return pf_step::error;
                }
            }
        }
        ++j.group;
        ++ran;
    }
    // the step's work complete on both cards: the compute streams and the lane's copy streams (TU3's completed step).
    // FMU1: a finish-only step (writers mode) has no groups to join; MUP2: a units step joined them itself (and traced
    // its join as SSF1's "read group join" there)
    const auto tj = clk::now();
    for (int32_t c = 0; c < 2 && ran > 0 && !j.units; ++c) {
        if (!cuda_ok(cudaSetDevice(m_->device[c]), "device", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c))), "group join", err) ||
            !cuda_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(pp.copy_stream(c))), "group join", err)) {
            job_abandon(t, j);
            return pf_step::error;
        }
    }
    const double join_s = since(tj);
    if (fn::xchg::slow::due(join_s)) {
        fn::xchg::slow::line("read group join", join_s,
                             "slot " + std::to_string(j.slot) + " chunk " + std::to_string(j.chunk) + ", " +
                                 std::to_string(ran) + " groups of " + std::to_string(j.layers) + " layers, step " +
                                 std::to_string(since(t0)) + " s");
    }
    j.groups_done += ran;
    pf_step out = pf_step::yielded;
    // FMU1: a writers-mode chunk's finish is its own step (the end group's step returns first), unless lone now
    if (j.group >= j.groups && (!j.end_group || ran == 0 || lone)) {
        bool done = false;
        if (!job_finish_chunk(t, j, done, err)) {
            job_abandon(t, j);
            return pf_step::error;
        }
        out = done ? pf_step::done : j.cancel_due() ? pf_step::cancelled : pf_step::chunk_done;
    }
    const double dt = since(t0);
    ++j.steps;
    j.service_s += dt;
    j.longest_step_s = std::max(j.longest_step_s, dt);
    j.last_group_s = out == pf_step::yielded && ran > 0 ? dt / ran : -1.0;
    j.stats.wall_s = j.service_s;
    return out;
}

void prefiller::job_abandon(target & t, pf_job & j) {
    for (int32_t c = 0; c < 2; ++c) {
        cudaSetDevice(m_->device[c]);
        cudaStreamSynchronize(static_cast<cudaStream_t>(t.stream(c)));
        cudaStreamSynchronize(static_cast<cudaStream_t>(copy_[c]));
    }
    if (images_ != nullptr && j.lane >= 0 && busy_[j.lane] == j.slot) {
        images_->forget(j.lane);  // VIS1: its queued images (fill drops them itself when it fails)
    }
    if (drain_job_ == j.id) {
        drain_n_   = 0;  // PRD1 item 8: the drain's units ended with the streams above, unaccounted
        drain_job_ = -1;
    }
    if (gather_tag_job_ == j.id) {
        join();
        gather_tag_job_ = gather_tag_chunk_ = -1;
    }
    if (held_job_ == j.id) {
        // MXMU1: the chunk's loan returned (both cards drained above; prompt_hold drains again), so no loan, ring or
        // lent hold outlives the failed or abandoned chunk
        std::string e;
        if (!job_release(t, e)) {
            std::fprintf(stderr, "prefill: job %lld: the prompt loan was not returned: %s\n", (long long)j.id,
                         e.c_str());
        }
    }
    if (j.lane == 0) {
        live_stage_ = -1;
    }
    for (int32_t k = 0; k < 2; ++k) {
        if (dev_tag_job_[k] == j.id) {
            dev_tag_job_[k] = dev_tag_chunk_[k] = -1;
        }
        if (busy_[k] == j.slot) {
            busy_[k] = -1;
        }
        if (cont_job_[k] == j.id) {
            cont_job_[k] = -1;
        }
    }
    j.lane = -1;
    j.group = -1;
}

} // namespace fn::runtime
