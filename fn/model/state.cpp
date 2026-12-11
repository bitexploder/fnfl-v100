#include "fn/model/state.h"

#include "fn/kernels/dense/dense.h"
#include "fn/kernels/draft/draft.h"
#include "fn/kernels/experts/experts.h"
#include "fn/kernels/experts/experts_prompt.h"
#include "fn/kernels/gdn/gdn.h"
#include "fn/kernels/hc/hc.h"
#include "fn/kernels/head/head.h"
#include "fn/kernels/ple/ple.h"
#include "fn/kernels/qsa/attend.h"
#include "fn/kernels/qsa/qsa.h"
#include "fn/kernels/round/round.h"
#include "fn/kernels/samp/samp.h"
#include "fn/model/kv_tier.h"
#include "fn/model/layer.h"
#include "fn/model/prompt.h"
#include "fn/model/shapes.h"
#include "fn/xchg/xchg.h"

#include <algorithm>

namespace fn::model {

namespace {

int64_t align256(int64_t n) {
    return (n + 255) / 256 * 256;
}

part both(const std::string & name, int64_t bytes) {
    part p;
    p.name = name;
    p.bytes[0] = bytes;
    p.bytes[1] = bytes;
    return p;
}

part one(const std::string & name, int32_t card, int64_t bytes) {
    part p;
    p.name = name;
    p.bytes[card] = bytes;
    return p;
}

// the target indexer's owner: QSA ordinal % 2 (layer 3 is ordinal 0)
int32_t index_owner(int32_t layer) {
    return (layer / fn::full_attn_interval) % 2;
}

} // namespace

int64_t buffer_class::requested(int32_t card) const {
    int64_t n = 0;
    for (const part & p : parts) {
        n += p.bytes[card];
    }
    return n;
}

int64_t buffer_class::allocation(int32_t card) const {
    int64_t n = 0;
    for (const part & p : parts) {
        n += align256(p.bytes[card]);
    }
    return n;
}

int64_t buffer_class::offset(int32_t p, int32_t card) const {
    int64_t n = 0;
    for (int32_t i = 0; i < p; ++i) {
        n += align256(parts[i].bytes[card]);
    }
    return n;
}

int64_t pass_round_bytes() {
    return align256(sizeof(fn::round::desc)) + align256(sizeof(fn::round::state));
}

int64_t pass_commit_bytes() {
    return align256(int64_t(fn::round::max_err) * sizeof(void *));
}

static_assert(round_rows == fn::round::max_rows && round_rows == layer_max_rows, "SP2: one row capacity");

int64_t pass_embed_bytes() {
    return align256(int64_t(round_rows) * 4 * 1280 * 4) + align256(int64_t(round_rows) * 4 * 4) +
           align256(int64_t(round_rows) * 1280 * 4);
}

int64_t pass_head_bytes() {
    // KVM1: drop dead pre-HC3 buffers ([5][1280] and [5][2560] F32)
    return align256(int64_t(round_rows) * fn::hc::n_mom * 4) + align256(int64_t(round_rows) * 2 * 4);
}

static_assert(gdn_record_step_bytes == int64_t(fn::gdn::rec_step_floats) * 4 &&
                  gdn_record_bytes == fn::gdn::records_bytes && gdn_banks == fn::gdn::n_bank,
              "ME11: state.h's GDN layout is gdn.h's");

int32_t window::gdn_layers() const {
    int32_t n = 0;
    for (int32_t l = lo; l <= hi; ++l) {
        n += l % fn::full_attn_interval != fn::full_attn_interval - 1 ? 1 : 0;
    }
    return n;
}

int32_t window_qsa_layers(const window & w) {
    int32_t n = 0;
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        n += w.layer(l) ? 1 : 0;
    }
    return n;
}

int32_t window_index_owned(const window & w, int32_t card) {
    int32_t n = 0;
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        if (w.layer(l) && index_owner(l) == card) {
            ++n;
        }
    }
    return n;
}

bool kv_q8_scales_merged(const window & w, bool draft_kv_q8) {
    const int32_t n_q8 = window_qsa_layers(w) + (w.head && draft_kv_q8 ? 1 : 0);
    return n_q8 <= 8;
}

int64_t checkpoint_bytes(const state_params & p) {
    // TTTS1: the window's GDN layers, its PLE history (layer 1) and the draft's carry (the head);
    // KVM1: plus max 3 tail cells per owned index key ring (0..3 contiguous BF16 cells)
    const int64_t gdn = int64_t(gdn_heads_card) * gdn_head_dim * gdn_head_dim * 4 + gdn_record_bytes / 2;
    const int64_t conv = int64_t(gdn_conv_channels_card) * gdn_conv_history * 4;
    const int64_t ple  = p.win.ple() ? int64_t(ple_channels_card) * (p.ple_conv_kernel - 1) * p.ple_ngram * 4 : 0;
    const int32_t max_owned = std::max(window_index_owned(p.win, 0), window_index_owned(p.win, 1));
    const int64_t idx_tail =
        int64_t(max_owned + (p.win.head && p.draft_sparse ? 1 : 0)) * fn::qsa::n_tail * fn::qsa::head_dim * 2;
    return int64_t(p.win.gdn_layers()) * (gdn + conv) + ple + (p.win.head ? int64_t(4) * 1280 * 4 : 0) + idx_tail;
}

int64_t bytes_per_cell(int32_t        card,
                       bool           kv_q8,
                       const window & w,
                       bool           draft_sparse,
                       bool           draft_kv_q8,
                       bool           idx_f16) {
    const int32_t qsa   = window_qsa_layers(w);
    const int32_t owned = window_index_owned(w, card);
    const int32_t n_scale_parts = kv_q8 ? (kv_q8_scales_merged(w, draft_kv_q8) ? 1 : 2) : 0;
    const int64_t kv = kv_q8 ? int64_t(qsa) * 2 * kv_head_dim + int64_t(n_scale_parts) * kv_q8_scale_stride * 2 :
                               int64_t(qsa) * 2 * kv_head_dim * 2;
    const int64_t draft_elem = draft_kv_q8 ? 1 : 2;
    const int64_t draft_extra_scale = (w.head && draft_kv_q8 && !kv_q8) ? int64_t(kv_q8_scale_stride) * 2 : 0;
    const int64_t draft_kv = w.head ? int64_t(2) * kv_head_dim * draft_elem + draft_extra_scale : 0;
    const int32_t ns = owned + (w.head && draft_sparse ? 1 : 0);
    // KVM1: raw index keys are fixed 16-cell rings (0 bytes/cell); summaries are F32 per-layer or tile-interleaved FP16
    const int64_t summ = idx_f16 ? int64_t((ns + 1) & ~1) * (fn::qsa::head_dim * 2 / fn::qsa::ratio) :
                                   int64_t(ns) * (fn::qsa::head_dim * 4 / fn::qsa::ratio);
    return kv + draft_kv + summ;
}

bool host_class(const std::string & name, bool /* single */, bool kv_host) {
    return name == "vision staging (VIS1)" || name == "vision host weights (VIS1B)" ||
           (kv_host && (name == "target KV (K0)" || name == "draft KV (F16)"));
}

std::vector<buffer_class> state_classes(const state_params & p) {
    const int64_t cells = p.n_cells;
    const int32_t blocks = fn::qsa::blocks_complete(p.n_cells);
    std::vector<buffer_class> out;

    buffer_class kv{
        "target KV (K0)",
        p.kv_q8 ? "KV8 (q8): int8 K and V codes, 256 + 256 bytes a cell, one head a layer; FP16 scales a group of 64, "
                  "cell-major K and V scale rows of 64 (128 bytes each) for the 12 layers"
                : "kv-cache-design.md K0: BF16 K and V, 512 + 512 bytes a cell, one head a layer",
        {}};
    const int64_t kv_elem = p.kv_q8 ? 1 : 2;
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        if (!p.win.layer(l)) {
            continue;  // TTTS1: the other box's layer
        }
        kv.parts.push_back(both("L" + std::to_string(l) + " K", cells * kv_head_dim * kv_elem));
        kv.parts.push_back(both("L" + std::to_string(l) + " V", cells * kv_head_dim * kv_elem));
    }
    if (p.kv_q8) {
        static_assert(kv_q8_scale_stride >= (n_qsa_layers + 1) * 4,
                      "KV8/KVM1: a scale row holds 12 QSA + 1 draft layer's 4 groups");
        if (kv_q8_scales_merged(p.win, p.draft_kv_q8)) {
            kv.parts.push_back(both("KV scales", cells * kv_q8_scale_stride * 2));
        } else {
            kv.parts.push_back(both("K scales", cells * kv_q8_scale_stride * 2));
            kv.parts.push_back(both("V scales", cells * kv_q8_scale_stride * 2));
        }
    }
    out.push_back(kv);

    if (p.win.head) {  // TTTS1: the draft goes with the head
        const int64_t drf_elem = p.draft_kv_q8 ? 1 : 2;
        buffer_class  dkv{
            "draft KV (F16)",
            p.draft_kv_q8 ? "KVM1 (q8): the draft block's int8 K and V codes, one head a card (scales packed into "
                            "target KV's scale part, or standalone L48 KV scales when target is BF16)"
                          : "kv-cache-design.md: the draft block's F16 K and V, one head a card",
            { both("L48 K", cells * kv_head_dim * drf_elem), both("L48 V", cells * kv_head_dim * drf_elem) }
        };
        if (p.draft_kv_q8 && !p.kv_q8) {
            dkv.parts.push_back(both("L48 KV scales", cells * kv_q8_scale_stride * 2));
        }
        out.push_back(std::move(dkv));
    }

    if (p.kv_window > 0) {
        const int64_t arena = kv_tier::arena_cells(p.kv_window, cells) * kv_head_dim * 2;
        out.push_back({"KV tier (ME1)",
                       "kv_tier.h: per card a K and a V arena of the 13 attention layers' windows (W cells each) and "
                       "the gather area (the whole slot while a prompt stages a layer), and the remap's tables",
                       {both("K arena", arena), both("V arena", arena), both("tables", kv_tier::table_bytes())}});
    }

    // KVM1: 16-cell BF16 index key rings (standalone non-pooled slot class; avoids 2 MiB/slot VMM fixed tails)
    buffer_class key_rings{
        "index key rings",
        "KVM1: 16-cell BF16 raw index key rings (4,096 B/layer) for owned target QSA layers and (if sparse) L48",
        {}
    };
    for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
        if (!p.win.layer(l)) {
            continue;
        }
        key_rings.parts.push_back(one("L" + std::to_string(l) + " key ring", index_owner(l), fn::qsa::key_ring_bytes));
    }
    if (p.win.head && p.draft_sparse) {
        key_rings.parts.push_back(both("L48 key ring", fn::qsa::key_ring_bytes));
    }
    out.push_back(std::move(key_rings));

    if (p.idx_f16) {
        // KVM1 (Stage 2B): combine all owned summary layers on a card (target + draft when sparse) into ONE pooled part
        // "index summaries (f16)" with even tile stride S = (N_s + 1) & ~1 (exact multiple of 2 MiB VMM granule per
        // 16,384-cell page; omits "draft index (SP2)")
        const int32_t ns0 = window_index_owned(p.win, 0) + (p.win.head && p.draft_sparse ? 1 : 0);
        const int32_t ns1 = window_index_owned(p.win, 1) + (p.win.head && p.draft_sparse ? 1 : 0);
        const int32_t s0  = (ns0 + 1) & ~1;
        const int32_t s1  = (ns1 + 1) & ~1;
        buffer_class index{ "target index keys and summaries",
                            "qsa.h: KVM1 tile-interleaved FP16 summaries (target + sparse draft combined, even stride "
                            "S = (N_s + 1) & ~1)",
                            {} };
        if (s0 > 0 || s1 > 0) {
            index.parts.push_back(part{ "index summaries (f16)",
                                        { s0 > 0 ? int64_t(fn::qsa::summary_bytes_f16(blocks, s0)) : 0,
                                          s1 > 0 ? int64_t(fn::qsa::summary_bytes_f16(blocks, s1)) : 0 } });
        }
        out.push_back(std::move(index));
    } else {
        buffer_class index{ "target index keys and summaries",
                            "qsa.h: summaries summary_bytes(cells / 4), F32 on the owner (KVM1: raw keys moved to "
                            "16-cell index key rings)",
                            {} };
        for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
            if (!p.win.layer(l)) {
                continue;
            }
            const int32_t c = index_owner(l);
            index.parts.push_back(one("L" + std::to_string(l) + " summaries", c, (int64_t) fn::qsa::summary_bytes(blocks)));
        }
        out.push_back(std::move(index));

        // SP2/KVM1: pooled draft summaries only (when sparse); card-1 weight copies live in engine-once "draft head
        // copy (DR1)" and "select depth" lives in "draft round (DR1)" so kv_pool fixed tails are 0 MiB
        if (p.win.head && p.draft_sparse) {
            out.push_back({ "draft index (SP2)",
                            "qsa.h: L48 summaries summary_bytes(cells / 4), F32 on both cards (KVM1: 0 fixed tail)",
                            { both("L48 summaries", (int64_t) fn::qsa::summary_bytes(blocks)) } });
        }
    }

    // DR1 Stage A's re-shard + KVM1: card-1 read-only blk.48.indexer weight copies (engine-once, when sparse)
    if (p.win.head) {
        buffer_class dh{
            "draft head copy (DR1)",
            "head.h: 32,768 packed draft-head rows and ID map on each card; KVM1: card-1 blk.48.indexer weight copies "
            "when sparse",
            { both("draft head rows (Q5_K, packed)", fn::head::draft_head_bytes(fn::head::n_draft_card, p.head_q8)),
              both("draft head ID map", int64_t(fn::head::n_draft_card) * 4) }
        };
        if (p.draft_sparse) {
            dh.parts.push_back(
                one("indexer q_proj copy", 1, int64_t(fn::qsa::n_idx_head) * fn::qsa::head_dim * fn::n_embd * 2));
            dh.parts.push_back(one("indexer k_proj copy", 1, int64_t(fn::qsa::head_dim) * fn::n_embd * 2));
            dh.parts.push_back(one("indexer q_norm copy", 1, int64_t(fn::qsa::head_dim) * 4));
            dh.parts.push_back(one("indexer k_norm copy", 1, int64_t(fn::qsa::head_dim) * 4));
        }
        out.push_back(std::move(dh));
    }

    // ME11: two banks and two five-step record sets a layer and card (fn/kernels/gdn/gdn.h), in place of six versions
    buffer_class gdn{"GDN state",
                     "WP2 section 4: 24 heads x 128 x 128 F32 a layer and card; ME11: two banks (Ln) and two record "
                     "sets of 5 steps x 16,512 bytes (Ln records), selected by the round state's GDN word",
                     {}};
    for (int32_t l = 0; l < fn::n_layer; ++l) {
        if (l % fn::full_attn_interval != fn::full_attn_interval - 1 && p.win.layer(l)) {
            gdn.parts.push_back(both("L" + std::to_string(l),
                                     int64_t(gdn_banks) * gdn_heads_card * gdn_head_dim * gdn_head_dim * 4));
            gdn.parts.push_back(both("L" + std::to_string(l) + " records", gdn_record_bytes));
        }
    }
    out.push_back(gdn);

    buffer_class conv{"convolution histories",
                      "GDN: 5,120 channels x 3 positions F32 a layer and card; PLE (layer 1): 5,120 channels x "
                      "(conv_kernel - 1) x ngram positions F32 (qwen4exp.cpp build_ple); base + 5 row versions (SP2)",
                      {}};
    for (int32_t l = 0; l < fn::n_layer; ++l) {
        if (l % fn::full_attn_interval != fn::full_attn_interval - 1 && p.win.layer(l)) {
            conv.parts.push_back(both("L" + std::to_string(l) + " GDN",
                                      int64_t(gdn_versions) * gdn_conv_channels_card * gdn_conv_history * 4));
        }
    }
    const int64_t ple_hist = int64_t(p.ple_conv_kernel - 1) * p.ple_ngram;
    if (p.win.ple()) {
        conv.parts.push_back(both("L1 PLE", int64_t(gdn_versions) * ple_channels_card * ple_hist * 4));
    }
    out.push_back(conv);

    // the selection body U32 [B][517] and its offsets I32 [B + 1], q F32 [B][4][128]
    const int64_t select_io = int64_t(fn::qsa::max_rows) * fn::qsa::max_row_words * 4 +
                              int64_t(fn::qsa::max_rows + 1) * 4 +
                              int64_t(fn::qsa::max_rows) * fn::qsa::n_idx_head * fn::qsa::head_dim * 4;
    out.push_back(
        {"kernel workspaces and constants",
         "hc::workspace_bytes, experts::workspace_bytes, qsa::workspace_bytes and its select I/O (the "
         "selection body and offsets, q), the EX1 grid table, R2's layer_ws_bytes (a decode layer's "
         "activations, LP1's), LP1's dense_work_bytes (DP2's work) and dense::grid_bytes, gdn::workspace_bytes, "
         "qsa::attn::workspace_bytes",
         {both("HC sublayer (B <= 5)", (int64_t)fn::hc::workspace_bytes()),
          both("EX1 decode (B <= 5)", (int64_t)fn::experts::workspace_bytes()),
          both("QSA select scratch", (int64_t)fn::qsa::workspace_bytes()), both("QSA select I/O (B <= 5)", select_io),
          both("EX1 grid table", (int64_t)fn::experts::grid_bytes),
          both("R2 layer activations (B <= 5)", (int64_t)layer_ws_bytes()),
          both("DP2 work (B <= 5)", (int64_t)dense_work_bytes()),
          both("DP2 grid table", (int64_t)fn::dense::grid_bytes),
          both("GDN core workspace", (int64_t)fn::gdn::workspace_bytes()),
          both("QSA attend workspace", (int64_t)fn::qsa::attn::workspace_bytes())}});
    // TG1/KVM1: the pass's buffers outside the layers, gated on win.ple() and win.head
    {
        buffer_class tg{
            "round and pass (TG1)",
            "round.h's descriptor, state (with SR1's committed slot) and commit error list; embedding boundary and "
            "hidden carry (FC-HEAD3); PLE upload slot and workspace (when win.ple()); head activations, logits and "
            "greedy work (when win.head)",
            { both("round descriptor and state", pass_round_bytes()), both("commit error list", pass_commit_bytes()) }
        };
        if (p.win.ple()) {
            tg.parts.push_back(both("PLE upload slot (B <= 5)", int64_t(round_rows) * 2560 * 4));
            tg.parts.push_back(both("PLE workspace", (int64_t) fn::ple::workspace_bytes()));
        }
        tg.parts.push_back(both("embedding boundary (B <= 5)", pass_embed_bytes()));
        tg.parts.push_back(both("hidden carry (FC-HEAD3, B <= 5)", int64_t(round_rows) * 4 * 1280 * 4));
        if (p.win.head) {
            tg.parts.push_back(both("head activations (B <= 5)", pass_head_bytes()));
            tg.parts.push_back(both("logits (B <= 5)", int64_t(round_rows) * fn::head::n_vocab_card * 4));
            tg.parts.push_back(both("greedy work", (int64_t) fn::head::greedy_work_bytes()));
        }
        out.push_back(std::move(tg));
    }
    // DR1 Stage C: the draft rounds' buffers outside the layer workspace (fn/model/draft.h carves them); the draft
    // rounds reuse the layer workspace, the embedding boundary, the head's moments and pairs and the greedy work
    if (p.win.head) {
        buffer_class dr{
            "draft round (DR1)",
            "draft.h: the retained carry and the draft's hidden output [4][1280] F32 (4 streams); X-DRAFT-IN's own "
            "payload [5][6408]; eh_proj's input codes [5][4][5120] and scales [5][4][160][2] and output [5][4][1280]; "
            "DA-TC's q16 [5][12][256] F16 and partials; the draft logits [4][32768] F32 and the head product's work "
            "(SP2: five catch-up rows, four steps); KVM1: select depth when sparse",
            { both("retained carry", int64_t(4) * 1280 * 4), both("draft hidden output", int64_t(4) * 1280 * 4),
              both("X-DRAFT-IN own payload", int64_t(fn::draft::max_rows) * fn::xchg::words_draft * 4),
              both("eh_proj input codes", int64_t(fn::draft::max_rows) * 4 * 5120),
              both("eh_proj input scales", int64_t(fn::draft::max_rows) * 4 * 160 * 8),
              both("eh_proj output", int64_t(fn::draft::max_rows) * 4 * 1280 * 4),
              both("DA-TC q16", int64_t(fn::draft::max_rows) * 12 * 256 * 2),
              both("DA-TC partials", (int64_t) fn::draft::part_bytes()),
              both("draft logits", int64_t(fn::samp::max_drafts) * fn::head::n_draft_card * 4),
              both("draft head work", std::max<int64_t>(256, (int64_t) fn::head::logits_work_bytes(
                                                                 fn::head::n_draft_card, p.head_q8))) }
        };
        if (p.draft_sparse) {
            dr.parts.push_back(both("select depth", 4));
        }
        out.push_back(std::move(dr));
    }
    // SM1/KVM1: the sampler's per-slot state (samp.h), gated on win.head
    if (p.win.head) {
        out.push_back(
            {"sampler (SM1)",
             "samp.h: params and record; bias and counts [248,320] each; the ring [cells] I32; q lists "
             "4 x sizeof(qlist); q shards [4][124160] F32; samp::workspace_bytes",
             {both("sampler params and record", align256(sizeof(fn::samp::params)) + align256(sizeof(fn::samp::record))),
              both("logit bias table", int64_t(fn::samp::n_vocab) * 4),
              both("penalty counts", int64_t(fn::samp::n_vocab) * 4), both("penalty ring", cells * 4),
              both("retained q lists", int64_t(fn::samp::max_drafts) * int64_t(sizeof(fn::samp::qlist))),
              both("retained q shards", int64_t(fn::samp::max_drafts) * fn::samp::n_card * 4),
              both("sampler workspace", (int64_t)fn::samp::workspace_bytes())}});
    }
    // PF1/KVM1: two device PLE staging slots, gated on win.ple()
    if (p.win.ple()) {
        const int64_t pf_slot = int64_t(prefill_stage_rows) * 2560 * 4;
        out.push_back({"prefill staging (PF1)",
                       "FC-PLE1 at prompt rows: two slots of 8,192 rows x 2,560 F32 (one chunk's PLE input e)",
                       {p.single ? one("PLE staging slot 0", 0, pf_slot) : both("PLE staging slot 0", pf_slot),
                        p.single ? one("PLE staging slot 1", 0, pf_slot) : both("PLE staging slot 1", pf_slot)}});
    }
    // PB1/KVM1: the bulk prompt path's arena and window-scoped HC/PLE replicas
    out.push_back({"prefill arena (PB1)",
                   "prompt.h prompt_arena_bytes: S [8192][4][2560], embeddings, mixed rows, the partial, the prompt "
                   "messages (P, EMB, SEL, MOM, DMIX), PLE's full history (when win.ple()), the family scratch",
                   {part{"prompt arena",
                         {prompt_arena_bytes(prompt_chunk_rows, prompt_half_rows, p.single, 0, p.win.ple()),
                          prompt_arena_bytes(prompt_chunk_rows, prompt_half_rows, p.single, 1, p.win.ple())}}}});
    out.push_back({ "HC and PLE replicas (PB1)",
                    "prompt.h prompt_replica_bytes: window-scoped HC sublayer replicas, PLE replicas (when win.ple()), "
                    "and draft norms (when win.head)",
                    { both("replicas", prompt_replica_bytes(p.single, p.ple_kv, p.ple_conv32, p.win)) } });
    return out;
}

bool slot_class(const std::string & name) {
    // KVM1: "index key rings" is a standalone non-pooled slot class (avoids 2 MiB/slot VMM fixed tails)
    return pooled_class(name) || name == "index key rings" || name == "GDN state" ||
           name == "convolution histories" || name == "round and pass (TG1)" || name == "draft round (DR1)" ||
           name == "sampler (SM1)" || name == "KV tier (ME1)";
}

bool pooled_class(const std::string & name) {
    return name == "target KV (K0)" || name == "draft KV (F16)" || name == "target index keys and summaries" ||
           name == "draft index (SP2)";
}

std::vector<buffer_class> lane_classes() {
    return {{"other-reader arena (MU1)",
             "prompt.h prompt_arena_bytes(4096, 2048): the other-reader lane's streams, messages, PLE history and "
             "family scratch",
             {both("lane arena", prompt_arena_bytes(lane_rows, lane_half_rows))}},
            {"other-reader staging (MU1)",
             "FC-PLE1 at prompt rows: one slot of 4,096 rows x 2,560 F32 (the lane's chunk's PLE input e)",
             {both("lane PLE staging", int64_t(lane_rows) * 2560 * 4)}}};
}

int64_t vision_bplane_offset(int32_t rows) {
    return (int64_t(rows) * 16 + 255) / 256 * 256;
}

int64_t vision_plane_bytes(int32_t rows) {
    return vision_bplane_offset(rows) + (int64_t(rows) / 4 + 1) * 16;
}

std::vector<buffer_class> vision_classes(const vision_params & p) {
    // VIS1B (p.host_weights): the weight part and the scratch are 0 on the device (Route B borrows them per image)
    // and the fourth class below holds each card's share in pinned host memory instead
    buffer_class w{ "vision weights (VIS1)",
                    "fn/vision/sizes.h weight_bytes: card 0 blocks 0-13 and the patch embedding, card 1 blocks 14-26 "
                    "and the merger; one box: the image token's embedding row (state.h vtr_*); Route B: 0 weight "
                    "bytes, the share is host-pinned below and borrowed per image",
                    {} };
    w.parts.push_back({
        "encoder weights", { p.host_weights ? 0 : p.weights[0], p.host_weights ? 0 : p.weights[1] }
    });
    w.parts.push_back(both("image token row (the draft)", p.token_row ? vision_token_row_bytes : 0));
    buffer_class d{ "vision work (VIS1)",
                    "fn/vision/sizes.h plan_scratch(16,384 patches); a lane's encoder rows 4,096 x 2,560 F32, supplied "
                    "rows lane rows x 1,280 F32 and rope planes",
                    {} };
    d.parts.push_back(both("encoder scratch", p.host_weights ? 0 : p.scratch));
    for (int32_t l = 0; l < 2; ++l) {
        const bool        on   = l < p.lanes;
        const int32_t     rows = on ? p.lane_rows[l] : 0;
        const std::string n    = " (lane " + std::to_string(l) + ")";
        const bool        rw   = on && !p.planes_only;
        d.parts.push_back({
            "encoder rows" + n, { 0, rw ? int64_t(4096) * 2560 * 4 : 0 }
        });
        d.parts.push_back(both("supplied rows" + n, rw ? int64_t(rows) * 1280 * 4 : 0));
        d.parts.push_back(both("rope planes" + n, on ? vision_plane_bytes(rows) : 0));
    }
    buffer_class h{ "vision staging (VIS1)",
                    "fn/vision/sizes.h patch_stage_bytes(16,384): one image's patch rows (card 0); each lane's two "
                    "plane upload slots",
                    {} };
    h.parts.push_back({
        "patch rows", { p.patch_stage, 0 }
    });
    for (int32_t l = 0; l < 2; ++l) {
        h.parts.push_back(both("plane slots (lane " + std::to_string(l) + ")",
                               l < p.lanes ? 2 * vision_plane_bytes(p.lane_rows[l]) : 0));
    }
    std::vector<buffer_class> out{ w, d, h };
    if (p.host_weights) {
        buffer_class hw{ "vision host weights (VIS1B)",
                         "Route B: each card's converted share, the exact bytes vision::device_weights::copy_to_host "
                         "saves from one upload of the same share (fn/vision/sizes.h weight_bytes a card); pinned, "
                         "not mapped; the device arena is cudaMalloc'd at each borrow and freed when the queue drains",
                         {} };
        hw.parts.push_back({
            "converted weights", { p.weights[0], p.weights[1] }
        });
        out.push_back(std::move(hw));
    }
    return out;
}

buffer_class chunk_class(int32_t chunk_rows) {
    // 3,072-row chunks run as two 1,536-row tiles whose buffers are live together (one tile's transfer beside the
    // other's compute); the fallback is one 1,536-row tile (fnfl-prefill-design.md section 3)
    const int32_t tiles = chunk_rows > fn::experts::ep_max_rows ? 2 : 1;
    const int64_t b = chunk_rows / tiles;
    buffer_class c{"prefill chunk buffers (" + std::to_string(chunk_rows) + " rows)",
                   "wp4/prefill-design.json memory_formulas (F32), per tile; EP1's ep_workspace_bytes once a chunk; "
                   "two input upload slots (fnfl-prefill-design.md section 2)",
                   {}};
    for (int32_t t = 0; t < tiles; ++t) {
        const std::string tn = "tile " + std::to_string(t) + " ";
        c.parts.push_back(both(tn + "two residual buffers", 2 * b * 4 * fn::n_embd * 4));
        c.parts.push_back(both(tn + "output partial and peer scratch", 2 * b * fn::n_embd * 4));
        c.parts.push_back(both(tn + "shared full input", b * fn::n_embd * 4));
        c.parts.push_back(both(tn + "GDN projected values (> QSA Q, gate, K, V)", b * (5120 + 3072 + 48) * 4));
        c.parts.push_back(both(tn + "retained hidden for the draft (own half)", b * 4 * (fn::n_embd / 2) * 4));
    }
    c.parts.push_back(both("EP1 workspace (" + std::to_string(b) + " rows)",
                           (int64_t)fn::experts::ep_workspace_bytes(static_cast<int32_t>(b))));
    c.parts.push_back(
        both("input upload slots x 2 (ids, positions, PLE input F32)", 2LL * chunk_rows * (4 + 4 + fn::n_embd * 4)));
    return c;
}

} // namespace fn::model
