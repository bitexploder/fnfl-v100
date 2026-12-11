#pragma once

// VIS1 Stage B: the vision service, the prompt path's image feed (prefill.h pf_images). It holds the projector on both
// cards of the box that embeds (card 0: blocks 0 .. 13 and the patch embedding; card 1: blocks 14 .. 26 and the
// merger) and encodes an image when a chunk first holds its rows, into its read lane's encoder rows on card 1. Each
// chunk's image runs are then copied out of them, card c's half of the 2,560 columns into card c's supplied rows
// (packed in run order), and the chunk's rope planes and block planes uploaded, so the chunk's embed_supply and rotary
// sites read them. All of its memory is the model's vision classes (fn/model/state.h vision_classes, reserved by the
// loader for load_params::mmproj; on the split's front the work class is the unused other-reader arena).
//
// Slices (the ticket's writers rule). fill queues each image its chunk reaches that the lane does not hold; one
// encoder serves both lanes, so the queue's images encode one after another. On the multi-slot engine's job steps
// (sliced) the chunk's first steps are encode_step calls, each a slice of encoder blocks completed before it returns,
// so other slots' rounds run between them; the chunk's first layer group follows its last image. Otherwise fill
// encodes before returning. A failed or abandoned read drops its lane's queue (forget).
//
// Ordering (the host waits for a plane upload slot's previous copy, embed's patch staging and each slice's end):
//   card 0's encoder stream: [wait: card 1 copied the previous residual] embed, blocks 0 .. 13, record `blocks`;
//   card 1's encoder stream: wait `blocks`, copy the residual, record `copied`, blocks 14 .. 26, the merger into the
//     lane's encoder rows; then [wait: the target streams' tails, recorded at fill, so the lane's previous chunk has
//     read its supplied rows] the run's copies into both cards' supplied rows, and after the chunk's last image,
//     record `supplied`;
//   each target stream: wait `supplied`, then the plane uploads (stream order after the previous chunk's readers).
// A lane's encoder rows hold the last image it encoded (its slot, cell and digest); a chunk whose image is held
// copies at fill without encoding again, so an image whose rows straddle two chunks is encoded once unless another
// image came between them in that lane.

#include "fn/model/model.h"
#include "fn/model/prompt.h"
#include "fn/runtime/image_rows.h"
#include "fn/runtime/prefill.h"
#include "fn/runtime/target.h"
#include "fn/vision/borrow.h"
#include "fn/vision/encoder.h"
#include "fn/vision/weights.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fn::runtime {

class vision_service final : public pf_images {
  public:
    vision_service() = default;
    ~vision_service() override;
    vision_service(const vision_service &)             = delete;
    vision_service & operator=(const vision_service &) = delete;

    // the projector file at path into m's vision classes: read and resolved (weights.h load_host), the FP16 range
    // proof, each card's share converted and placed, the two encoders on their class memory. False (err) when the
    // classes are missing (the load reserved none) or differ from the plan, or the file is refused.
    // VIS1B (Route B, host_weights): the classes hold no device weights or scratch (the load reserved the pinned
    // "vision host weights (VIS1B)" instead); boot converts each share once on the owned upload path, saves its exact
    // bytes to that class, frees the arena, and the encoders and their scratch stay unallocated until borrow.
    // chunk (0: vision::enc_chunk) is the encoder's product chunk of Route B's borrowed scratch.
    // stream (--fnfl-mmproj-host-stream, only with host_weights): the borrowed weight arena is not the whole share
    // but plan_stages' rotating stage arena (one block at a time: card 0's stage 0 carries the patch embedding,
    // card 1's last stage the merger); borrow() gates on scratch + that arena + slack and each stage is H2D'd just
    // before the stage's kernels (stream_stage), reusing the arena as the encoder advances
    bool init(model::model & m, const std::string & path, std::string & err, bool host_weights = false,
              int32_t chunk = 0, bool stream = false);
    // the split's back: the planes and block planes only (it embeds nothing; model::vision_params::planes_only)
    bool init_planes(model::model & m, std::string & err);
    // tests (split-test's image case): an image's rows [nx ny][2,560] F32 from rows(span, out) in place of the encoder
    // (the vision classes reserved without weights or scratch)
    using synthetic_rows = std::function<void(const image_span &, float *)>;
    bool init_synthetic(model::model & m, const synthetic_rows & rows, std::string & err);
    // after init or init_synthetic, one box: the image token's embedding row on each card (the weights class's token
    // row, state.h vtr_*), embedded with t's token_embd slices as embed_rows and embed_join embed a prompt row, so the
    // draft's input at the supplied rows is the token's, bitwise (prompt_chunk::draft_e). Synchronous. Nothing when
    // the load reserved no row; false (err) then if `drafts` (the box drafts over the rows it supplies)
    bool token_row(target & t, bool drafts, std::string & err);

    bool fill(target & t, int32_t lane, const image_chunk & h, model::prompt_chunk & c, bool sliced, std::string & err)
        override;
    bool pending(int32_t lane) const override;
    bool encode_step(int32_t lane, int32_t blocks, std::string & err) override;
    void forget(int32_t lane) override;

    // fill's work for slot `slot` with ledger `rows`, its prepared images px (px(i): image i's, or null) and its
    // compute streams (card 0, card 1); fill passes the target's (and vis-test its own)
    using pixels = std::function<std::shared_ptr<const vision::prepared>(size_t)>;
    bool fill_rows(int32_t               slot,
                   const image_rows &    rows,
                   const pixels &        px,
                   void * const          streams[2],
                   int32_t               lane,
                   const image_chunk &   h,
                   model::prompt_chunk & c,
                   bool                  sliced,
                   std::string &         err);

    int32_t lanes() const { return lanes_; }

    int64_t encodes() const { return encodes_; }  // images encoded since init

  private:
    struct held {
        int32_t  slot   = -1;
        int64_t  cell   = -1;
        uint64_t digest = 0;
        int32_t  nx = 0, ny = 0;
    };

    enum class mode : int32_t { encoder, planes, synthetic };

    // an image a lane's chunk waits for (fill, sliced or not), encoded by encode_step in queue order: its run of the
    // chunk and where that run's rows go in the lane's supply (packed), the chunk's target streams, and its slices
    struct queued {
        int32_t                                 lane = -1, slot = -1;
        image_span                              span;
        std::shared_ptr<const vision::prepared> img;
        image_run                               run;
        int64_t                                 done       = 0;
        void *                                  streams[2] = { nullptr, nullptr };
        int32_t                                 steps      = 0;
        double                                  wall_s     = 0;
    };

    bool queue_rows(int32_t               slot,
                    const image_rows &    rows,
                    const pixels &        px,
                    void * const          streams[2],
                    int32_t               lane,
                    const image_chunk &   h,
                    model::prompt_chunk & c,
                    std::string &         err);
    // VIS1B (Route B): the lane's chunk will encode at least one new image (queue_rows, replaying its held rule
    // against a copy of the lane's held state: held-only chunks never borrow)
    bool will_encode(int32_t slot, const image_rows & rows, int32_t lane, const image_chunk & h) const;
    // VIS1B: the device borrow. Gate: cudaMemGetInfo on each card must show the arena, the scratch and 64 MiB of
    // slack (a full box refuses the image, it does not risk an allocation failure in a running round). Then one
    // arena and one scratch cudaMalloc a card, one flat H2D copy of each pinned share, the encoders on the scratch,
    // device_weights::place on the arena (no conversion: the boot's upload produced these exact bytes). Stream mode
    // (--fnfl-mmproj-host-stream): the arena is plan_stages[c].arena (one stage), the gate counts it instead of the
    // whole share, and nothing is copied at borrow - stream_stage copies each stage just before its kernels
    bool borrow(std::string & err);
    // VIS1B stream: stage `idx` of card c's pinned share into the head of the borrowed arena. The card's encoder
    // stream drains first (the arena's previous stage dies only when the queued kernels are done with it), then the
    // stage's one or two H2D copies queue on the same stream, ahead of the stage's kernels that follow
    bool stream_stage(int32_t c, size_t idx, std::string & err);
    // VIS1B: the encoders down, both arenas and both scratch frees, the streams drained; idempotent, runs when the
    // image queue empties (encode_step, forget) and at release. The lane's encoder rows and supplies are class
    // memory and stay - only the weights and scratch are borrowed.
    // A borrow that failed part way is returned too (borrow_set holds what it took; s5).
    void unborrow();
    // the queue front's next encoder blocks, at most `budget` (next_ onward): the patch embedding before block 0, the
    // residual's copy to card 1 before block vision_split, the merger into the lane's encoder rows after the last
    bool advance(int32_t budget, std::string & err);
    bool synthetic(const image_span & s, int32_t lane, std::string & err);  // the tests' rows into the lane's
    bool copy_run(int32_t lane, const image_run & u, int64_t done, std::string & err);
    bool supplied(void * const streams[2], std::string & err);  // the target streams wait for the supply copies
    bool own_stream(std::string & err);
    bool attach(model::model & m, std::string & err);           // the lanes' parts and the events
    void release();

    model::model *         m_    = nullptr;
    mode                   mode_ = mode::encoder;
    synthetic_rows         synth_;
    void *                 s1_     = nullptr;  // card 1's copy stream (the encoder's; else own_s1_)
    void *                 own_s1_ = nullptr;
    vision::device_weights w_[2];
    vision::encoder        enc_[2];
    // VIS1B (Route B): the projector is pinned host memory; the device shares (a weight arena and the encoders'
    // scratch) exist only between borrow (a chunk will encode) and unborrow (the queue drained)
    bool host_mode_ = false;
    // VIS1B stream (--fnfl-mmproj-host-stream): the arena is one stage at a time (stage_[c] from plan_stages), and
    // each stage is H2D'd just before its kernels; the encoder runs one block per slice so a stage lives exactly
    // while its block runs, then the next stage overwrites the arena's head after the card's stream drains
    bool      host_stream_     = false;
    bool      borrowed_        = false;
    int32_t   chunk_           = vision::enc_chunk;  // Route B's borrowed scratch chunk (init's chunk, 0: enc_chunk)
    vision::borrow_set bs_;  // the borrowed arenas and scratch (borrow to unborrow)
    vision::stage_plan stage_[2];                 // the stream mode's stage plan (computed once at init)
    int32_t                lanes_        = 0;
    int32_t                lane_rows_[2] = { 0, 0 };
    held                   held_[2];
    float *                rows_[2]      = { nullptr, nullptr };  // lane: encoder rows (card 1)
    float *                supply_[2][2] = {
        { nullptr, nullptr },
        { nullptr, nullptr }
    };  // lane, card
    uint8_t * planes_[2][2] = {
        { nullptr, nullptr },
        { nullptr, nullptr }
    };  // lane, card (device)
    uint8_t * slots_[2][2] = {
        { nullptr, nullptr },
        { nullptr, nullptr }
    };  // lane, card (host, 2 each)
    int32_t                                      turn_[2]   = { 0, 0 };
    void *                                       ev_blocks_ = nullptr, *ev_copied_ = nullptr, *ev_supplied_ = nullptr;
    void *                                       ev_tail_[2]     = { nullptr, nullptr };
    void *                                       ev_up_[2][2][2] = {};  // lane, card, slot
    std::vector<model::prompt_chunk::supply_run> runs_[2];
    const float *      tok_full_[2] = { nullptr, nullptr };             // card: the image token's row (token_row)
    std::deque<queued> queue_;
    int32_t            next_    = 0;  // the queue front's next encoder block (0: not begun)
    int64_t            encodes_ = 0;
};

}  // namespace fn::runtime
