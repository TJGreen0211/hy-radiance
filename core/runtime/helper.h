/* helper.h -- an expert-helper card's link to its paired rank (notes/backlog/design/E-01.md).
 *
 * A helper is a card that is not a rank (E-01 D1): it holds routed experts and computes their
 * slots, while the ranks keep tensor parallelism as it is. This file is the link of card E-01a: the
 * rank's copy-out into the helper's inbox, the helper's queue, the partial back into the rank's
 * outbox, and the two marks that order them (E-01 D8). The helper's op is a stand-in: it checks the
 * inbox, waits as long as a stress run says, and writes a zero partial whose every 16 bytes carry
 * the handshake number. The rank adds nothing from it, so output is byte-identical; E-01d swaps in
 * the five real ops and the gather's addend.
 *
 * Per routed layer of a pass the paired rank makes one handshake n (a count each side keeps, one up
 * a handshake; the marks themselves are flags, E-01 D8 option b, since the AQL barrier-value packet
 * a monotonic counter would need is an extension these queues do not take):
 *   rank:          one dispatch (copy-out: latent codes, scales, ids, weights, and a header with n
 *                  and the row count, into the inbox; then store S_in = 0)
 *                  ... the rank's own experts and shared arm ...
 *                  wait S_out == 0, which re-arms S_out (0 -> -1) as it passes
 *                  | (check) read the partial, count every 16 B not stamped n
 *   helper queue:  wait S_in == 0 | store S_in = 1 | stand-in op: partial into the outbox |
 *                  store S_out = 0
 * S_in starts at 1, S_out at 1. Each side re-arms the flag it waited on, in order on the queue that
 * waited, before anything behind the wait: the rank's wait is also its packet's completion signal,
 * decremented as it completes (RAD_WAIT_CONSUME); the helper stores S_in = 1 right behind its wait.
 * The other side sets a flag only after a mark that follows that re-arm, so a set never meets a flag
 * still set from the handshake before. (A re-arm on another queue is unordered with the wait: with
 * the copy-out on its own stream and the S_out re-arm in it, a stress run read previous handshakes'
 * partials.) The rank's part is one dispatch and one queue wait a routed layer; the helper's queue
 * does the rest. The waits
 * are queue-level (rad_stream_wait_value), so neither side depends on which thread issued first: an
 * event wait binds to the last record issued and would pass on a previous handshake's. Each flag
 * lives in the memory of the box it publishes (S_in and the inbox in the helper's VRAM, S_out and
 * the outbox in the rank's), all uncached: writes from one stream into two memories are not ordered
 * with each other, and a fine-grained VRAM word another card writes never releases a queue wait
 * (both measured, notes/backlog/measurements/E-01a.md).
 *
 * Everything the rank issues is fixed for a pass (the flags are constants, and the handshake count
 * lives on the rank's card, advanced by the copy-out kernel), so a recorded pass records the
 * copy-out dispatch and the queue wait and replays them unchanged: the rank's calls cut no stretch
 * out of the tape. Recording and live issue run the same calls. The helper's queue is
 * issued by its own thread, which runs a bounded distance ahead of the rank and polls (never blocks
 * in a host wait: on an idle server that would read as a stalled device to the stuck-exit watch).
 *
 * The copy-out runs on a stream of its own on the rank's card, ordered behind the quantiser by a
 * card-local event: its writes cross the helper's link, and a link in its idle power state (ASPM L1)
 * takes ~200 us to wake (measured: E-01a). On the rank's own queue that stall held every op behind
 * it, ~8 ms a step at 5 agents; beside it, the rank's queue meets the helper only at its wait.
 * The link keep-alive (on by default; RADIANCE_HELPER_KEEPALIVE=0 turns it off) keeps the link awake
 * (a sleeping kernel on the helper that reads host memory every few microseconds), which takes the
 * wake out of the round trip; with both, K = 1 is within +3 % of K = 0 at c1-c8 and 5 x 100K.
 *
 * Passes taller than kHelperMaxRows rows skip this link, as does any pass on a rank that is not
 * paired with a helper. E-01f adds a second link beside it for those (Opts::max_rows, the "tall"
 * link): the same protocol and kernels at up to kHelperTallRows rows, with a chain of its own on its
 * own helper queue, so a decode handshake never waits behind a prefill one or pays its launches. */
#pragma once
#include "rad_device.h"
#include "helper_ops.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace rad {

constexpr int     kHelperMaxRows   = 64;
constexpr int     kHelperParts     = 4;
constexpr int64_t kHelperInRowMax  = 4096;    /* copy-out bytes a row; Hy4's is 1,712 (E-01 D5) */
constexpr int64_t kHelperOutRowMax = 8192;    /* partial bytes a row; Hy4's f32 latent is 6,144 */
constexpr int     kHelperRing      = 8192;    /* timing samples kept */
/* The inbox's mask words (the experts the ranks dropped at this layer, which the helper computes):
 * at a fixed offset past the largest payload, `HelperHdr::pad[0]` of them. */
constexpr int64_t helper_mask_off(int64_t max_rows, int64_t in_row_max) { return 64 + max_rows * in_row_max; }
constexpr int64_t  kHelperMaskOff   = helper_mask_off(kHelperMaxRows, kHelperInRowMax);
constexpr uint32_t kHelperMaskWords = 16;
/* The tall link (E-01f): a prefill pass, up to a 4,096-token chunk; its rows are Hy4's exactly
 * (1,712 bytes in, a 3,072-byte bf16 partial back) rounded up, so its boxes stay 8 and 12 MiB. */
constexpr int     kHelperTallRows     = 4096;
constexpr int64_t kHelperTallInRow    = 2048;
constexpr int64_t kHelperTallOutRow   = 3072;

/* The inbox's first 64 bytes. */
struct HelperHdr {
    uint64_t n;
    uint32_t rows, layer, in_bytes, out_row;
    uint32_t pad[10];
};
static_assert(sizeof(HelperHdr) == 64, "the inbox header is one 64-byte line");

/* One copy-out part: `rows` rows of `row_bytes` (a multiple of 4) from `src`. */
struct HelperSeg {
    const void* src;
    int64_t     row_bytes;
};

/* Counters, in device memory of the card that counts them. Rank's: [0] wrong 16-byte words read in
 * partials, [1] handshakes with any, [2] first such n, [3] last, [4] handshakes checked. Helper's:
 * the same for inbox headers that did not carry the expected n. */
struct HelperCount {
    uint32_t bad_words, bad_handshakes, first, last, checked, pad[3];
};

/* A timing sample, rank clock: the copy-out's start, just before the wait, just after it. */
struct HelperStamp {
    uint64_t n, t_send, t_pre, t_post;
};

class HelperLink {
public:
    struct Opts {
        int  helper_dev = -1;
        int  rank_dev   = -1;
        int  rank       = 0;     /* the paired rank (E-01 D4: helper h with rank h mod tp) */
        int  index      = 0;     /* h */
        bool check  = false;     /* the rank checks every partial's stamps */
        bool stress = false;     /* random issue delays on both threads and device delays on the helper */
        bool probe  = false;     /* the rank waits right after its mark: times the round trip itself */
        bool timing = false;     /* stamps around the rank's wait */
        bool keepalive = false;  /* keep the helper's link out of its idle power state (ASPM L1) */
        bool side = false;       /* the copy-out on a stream of its own (else on the rank's queue): off,
                                  * an R9700 has 4 queue slots and the engine holds 4 on the rank card */
        /* The passes the link serves and its rows' widths: decode's by default; the tall link's
         * (kHelperTall*) need the real op. */
        int     max_rows    = kHelperMaxRows;
        int64_t in_row_max  = kHelperInRowMax;
        int64_t out_row_max = kHelperOutRowMax;
        /* The helper's real op (helper_ops.h), ready before open; null runs the stand-in. */
        class HelperOps* ops = nullptr;
    };
    HelperLink() = default;
    HelperLink(const HelperLink&) = delete;
    HelperLink& operator=(const HelperLink&) = delete;
    ~HelperLink() { close(); }

    /* Allocates the boxes and marks, enables peer access both ways and starts the helper's thread.
     * Called with any device bound; leaves the rank's bound. */
    int  open(const Opts& o);
    /* Stops the thread (releasing a queue parked on a wait) and frees everything. */
    void close();
    bool on() const { return open_; }
    /* The helper computes real partials (not the stand-in), into partial(): bf16 rows the gather adds. */
    bool computes() const;
    const void* partial() const { return outbox_; }
    int  rank() const { return o_.rank; }
    int  max_rows() const { return o_.max_rows; }
    const Opts& opts() const { return o_; }

    /* The rank's thread, on stream `s` of the rank's card. send copies `n_seg` parts of `rows` rows
     * and marks; recv waits for the partial (and checks it) if a send is outstanding. A pass the
     * link does not serve (too tall, a part too wide) is no handshake at all: both return RAD_OK. */
    int  send(RadStream s, int layer, const HelperSeg* seg, int n_seg, int64_t rows, int64_t out_row,
              const uint32_t* mask = nullptr, uint32_t mask_words = 0);
    int  recv(RadStream s, int layer);
    /* Handshakes the link has made from the rank's host calls (send, live or recording). A replay
     * makes the ones its recording counted without them, and says so with played(n) before it is
     * submitted: the helper's thread queues a handshake only once the rank has asked for it, so an
     * idle link has no wait parked on the helper's queue (one keeps the card busy at full clock). */
    uint64_t sent() const { return n_rank_.load(std::memory_order_relaxed); }
    void played(uint64_t n);

    /* Counters and timing percentiles so far, one line. Reads device memory through the helper
     * thread's stream copies, so it is cheap and may run while passes are in flight. */
    std::string report();

private:
    void helper_main();
    int  snapshot(HelperCount* rank_c, HelperCount* helper_c, uint64_t* card_n, std::vector<HelperStamp>* stamps);

    Opts o_;
    bool open_ = false;
    /* helper card (uncached): inbox and S_in */
    uint8_t*  inbox_ = nullptr;
    uint64_t* s_in_  = nullptr;   /* [0] the flag, [8] the stop word close() sets (helper's re-arm skips) */
    /* rank card (uncached): outbox and S_out */
    uint8_t*  outbox_ = nullptr;
    uint64_t* s_out_  = nullptr;
    /* counters and stamps (device memory, each on the card that writes it) */
    HelperCount* rank_cnt_   = nullptr;
    HelperCount* helper_cnt_ = nullptr;
    HelperStamp* stamps_     = nullptr;
    uint64_t*    ctr_        = nullptr;   /* rank card: [0] the handshake count (copy-out), [1] the waits' (stamps) */
    /* pinned host staging for report() */
    void* host_stage_ = nullptr;

    /* rank thread only: sends issued live or recorded (a play issues them without the host; the
     * card's count, ctr_, is the true one). Read by report() on the helper's thread. */
    std::atomic<uint64_t> n_rank_{0};
    bool     pending_ = false;
    int64_t  inbox_bytes_ = 0, outbox_bytes_ = 0;
    int64_t  pend_rows_ = 0, pend_out_ = 0;
    uint32_t rng_rank_ = 0x9E3779B9u;

    /* helper thread */
    std::thread       th_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> started_{false};
    std::atomic<int>  thread_rc_{0};
    std::atomic<uint64_t> n_helper_{0};   /* handshakes the helper has issued */
    std::atomic<uint64_t> n_played_{0};   /* handshakes replays made (played) */
    /* The helper's thread sleeps here while no handshake is asked for; the rank wakes it. */
    std::mutex              wake_mu_;
    std::condition_variable wake_cv_;
    std::atomic<bool>       asleep_{false};
    void wake();
    RadStream         hs_ = nullptr;      /* the helper's queue */
    /* rank card: the copy-out's own stream, behind a card-local event on the rank's stream, so a
     * copy that waits for the helper's link to wake never holds the rank's queue */
    RadStream         side_ = nullptr;
    RadEvent          side_ev_ = nullptr;
    /* the keep-alive: its thread, stream and a pinned word its kernel reads */
    std::thread       ka_;
    void*             ka_word_ = nullptr;
    std::atomic<bool> report_busy_{false};
    double            khz_rank_ = 0.0;
};

}  /* namespace rad */

/* helper.hip's launchers (stubs returning -1 in a build without HIP). */
/* The rank's half of a handshake in one dispatch: the copy-out, then mark S_in (`s_out` unused). */
extern "C" int rad_hl_send_launch(uint8_t* inbox, uint64_t* s_in, uint64_t* s_out, const rad::HelperSeg* seg,
                                  int n_seg, uint32_t rows, uint64_t* ctr, uint32_t layer, uint32_t out_row,
                                  rad::HelperStamp* stamps, void* stream, const uint32_t* mask, uint32_t mask_words,
                                  uint32_t max_rows, uint32_t in_row_max);
extern "C" int rad_hl_mark_launch(uint64_t* word, uint64_t v, void* stream);
/* The helper's re-arm of S_in: stores 1 unless the stop word is set, so a closing link's queued
 * waits all pass. */
extern "C" int rad_hl_rearm_launch(uint64_t* word, const uint64_t* stop, void* stream);
extern "C" int rad_hl_standin_launch(const uint8_t* inbox, uint8_t* outbox, uint64_t n, uint64_t delay_ticks,
                                     rad::HelperCount* cnt, void* stream);
extern "C" int rad_hl_stamp_launch(rad::HelperStamp* stamps, int which, uint64_t* ctr, void* stream);
extern "C" int rad_hl_check_launch(const uint8_t* outbox, uint32_t rows, uint32_t out_row, const uint64_t* ctr,
                                   rad::HelperCount* cnt, void* stream);
extern "C" int rad_hl_init_launch(rad::HelperCount* cnt, void* stream);
extern "C" int rad_hl_clock_khz(int device);
/* One workgroup that sleeps for `us` of the card's clock, reading the pinned host word between
 * sleeps: a link transaction every few microseconds keeps the link out of L1. */
extern "C" int rad_hl_keepalive_launch(const uint32_t* host_word, uint32_t us, void* stream);
/* The expert helper's ops (helper_ops.h): the handshake's rows into fixed buffers, its slots' local
 * experts and its layer's weight tables; then its partial's rows into the rank's outbox. */
extern "C" int rad_hl_prep_launch(const uint8_t* inbox, uint8_t* xq, float* xs, int32_t* lid, float* lew,
                                  const int32_t* remap, void* const* tabs_all, void** tabs_cur,
                                  uint32_t* cur, uint32_t n_layer, uint32_t n_expert, uint32_t n_embd,
                                  uint32_t s_bytes, uint32_t top_k, uint32_t n_tab, uint32_t max_rows,
                                  uint32_t in_row_max, void* stream);
/* `allow` 0 (the tall chain): no early answer, since one workgroup zeroing megabytes is slower than
 * the chain's own zero partial. */
/* SwiGLU over the first *live rows of gate_up [*, 2n] into y [*, n] (the tall chain's; helper.hip). */
extern "C" int rad_hl_swiglu_launch(const uint16_t* gu, uint16_t* y, const int32_t* live, uint32_t n, float limit,
                                    void* stream);
extern "C" int rad_hl_tick_launch(uint64_t* ring, uint32_t slot, uint32_t n_slots, const uint32_t* cur, void* stream);
extern "C" int rad_hl_early_launch(uint8_t* outbox, uint64_t* s_out, uint32_t* cur, uint32_t row_bytes,
                                   uint32_t allow, void* stream);
extern "C" int rad_hl_mark_late_launch(uint64_t* word, const uint32_t* cur, void* stream);
extern "C" int rad_hl_put_launch(const uint16_t* part, uint8_t* outbox, const uint32_t* cur, uint32_t row_bytes,
                                 uint32_t out_row_max, uint32_t max_rows, void* stream);
