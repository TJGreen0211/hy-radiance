/* helper.cpp -- the expert-helper link's host half. See helper.h. */
#include "helper.h"

#include "device/device.h"
#include "rad_internal.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
/* A build without HIP has no helper cards: the engine refuses `expert-helpers` there before any of
 * these could run. */
extern "C" int rad_hl_send_launch(uint8_t*, uint64_t*, uint64_t*, const rad::HelperSeg*, int, uint32_t, uint64_t*,
                                  uint32_t, uint32_t, rad::HelperStamp*, void*, const uint32_t*, uint32_t,
                                  uint32_t, uint32_t) { return -1; }
extern "C" int rad_hl_mark_launch(uint64_t*, uint64_t, void*) { return -1; }
extern "C" int rad_hl_rearm_launch(uint64_t*, const uint64_t*, void*) { return -1; }
extern "C" int rad_hl_standin_launch(const uint8_t*, uint8_t*, uint64_t, uint64_t, rad::HelperCount*, void*) {
    return -1;
}
extern "C" int rad_hl_stamp_launch(rad::HelperStamp*, int, uint64_t*, void*) { return -1; }
extern "C" int rad_hl_check_launch(const uint8_t*, uint32_t, uint32_t, const uint64_t*, rad::HelperCount*, void*) {
    return -1;
}
extern "C" int rad_hl_init_launch(rad::HelperCount*, void*) { return -1; }
extern "C" int rad_hl_clock_khz(int) { return -1; }
extern "C" int rad_hl_keepalive_launch(const uint32_t*, uint32_t, void*) { return -1; }
extern "C" int rad_hl_tick_launch(uint64_t*, uint32_t, uint32_t, const uint32_t*, void*) { return -1; }
extern "C" int rad_hl_swiglu_launch(const uint16_t*, uint16_t*, const int32_t*, uint32_t, float, void*) { return -1; }
#endif

namespace rad {

namespace {

constexpr int64_t kStampBytes  = (int64_t)sizeof(HelperStamp) * kHelperRing;
constexpr int64_t kStageBytes  = 2 * (int64_t)sizeof(HelperCount) + 64 + kStampBytes;
/* Handshakes the helper's thread issues at a time, and how many such groups it keeps queued ahead
 * of the rank. A routed decode step makes one handshake a routed layer (41 on Hy4), so three
 * groups of 32 cover more than two steps. A stress run keeps the helper barely ahead, so its random
 * issue delays land where they can matter: behind the rank's mark. */
constexpr int kGroup = 32, kGroupsAhead = 3;
constexpr int kStressGroup = 1, kStressAhead = 1;
/* Log the counters this often (handshakes). */
constexpr uint64_t kReportEvery = 1u << 15;

void nap_us(int64_t us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }

double pct(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (double)(v.size() - 1) + 0.5))];
}

}  /* namespace */

int HelperLink::open(const Opts& o) {
    if (open_) return RAD_E_STATE;
    o_ = o;
    stop_ = false;
    started_ = false;
    thread_rc_ = 0;
    n_rank_.store(0);
    n_helper_ = 0;
    pending_ = false;
    if (o.max_rows < 1 || o.in_row_max < 16 || o.in_row_max % 16 || o.out_row_max < 16 || o.out_row_max % 16 ||
        (o.max_rows > kHelperMaxRows && !(o.ops && o.ops->ready()))) {
        RAD_ERR("expert helper %d: a link of %d rows (%lld and %lld bytes a row) is not one it serves%s", o.index,
                o.max_rows, (long long)o.in_row_max, (long long)o.out_row_max,
                o.max_rows > kHelperMaxRows ? " (a tall link needs the real op)" : "");
        return RAD_E_INVAL;
    }
    inbox_bytes_ = helper_mask_off(o.max_rows, o.in_row_max) + 4 * kHelperMaskWords;
    outbox_bytes_ = (int64_t)o.max_rows * o.out_row_max;
    const int khz = rad_hl_clock_khz(o.rank_dev);
    khz_rank_ = khz > 0 ? (double)khz : 100000.0;
    /* Both ways: the rank writes the inbox and S_in, the helper the outbox and S_out. */
    RAD_TRY(rad_dev_enable_peer(o.rank_dev, o.helper_dev));
    RAD_TRY(rad_dev_enable_peer(o.helper_dev, o.rank_dev));

    auto fail = [&](const char* what) {
        RAD_ERR("expert helper %d: %s: %s", o.index, what, rad_dev_last_error());
        open_ = true;   /* so close() frees what was made */
        close();
        return RAD_E_DEVICE;
    };
    RAD_TRY(rad_dev_set(o.helper_dev));
    inbox_ = (uint8_t*)rad_dev_alloc_uncached(inbox_bytes_);
    s_in_ = (uint64_t*)rad_dev_alloc_uncached(256);
    helper_cnt_ = (HelperCount*)rad_dev_alloc(sizeof(HelperCount), RAD_MEM_DEVICE);
    if (!inbox_ || !s_in_ || !helper_cnt_) return fail("no helper-card memory for the inbox and its mark");
    {
        RadStream t = nullptr;
        if (rad_stream_create(&t, 0) < 0) return fail("no stream on the helper card");
        int rc = rad_memset_async(s_in_, 0, 256, t);
        if (rc >= 0) rc = rad_hl_mark_launch(s_in_, 1, t);   /* armed; s_in_[1], the stop word, 0 */
        if (rc >= 0) rc = rad_memset_async(inbox_, 0, inbox_bytes_, t);
        if (rc >= 0) rc = rad_hl_init_launch(helper_cnt_, t);
        if (rc >= 0) rc = rad_stream_sync(t);
        rad_stream_destroy(t);
        if (rc < 0) return fail("the helper card's boxes could not be cleared");
    }
    RAD_TRY(rad_dev_set(o.rank_dev));
    outbox_ = (uint8_t*)rad_dev_alloc_uncached(outbox_bytes_);
    s_out_ = (uint64_t*)rad_dev_alloc_uncached(256);
    rank_cnt_ = (HelperCount*)rad_dev_alloc(sizeof(HelperCount), RAD_MEM_DEVICE);
    stamps_ = (HelperStamp*)rad_dev_alloc(kStampBytes, RAD_MEM_DEVICE);
    ctr_ = (uint64_t*)rad_dev_alloc(256, RAD_MEM_DEVICE);
    host_stage_ = rad_dev_alloc(kStageBytes, RAD_MEM_HOST_PINNED);
    if (!outbox_ || !s_out_ || !rank_cnt_ || !stamps_ || !ctr_ || !host_stage_)
        return fail("no rank-card memory for the outbox and its mark");
    {
        RadStream t = nullptr;
        if (rad_stream_create(&t, 0) < 0) return fail("no stream on the rank card");
        int rc = rad_memset_async(s_out_, 0, 256, t);
        if (rc >= 0) rc = rad_hl_mark_launch(s_out_, 1, t);
        if (rc >= 0) rc = rad_memset_async(outbox_, 0, outbox_bytes_, t);
        if (rc >= 0) rc = rad_memset_async(stamps_, 0, kStampBytes, t);
        if (rc >= 0) rc = rad_memset_async(ctr_, 0, 256, t);
        if (rc >= 0) rc = rad_hl_init_launch(rank_cnt_, t);
        if (rc >= 0) rc = rad_stream_sync(t);
        rad_stream_destroy(t);
        if (rc < 0) return fail("the rank card's boxes could not be cleared");
    }
    /* Only when the copy-out runs beside the rank's queue: each stream is a hardware queue, and an
     * R9700 has four slots for them, so an unused one still costs the rank card a slot. */
    if (o.side && (rad_stream_create(&side_, 0) < 0 || rad_event_create_local(&side_ev_) < 0))
        return fail("no copy-out stream on the rank card");
    if (o.keepalive) {
        RAD_TRY(rad_dev_set(o.helper_dev));
        ka_word_ = rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
        if (!ka_word_) return fail("no pinned word for the link keep-alive");
        std::memset(ka_word_, 0, 64);
        ka_ = std::thread([this] {
            if (rad_dev_set(o_.helper_dev) < 0) return;
            RadStream ks = nullptr;
            if (rad_stream_create(&ks, 0) < 0) return;
            /* 2 ms kernels back to back, two queued, polled (no host wait: see helper.h) */
            RadEvent e[2] = { nullptr, nullptr };
            for (RadEvent& x : e) (void)rad_event_create(&x);
            for (uint64_t k = 0; !stop_.load(std::memory_order_acquire); ++k) {
                RadEvent& x = e[k % 2];
                while (k >= 2 && rad_event_query(x) == 0 && !stop_.load(std::memory_order_acquire)) nap_us(500);
                if (rad_hl_keepalive_launch(static_cast<const uint32_t*>(ka_word_), 2000, ks) < 0 ||
                    rad_event_record(x, ks) < 0)
                    break;
            }
            (void)rad_stream_sync(ks);
            for (RadEvent x : e) if (x) rad_event_destroy(x);
            rad_stream_destroy(ks);
        });
        RAD_TRY(rad_dev_set(o.rank_dev));
    }
    open_ = true;
    th_ = std::thread([this] { helper_main(); });
    while (!started_.load(std::memory_order_acquire) && thread_rc_.load() == 0) nap_us(100);
    (void)rad_dev_set(o.rank_dev);
    if (thread_rc_.load() < 0) {
        RAD_ERR("expert helper %d: its thread could not start: %s", o.index, rad_dev_last_error());
        close();
        return RAD_E_DEVICE;
    }
    RAD_INFO("expert helper %d%s: card %d (%s) paired with rank %d (card %d), passes of up to %d rows; %s, copy-out "
             "%s%s%s%s%s",
             o.index, o.max_rows > kHelperMaxRows ? " (tall)" : "", o.helper_dev,
             dev_pci_address(o.helper_dev).c_str(), o.rank, o.rank_dev, o.max_rows,
             o.ops && o.ops->ready() ? "computes its band's experts (E-01d)" : "stand-in op (E-01a)",
             o.side ? "on its own stream" : "on the rank's queue",
             o.check ? ", partials checked" : "", o.stress ? ", stress delays" : "",
             o.probe ? ", probe: the rank waits right after its mark" : "", o.timing ? ", timed" : "");
    if (o.keepalive) RAD_INFO("expert helper %d: link keep-alive on (a sleeping kernel reads host memory)", o.index);
    return RAD_OK;
}

bool HelperLink::computes() const { return o_.ops && o_.ops->ready(); }

void HelperLink::helper_main() {
    if (rad_dev_set(o_.helper_dev) < 0 || rad_stream_create(&hs_, 0) < 0) {
        thread_rc_ = RAD_E_DEVICE;
        return;
    }
    started_.store(true, std::memory_order_release);
    const int group = o_.stress ? kStressGroup : kGroup;
    const int ahead = o_.stress ? kStressAhead : kGroupsAhead;
    std::vector<RadEvent> ev((size_t)ahead + 1, nullptr);
    for (RadEvent& e : ev) (void)rad_event_create(&e);
    size_t head = 0, tail = 0;   /* events [tail, head) outstanding, as a ring */
    std::mt19937 rng(0x5eed0000u + (uint32_t)o_.index);
    const int khz = rad_hl_clock_khz(o_.helper_dev);
    const uint64_t ticks_us = khz > 0 ? (uint64_t)khz / 1000u : 100u;
    uint64_t n = 0, next_report = kReportEvery;
    int rc = RAD_OK;
    const auto asked = [this] {
        return n_rank_.load(std::memory_order_seq_cst) + n_played_.load(std::memory_order_seq_cst);
    };
    while (!stop_.load(std::memory_order_acquire) && rc >= 0) {
        /* Only what the rank has asked for: a handshake queued ahead of that would park its wait on
         * the helper's queue, which keeps the card busy at full clock while the server idles. The
         * rank asks before it submits (send, played), so the queue still runs ahead of the card. */
        if (asked() <= n) {
            std::unique_lock<std::mutex> lk(wake_mu_);
            asleep_.store(true, std::memory_order_seq_cst);
            if (asked() <= n && !stop_.load(std::memory_order_acquire))
                wake_cv_.wait_for(lk, std::chrono::milliseconds(50));
            asleep_.store(false, std::memory_order_relaxed);
            continue;
        }
        /* The bound: poll the oldest group (never a host wait; see helper.h). */
        int64_t waited = 0;
        while (head - tail >= (size_t)ahead && !stop_.load(std::memory_order_acquire)) {
            const int q = rad_event_query(ev[tail % ev.size()]);
            if (q < 0) { rc = q; break; }
            if (q == 1) { ++tail; break; }
            const int64_t nap = waited < 2000 ? 20 : 500;
            nap_us(nap);
            waited += nap;
        }
        if (rc < 0 || stop_.load(std::memory_order_acquire)) break;
        const uint64_t want = asked();
        for (int g = 0; g < group && rc >= 0 && n < want; ++g) {
            ++n;
            if (o_.stress && rng() % 16u == 0) nap_us((int64_t)(rng() % 500u));
            const uint64_t delay = o_.stress && rng() % 8u == 0 ? ticks_us * (rng() % 200u) : 0;
            rc = rad_stream_wait_value(hs_, s_in_, 0, ~0ull, RAD_WAIT_EQ);
            if (rc >= 0) rc = rad_hl_rearm_launch(s_in_, s_in_ + 1, hs_);
            if (rc >= 0 && computes()) {
                rc = o_.ops->issue(hs_, inbox_, outbox_, (uint32_t)o_.out_row_max, s_out_);   /* marks S_out */
            } else if (rc >= 0) {
                rc = rad_hl_standin_launch(inbox_, outbox_, n, delay, helper_cnt_, hs_);
                if (rc >= 0) rc = rad_hl_mark_launch(s_out_, 0, hs_);
            }
        }
        if (rc >= 0) rc = rad_event_record(ev[head % ev.size()], hs_);
        ++head;
        n_helper_.store(n, std::memory_order_release);
        if (n >= next_report && rc >= 0) {
            next_report = n + kReportEvery;
            RAD_INFO("%s", report().c_str());
        }
    }
    if (rc < 0) {
        thread_rc_ = rc;
        RAD_ERR("expert helper %d: the helper's queue failed after handshake %llu: %s", o_.index,
                (unsigned long long)n, rad_dev_last_error());
    }
    /* With the real op the queue stays parked on its next wait at close (see close()): the
     * events behind the handshakes issued ahead stay queued, so they are left, not destroyed. */
    if (computes()) return;
    (void)rad_stream_sync(hs_);
    for (RadEvent e : ev) if (e) rad_event_destroy(e);
}

int HelperLink::send(RadStream s, int layer, const HelperSeg* seg, int n_seg, int64_t rows, int64_t out_row,
                     const uint32_t* mask, uint32_t mask_words) {
    if (!open_ || rows <= 0 || rows > o_.max_rows || out_row <= 0 || out_row > o_.out_row_max ||
        out_row % 16 || n_seg <= 0 || n_seg > kHelperParts)
        return RAD_OK;
    if (pending_) RAD_TRY(recv(s, layer));   /* a pass that sent twice without a gather between */
    if (o_.stress) {
        rng_rank_ = rng_rank_ * 1664525u + 1013904223u;
        if ((rng_rank_ >> 8) % 64u == 0) nap_us((int64_t)((rng_rank_ >> 16) % 300u));
    }
    const uint64_t n = n_rank_.fetch_add(1, std::memory_order_seq_cst) + 1;
    wake();
    /* The copy-out beside the rank's queue, behind everything issued there so far (the quantiser
     * and the router that wrote what it copies). Nothing overwrites those rows before the rank's
     * wait on this handshake, which follows the copy. */
    RadStream cs = s;
    if (o_.side) {
        if (rad_event_record(side_ev_, s) < 0 || rad_event_wait(side_, side_ev_) < 0) return RAD_E_DEVICE;
        cs = side_;
    }
    if (rad_hl_send_launch(inbox_, s_in_, s_out_, seg, n_seg, (uint32_t)rows, ctr_, (uint32_t)layer, (uint32_t)out_row,
                           o_.timing ? stamps_ : nullptr, cs, mask, mask_words, (uint32_t)o_.max_rows,
                           (uint32_t)o_.in_row_max) < 0) {
        RAD_ERR("expert helper %d: the copy-out of handshake %llu could not be issued", o_.index,
                (unsigned long long)n);
        return RAD_E_DEVICE;
    }
    pending_ = true;
    pend_rows_ = rows;
    pend_out_ = out_row;
    return o_.probe ? recv(s, layer) : RAD_OK;
}

void HelperLink::wake() {
    if (!asleep_.load(std::memory_order_seq_cst)) return;
    std::lock_guard<std::mutex> lk(wake_mu_);
    wake_cv_.notify_one();
}

void HelperLink::played(uint64_t n) {
    if (!open_ || n == 0) return;
    n_played_.fetch_add(n, std::memory_order_seq_cst);
    wake();
}

int HelperLink::recv(RadStream s, int layer) {
    (void)layer;
    if (!open_ || !pending_) return RAD_OK;
    pending_ = false;
    if (o_.timing && rad_hl_stamp_launch(stamps_, 1, ctr_, s) < 0) return RAD_E_DEVICE;
    /* Agent scope: no L2 invalidate on the rank every layer. Whatever reads the partial loads it at
     * system scope (hl_check now; the gather's addend in E-01d must too). */
    /* RAD_WAIT_CONSUME re-arms S_out (0 -> -1) as the wait passes, on this queue: a re-arm anywhere
     * else is unordered with this wait, which then could pass on the previous handshake's 0 (the
     * copy-out on its own stream did that under stress: E-01a). */
    RAD_TRY(rad_stream_wait_value(s, s_out_, 0, ~0ull, RAD_WAIT_EQ | RAD_WAIT_AGENT | RAD_WAIT_CONSUME));
    if (o_.timing && rad_hl_stamp_launch(stamps_, 2, ctr_, s) < 0) return RAD_E_DEVICE;
    /* S_out is re-armed by the next copy-out, ahead of its S_in mark (hl_send). */
    if (o_.check && !computes() &&
        rad_hl_check_launch(outbox_, (uint32_t)pend_rows_, (uint32_t)pend_out_, ctr_, rank_cnt_, s) < 0)
        return RAD_E_DEVICE;
    return RAD_OK;
}

/* Copies the counters and stamps into pinned host memory on a stream of the helper card made for
 * the call (the copies read the rank card's memory across the link), and waits for them. */
int HelperLink::snapshot(HelperCount* rc_out, HelperCount* hc_out, uint64_t* card_n, std::vector<HelperStamp>* stamps) {
    bool busy = false;
    if (!report_busy_.compare_exchange_strong(busy, true)) return RAD_E_STATE;
    uint8_t* stage = static_cast<uint8_t*>(host_stage_);
    RadStream t = nullptr;
    int rc = rad_dev_set(o_.helper_dev);
    if (rc >= 0) rc = rad_stream_create(&t, 0);
    if (rc >= 0) rc = rad_memcpy_async(stage, rank_cnt_, sizeof(HelperCount), t);
    if (rc >= 0) rc = rad_memcpy_async(stage + sizeof(HelperCount), helper_cnt_, sizeof(HelperCount), t);
    if (rc >= 0) rc = rad_memcpy_async(stage + 2 * sizeof(HelperCount), ctr_, 8, t);
    if (rc >= 0 && stamps) rc = rad_memcpy_async(stage + 2 * sizeof(HelperCount) + 64, stamps_, kStampBytes, t);
    if (rc >= 0) rc = rad_stream_sync(t);
    if (t) rad_stream_destroy(t);
    if (rc >= 0) {
        std::memcpy(rc_out, stage, sizeof(HelperCount));
        std::memcpy(hc_out, stage + sizeof(HelperCount), sizeof(HelperCount));
        std::memcpy(card_n, stage + 2 * sizeof(HelperCount), 8);
        if (stamps) {
            stamps->resize((size_t)kHelperRing);
            std::memcpy(stamps->data(), stage + 2 * sizeof(HelperCount) + 64, (size_t)kStampBytes);
        }
    }
    report_busy_.store(false);
    return rc;
}

std::string HelperLink::report() {
    if (!open_) return "expert helper: off";
    HelperCount rc{}, hc{};
    uint64_t card_n = 0;
    std::vector<HelperStamp> st;
    if (snapshot(&rc, &hc, &card_n, o_.timing ? &st : nullptr) < 0)
        return fmt("expert helper %d: counters unreadable: %s", o_.index, rad_dev_last_error());
    std::string s = fmt("expert helper %d%s: %llu handshakes from rank %d (%llu issued by its thread, the rest "
                        "played from recorded passes), %llu issued on the helper; "
                        "partials checked %u, wrong 16 B words %u in %u (handshakes %u..%u); helper "
                        "headers seen %u, wrong %u (handshakes %u..%u)",
                        o_.index, o_.max_rows > kHelperMaxRows ? " (tall)" : "", (unsigned long long)card_n, o_.rank, (unsigned long long)n_rank_.load(),
                        (unsigned long long)n_helper_.load(), rc.checked, rc.bad_words, rc.bad_handshakes,
                        rc.bad_handshakes ? rc.first : 0u, rc.last, hc.checked, hc.bad_handshakes,
                        hc.bad_handshakes ? hc.first : 0u, hc.last);
    if (o_.timing) {
        std::vector<double> rt, stall, window;
        const double us = 1000.0 / khz_rank_;
        for (const HelperStamp& x : st) {
            if (!x.n || x.t_send == 0 || x.t_pre < x.t_send || x.t_post < x.t_pre) continue;
            if (x.t_post - x.t_send > (uint64_t)(khz_rank_ * 1000.0)) continue;   /* over a second: torn */
            rt.push_back((double)(x.t_post - x.t_send) * us);
            stall.push_back((double)(x.t_post - x.t_pre) * us);
            window.push_back((double)(x.t_pre - x.t_send) * us);
        }
        auto row = [](const char* what, std::vector<double>& v) {
            return fmt("; %s p50 %.1f p90 %.1f p99 %.1f max %.1f us", what, pct(v, .5), pct(v, .9), pct(v, .99),
                       pct(v, 1.0));
        };
        s += fmt("; %zu samples", rt.size());
        s += row(o_.probe ? "round trip" : "send to wait end", rt);
        if (!o_.probe) {
            s += row("rank's window before its wait", window);
            s += row("stall at the wait", stall);
        }
    }
    return s;
}

void HelperLink::close() {
    if (!open_) return;
    /* The real op: the helper's queue holds the handshakes issued ahead, parked on the next wait.
     * Released, the first of them stopped mid-kernel for good (an open E-01d issue), so the queue
     * is left parked and nothing its packets read is freed: the boxes, the marks and the ops'
     * buffers stay until the process exits. A helper belongs to one engine for the process's life
     * in this version (E-01 D11). */
    if (computes() && th_.joinable()) {
        stop_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(wake_mu_); wake_cv_.notify_all(); }
        if (ka_.joinable()) ka_.join();
        th_.join();
        if (started_.load()) RAD_INFO("%s", report().c_str());
        if (o_.ops && rad_dev_set(o_.helper_dev) >= 0) {
            const std::string st = o_.ops->stage_report();
            if (!st.empty()) RAD_INFO("expert helper %d%s: %s", o_.index, o_.max_rows > kHelperMaxRows ? " (tall)" : "", st.c_str());
        }
        RAD_INFO("expert helper %d: its queue is left parked on its next wait, with its buffers, until "
                 "the process exits", o_.index);
        open_ = false;
        return;
    }
    if (th_.joinable()) {
        stop_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(wake_mu_); wake_cv_.notify_all(); }
        /* A queue parked on a wait for a handshake that will not come: with the stop word set the
         * helper's re-arms skip, so every queued wait passes (the stand-ins then count wrong
         * headers, after the report above). */
        /* The releasing stream lives until the helper's queue has drained: destroying a queue
         * remaps the card's queues, which preempts the helper's queue mid-kernel, and a released
         * chain never finished (E-01d). */
        /* The keep-alive's queue goes first, while the helper's queue is still parked on its wait:
         * a queue destroyed while the helper's ran a released chain stopped that chain mid-kernel
         * for good (E-01d). */
        if (ka_.joinable()) ka_.join();
        RadStream t = nullptr;
        if (s_in_) {
            if (rad_dev_set(o_.helper_dev) >= 0 && rad_stream_create(&t, 0) >= 0) {
                (void)rad_hl_mark_launch(s_in_ + 1, 1, t);   /* the stop word: re-arms skip */
                (void)rad_hl_mark_launch(s_in_, 0, t);
                (void)rad_stream_sync(t);
            }
        }
        th_.join();
        if (ka_.joinable()) ka_.join();
        /* The queue's last packets are the handshakes the thread issued ahead, released above: with
         * the real op each reads the ops' buffers, which are freed after this close, so wait until
         * an event behind all of them has completed (the thread's own sync did not cover them). */
        if (hs_ && rad_dev_set(o_.helper_dev) >= 0) {
            RadEvent done = nullptr;
            if (rad_event_create(&done) >= 0) {
                if (rad_event_record(done, hs_) >= 0)
                    for (int i = 0; i < 20000 && rad_event_query(done) == 0; ++i) nap_us(500);
                rad_event_destroy(done);
            }
        }
        /* The counters last: report() opens a stream on the helper card, and a queue created or
         * destroyed beside the parked helper queue stalled the chains its release then ran. */
        if (started_.load()) RAD_INFO("%s", report().c_str());
        if (hs_) rad_stream_destroy(hs_);
        hs_ = nullptr;
        if (t) rad_stream_destroy(t);
    }
    if (ka_.joinable()) { stop_.store(true); ka_.join(); }
    if (rad_dev_set(o_.helper_dev) >= 0) {
        if (inbox_) rad_dev_free_uncached(inbox_);
        if (s_in_) rad_dev_free_uncached(s_in_);
        if (helper_cnt_) rad_dev_free(helper_cnt_, RAD_MEM_DEVICE);
    }
    if (ka_word_ && rad_dev_set(o_.helper_dev) >= 0) rad_dev_free(ka_word_, RAD_MEM_HOST_PINNED);
    ka_word_ = nullptr;
    if (rad_dev_set(o_.rank_dev) >= 0) {
        if (side_) { (void)rad_stream_sync(side_); rad_stream_destroy(side_); }
        if (side_ev_) rad_event_destroy(side_ev_);
        side_ = nullptr;
        side_ev_ = nullptr;
        if (outbox_) rad_dev_free_uncached(outbox_);
        if (s_out_) rad_dev_free_uncached(s_out_);
        if (rank_cnt_) rad_dev_free(rank_cnt_, RAD_MEM_DEVICE);
        if (stamps_) rad_dev_free(stamps_, RAD_MEM_DEVICE);
        if (ctr_) rad_dev_free(ctr_, RAD_MEM_DEVICE);
        if (host_stage_) rad_dev_free(host_stage_, RAD_MEM_HOST_PINNED);
    }
    inbox_ = outbox_ = nullptr;
    s_in_ = s_out_ = nullptr;
    helper_cnt_ = rank_cnt_ = nullptr;
    stamps_ = nullptr;
    ctr_ = nullptr;
    host_stage_ = nullptr;
    open_ = false;
}

}  /* namespace rad */
