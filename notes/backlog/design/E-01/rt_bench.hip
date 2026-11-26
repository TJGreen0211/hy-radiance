/* E-01a, R1: the rank <-> helper round trip of design D8, before any engine change.
 *
 * One R9700 (the rank) and one RX 7900 XTX (the helper), each issued from its own host thread (D9):
 *   rank stream:   stamp t0 | copy-out kernel (rows x 1712 B into the helper inbox) | mark S_in
 *                  ...      | wait S_out | stamp t1 | check the partial | stamp t2
 *   helper stream: wait S_in | stand-in op (check the inbox, write a zero f32 partial rows x 6144 B,
 *                  each 16 B carrying the step) | mark S_out
 * The waits are queue-level (hipStreamWaitValue32 is an AQL barrier-value packet), never a kernel
 * spinning on the other card (D8). Two mark protocols:
 *   --proto mono   (D8 a) monotonic counters, wait ">= step"
 *   --proto reset  (D8 b) fixed value: set 1, wait "== 1", the waiter resets 0 on its own queue
 * Two mark writers: --mark write (hipStreamWriteValue32) or --mark kernel (a one-thread kernel doing
 * a system-scope release store). Flags and boxes go in fine-grained VRAM of the reader or in pinned
 * host (--flags, --inbox, --outbox: host | vram (fine-grained) | uvram (uncached)). --rows 0 times the
 * marks alone.
 * --stress adds random host-issue delays on both threads and random device delays inside the
 * helper's op before it writes the partial; the rank counts every 16 B of the partial whose step is
 * wrong (a stale or torn partial), and the helper counts inbox words with the wrong step.
 * --load keeps the rank's link busy: a third stream copies pinned host to rank VRAM continuously,
 * as the pooled-expert reads do at decode.
 *
 * Build (radiance-build image):
 *   /opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1201 --offload-arch=gfx1100 -O2 -std=c++17 \
 *     --rocm-path=/opt/rocm rt_bench.hip -o rt_bench -lpthread
 */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

static constexpr size_t kInRow = 1712, kOutRow = 6144;   /* D5 */

/* err: [0] wrong 16 B words, [1] lanes that saw one (a launch's count, not exact), [2] first step, [3] last */
__device__ void note_bad(uint32_t* err, uint32_t bad, uint32_t step) {
    atomicAdd(&err[0], bad);
    atomicAdd(&err[1], 1u);
    atomicMin(&err[2], step);
    atomicMax(&err[3], step);
}

/* --keep: one workgroup that mostly sleeps, keeping a card out of its idle state */
__global__ void k_keep(unsigned long long ticks, volatile uint32_t* touch) {
    const unsigned long long t0 = (unsigned long long)wall_clock64();
    uint32_t acc = 0;
    while ((unsigned long long)wall_clock64() - t0 < ticks) {
        if (touch) acc += touch[0];   /* a link read: keeps the card's link out of its idle state */
        __builtin_amdgcn_s_sleep(127);
    }
    if (touch && acc == 0xdeadbeefu) touch[1] = acc;
}

__global__ void k_stamp(unsigned long long* t, int i) { t[i] = (unsigned long long)wall_clock64(); }

__global__ void k_mark(uint32_t* f, uint32_t v) {
    __hip_atomic_store(f, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* the copy-out: a local source to the helper's inbox, the step in every word's last lane */
__global__ void k_produce(const uint4* __restrict__ src, uint4* __restrict__ inbox, size_t n, uint32_t step) {
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        uint4 v = src[k];
        v.w = step;
        inbox[k] = v;
    }
}

/* the stand-in helper op: read the inbox, check its step, optionally stall, write the stamped zero partial */
__global__ void k_touch(const uint4* __restrict__ inbox, size_t nin, uint4* __restrict__ outbox, size_t nout,
                        uint32_t step, uint32_t* err, unsigned long long delay_ticks,
                        unsigned long long* tw, int i) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && tw) tw[2 * i] = (unsigned long long)wall_clock64();
    uint32_t bad = 0;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < nin; k += (size_t)gridDim.x * blockDim.x)
        bad += inbox[k].w != step;
    if (bad) note_bad(err, bad, step);
    if (delay_ticks) {
        const unsigned long long t0 = wall_clock64();
        while ((unsigned long long)wall_clock64() - t0 < delay_ticks) __builtin_amdgcn_s_sleep(1);
    }
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < nout; k += (size_t)gridDim.x * blockDim.x)
        outbox[k] = make_uint4(0u, 0u, 0u, step);
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0 && tw) tw[2 * i + 1] = (unsigned long long)wall_clock64();
}

/* the rank's read of the partial (the gather would read it as its addend): count wrong steps */
__global__ void k_consume(const uint4* __restrict__ outbox, size_t n, uint32_t step, uint32_t* err) {
    uint32_t bad = 0;
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = outbox[k];
        bad += (v.w != step) | (v.x != 0u) | (v.y != 0u) | (v.z != 0u);
    }
    if (bad) note_bad(err, bad, step);
}

struct Opt {
    int rows = 30, iters = 20000, warm = 1000;
    std::string proto = "mono", mark = "write", flags = "vram", inbox = "vram", outbox = "host";
    bool stress = false, load = false;
    int gap_us = 0;
    std::string keep;   /* --keep helper|rank[-link]: a sleeping workgroup keeps that card awake; -link
                           also reads host memory each loop, keeping its link busy */     /* --gap-us: the rank's thread pauses this long before each step, so both cards idle */
    int rank_dev = -1, helper_dev = -1;
    unsigned seed = 1;
};

/* where: "host" pinned coherent host, "vram" fine-grained VRAM, "uvram" uncached VRAM */
static void* alloc_on(int dev, size_t bytes, const std::string& where) {
    void* p = nullptr;
    CK(hipSetDevice(dev));
    bytes = std::max<size_t>(bytes, 256);
    if (where == "host") CK(hipHostMalloc(&p, bytes, hipHostMallocCoherent | hipHostMallocPortable));
    else if (where == "uvram") CK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
    else if (where == "vram") CK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained));
    else { std::fprintf(stderr, "placement %s: host|vram|uvram\n", where.c_str()); std::exit(2); }
    CK(hipMemset(p, 0, bytes));
    return p;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (double)(v.size() - 1) + 0.5))];
}

int main(int argc, char** argv) {
    Opt o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--rows") o.rows = std::stoi(nx());
        else if (a == "--iters") o.iters = std::stoi(nx());
        else if (a == "--warm") o.warm = std::stoi(nx());
        else if (a == "--proto") o.proto = nx();
        else if (a == "--mark") o.mark = nx();
        else if (a == "--flags") o.flags = nx();
        else if (a == "--inbox") o.inbox = nx();
        else if (a == "--outbox") o.outbox = nx();
        else if (a == "--stress") o.stress = true;
        else if (a == "--load") o.load = true;
        else if (a == "--gap-us") o.gap_us = std::stoi(nx());
        else if (a == "--keep") o.keep = nx();
        else if (a == "--rank") o.rank_dev = std::stoi(nx());
        else if (a == "--helper") o.helper_dev = std::stoi(nx());
        else if (a == "--seed") o.seed = (unsigned)std::stoul(nx());
        else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    if ((o.proto != "mono" && o.proto != "reset") || (o.mark != "write" && o.mark != "kernel")) {
        std::fprintf(stderr, "--proto mono|reset, --mark write|kernel\n");
        return 2;
    }
    int nd = 0;
    CK(hipGetDeviceCount(&nd));
    for (int d = 0; d < nd; ++d) {
        hipDeviceProp_t p;
        CK(hipGetDeviceProperties(&p, d));
        char bus[32];
        CK(hipDeviceGetPCIBusId(bus, sizeof bus, d));
        if (o.rank_dev < 0 && !std::strncmp(p.gcnArchName, "gfx1201", 7)) o.rank_dev = d;
        if (o.helper_dev < 0 && !std::strncmp(p.gcnArchName, "gfx1100", 7)) o.helper_dev = d;
    }
    if (o.rank_dev < 0 || o.helper_dev < 0) { std::fprintf(stderr, "need a gfx1201 and a gfx1100\n"); return 2; }
    char rbus[32], hbus[32];
    CK(hipDeviceGetPCIBusId(rbus, sizeof rbus, o.rank_dev));
    CK(hipDeviceGetPCIBusId(hbus, sizeof hbus, o.helper_dev));
    int r2h = 0, h2r = 0, wv_r = 0, wv_h = 0, clk_r = 0, clk_h = 0;
    CK(hipDeviceCanAccessPeer(&r2h, o.rank_dev, o.helper_dev));
    CK(hipDeviceCanAccessPeer(&h2r, o.helper_dev, o.rank_dev));
    CK(hipDeviceGetAttribute(&wv_r, hipDeviceAttributeCanUseStreamWaitValue, o.rank_dev));
    CK(hipDeviceGetAttribute(&wv_h, hipDeviceAttributeCanUseStreamWaitValue, o.helper_dev));
    CK(hipDeviceGetAttribute(&clk_r, hipDeviceAttributeWallClockRate, o.rank_dev));
    CK(hipDeviceGetAttribute(&clk_h, hipDeviceAttributeWallClockRate, o.helper_dev));
    if (!r2h || !h2r || !wv_r || !wv_h) {
        std::fprintf(stderr, "peer %d/%d, stream wait value %d/%d: unsupported\n", r2h, h2r, wv_r, wv_h);
        return 2;
    }
    CK(hipSetDevice(o.rank_dev));   CK(hipDeviceEnablePeerAccess(o.helper_dev, 0));
    CK(hipSetDevice(o.helper_dev)); CK(hipDeviceEnablePeerAccess(o.rank_dev, 0));

    const size_t in_b = (size_t)o.rows * kInRow, out_b = (size_t)o.rows * kOutRow;
    const size_t nin = in_b / 16, nout = out_b / 16;
    /* S_in is polled by the helper, S_out by the rank: each in its reader's VRAM, or pinned host */
    uint32_t* s_in  = (uint32_t*)alloc_on(o.helper_dev, 256, o.flags);
    uint32_t* s_out = (uint32_t*)alloc_on(o.rank_dev, 256, o.flags);
    uint4* inbox  = (uint4*)alloc_on(o.helper_dev, in_b, o.inbox);
    uint4* outbox = (uint4*)alloc_on(o.rank_dev, out_b, o.outbox);
    uint4* src = nullptr;
    CK(hipSetDevice(o.rank_dev)); CK(hipMalloc(&src, std::max<size_t>(in_b, 256))); CK(hipMemset(src, 0x5a, std::max<size_t>(in_b, 256)));
    uint32_t *err_r = nullptr, *err_h = nullptr;
    const uint32_t err0[4] = { 0u, 0u, 0xffffffffu, 0u };
    CK(hipSetDevice(o.rank_dev));   CK(hipMalloc(&err_r, 16)); CK(hipMemcpy(err_r, err0, 16, hipMemcpyHostToDevice));
    CK(hipSetDevice(o.helper_dev)); CK(hipMalloc(&err_h, 16)); CK(hipMemcpy(err_h, err0, 16, hipMemcpyHostToDevice));
    const int N = o.warm + o.iters;
    unsigned long long *t_r = nullptr, *t_h = nullptr;
    CK(hipSetDevice(o.rank_dev));   CK(hipMalloc(&t_r, sizeof(unsigned long long) * 3 * N));
    CK(hipSetDevice(o.helper_dev)); CK(hipMalloc(&t_h, sizeof(unsigned long long) * 2 * N));

    hipStream_t sr, sh, sl = nullptr;
    CK(hipSetDevice(o.rank_dev));   CK(hipStreamCreateWithFlags(&sr, hipStreamNonBlocking));
    CK(hipSetDevice(o.helper_dev)); CK(hipStreamCreateWithFlags(&sh, hipStreamNonBlocking));

    /* --load: host -> rank copies on their own stream for the whole run */
    std::atomic<bool> stop{false};
    std::thread loader;
    void *lh = nullptr, *ld = nullptr;
    const size_t lbytes = 64ull << 20;
    if (o.load) {
        CK(hipSetDevice(o.rank_dev));
        CK(hipStreamCreateWithFlags(&sl, hipStreamNonBlocking));
        CK(hipHostMalloc(&lh, lbytes, 0));
        CK(hipMalloc(&ld, lbytes));
        loader = std::thread([&]() {
            CK(hipSetDevice(o.rank_dev));
            while (!stop.load()) {
                for (int k = 0; k < 4; ++k) CK(hipMemcpyAsync(ld, lh, lbytes, hipMemcpyHostToDevice, sl));
                CK(hipStreamSynchronize(sl));
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    std::thread keeper;
    if (!o.keep.empty()) {
        const int kd = o.keep.rfind("rank", 0) == 0 ? o.rank_dev : o.helper_dev;
        const bool klink = o.keep.find("-link") != std::string::npos;
        int kclk = 0;
        CK(hipDeviceGetAttribute(&kclk, hipDeviceAttributeWallClockRate, kd));
        keeper = std::thread([&, kd, kclk, klink]() {
            CK(hipSetDevice(kd));
            hipStream_t ks;
            CK(hipStreamCreateWithFlags(&ks, hipStreamNonBlocking));
            uint32_t* th = nullptr;
            if (klink) CK(hipHostMalloc(&th, 64, hipHostMallocCoherent | hipHostMallocPortable));
            while (!stop.load()) {
                k_keep<<<1, 32, 0, ks>>>((unsigned long long)kclk * 5ull, th);   /* 5 ms */
                CK(hipStreamSynchronize(ks));
            }
        });
    }
    const bool mono = o.proto == "mono";
    const bool kmark = o.mark == "kernel";
    const int gb = 64, tb = 256;
    auto mark = [&](hipStream_t s, uint32_t* f, uint32_t v) {
        if (kmark) k_mark<<<1, 1, 0, s>>>(f, v);
        else CK(hipStreamWriteValue32(s, f, v, 0));
    };
    auto wait = [&](hipStream_t s, uint32_t* f, uint32_t v) {
        CK(hipStreamWaitValue32(s, f, mono ? v : 1u, mono ? hipStreamWaitValueGte : hipStreamWaitValueEq, 0xffffffffu));
        if (!mono) CK(hipStreamWriteValue32(s, f, 0u, 0));   /* (b): the waiter resets on its own queue */
    };
    const unsigned long long tick_h = (unsigned long long)clk_h * 1000ull;   /* helper ticks a second */

    std::thread rank([&]() {
        CK(hipSetDevice(o.rank_dev));
        std::mt19937 rng(o.seed * 7919u + 1u);
        for (int i = 0; i < N; ++i) {
            const uint32_t step = (uint32_t)i + 1u;
            if (o.stress && rng() % 64 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
            if (o.gap_us > 0) {   /* drain, then idle: the next step starts on idle cards */
                CK(hipStreamSynchronize(sr));
                std::this_thread::sleep_for(std::chrono::microseconds(o.gap_us));
            }
            k_stamp<<<1, 1, 0, sr>>>(t_r, 3 * i);
            k_produce<<<gb, tb, 0, sr>>>(src, inbox, nin, step);
            mark(sr, s_in, mono ? step : 1u);
            wait(sr, s_out, step);
            k_stamp<<<1, 1, 0, sr>>>(t_r, 3 * i + 1);
            k_consume<<<gb, tb, 0, sr>>>(outbox, nout, step, err_r);
            k_stamp<<<1, 1, 0, sr>>>(t_r, 3 * i + 2);
        }
        CK(hipStreamSynchronize(sr));
    });
    std::thread helper([&]() {
        CK(hipSetDevice(o.helper_dev));
        std::mt19937 rng(o.seed * 104729u + 3u);
        for (int i = 0; i < N; ++i) {
            const uint32_t step = (uint32_t)i + 1u;
            if (o.stress && rng() % 16 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 500));
            const unsigned long long d = o.stress && rng() % 8 == 0 ? tick_h * (rng() % 200) / 1000000ull : 0ull;
            wait(sh, s_in, step);
            k_touch<<<gb, tb, 0, sh>>>(inbox, nin, outbox, nout, step, err_h, d, t_h, i);
            mark(sh, s_out, mono ? step : 1u);
        }
        CK(hipStreamSynchronize(sh));
    });
    rank.join();
    helper.join();
    stop = true;
    if (o.load) loader.join();
    if (keeper.joinable()) keeper.join();

    std::vector<unsigned long long> hr((size_t)3 * N), hh((size_t)2 * N);
    uint32_t er4[4], eh4[4];
    CK(hipSetDevice(o.rank_dev));
    CK(hipMemcpy(hr.data(), t_r, hr.size() * 8, hipMemcpyDeviceToHost));
    CK(hipMemcpy(er4, err_r, 16, hipMemcpyDeviceToHost));
    CK(hipSetDevice(o.helper_dev));
    CK(hipMemcpy(hh.data(), t_h, hh.size() * 8, hipMemcpyDeviceToHost));
    CK(hipMemcpy(eh4, err_h, 16, hipMemcpyDeviceToHost));
    const uint32_t er = er4[0], eh = eh4[0];

    const double us_r = 1000.0 / clk_r, us_h = 1000.0 / clk_h;   /* clk in kHz: us per tick */
    std::vector<double> rt, rtc, op;
    for (int i = o.warm; i < N; ++i) {
        rt.push_back((double)(hr[3 * i + 1] - hr[3 * i]) * us_r);
        rtc.push_back((double)(hr[3 * i + 2] - hr[3 * i]) * us_r);
        op.push_back((double)(hh[2 * i + 1] - hh[2 * i]) * us_h);
    }
    std::printf("rank %d (%s) helper %d (%s) rows %d (%zu B out, %zu B back) proto %s mark %s flags %s "
                "inbox %s outbox %s%s%s iters %d\n",
                o.rank_dev, rbus, o.helper_dev, hbus, o.rows, in_b, out_b, o.proto.c_str(), o.mark.c_str(),
                o.flags.c_str(), o.inbox.c_str(), o.outbox.c_str(), o.stress ? " stress" : "",
                o.load ? " load" : "", o.iters);
    std::printf("  round trip to S_out    p50 %7.1f  p90 %7.1f  p99 %7.1f  max %8.1f us\n",
                pct(rt, .5), pct(rt, .9), pct(rt, .99), pct(rt, 1.0));
    std::printf("  + rank reads partial   p50 %7.1f  p90 %7.1f  p99 %7.1f  max %8.1f us\n",
                pct(rtc, .5), pct(rtc, .9), pct(rtc, .99), pct(rtc, 1.0));
    std::printf("  helper op alone        p50 %7.1f  p90 %7.1f  p99 %7.1f  max %8.1f us\n",
                pct(op, .5), pct(op, .9), pct(op, .99), pct(op, 1.0));
    std::printf("  wrong 16 B words: rank read %u, helper read %u  -> %s\n", er, eh, er || eh ? "STALE" : "clean");
    if (er) std::printf("    rank:   %u lanes, steps %u..%u of %d\n", er4[1], er4[2], er4[3], N);
    if (eh) std::printf("    helper: %u lanes, steps %u..%u of %d\n", eh4[1], eh4[2], eh4[3], N);
    return er || eh ? 1 : 0;
}
