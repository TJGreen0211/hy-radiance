/* helper.hip -- the expert-helper link's kernels (helper.h). Built for every AMD family with the rest
 * of the core's kernels, so the helper card (gfx1100) has them as well as the ranks. */
#include <hip/hip_runtime.h>

#include "helper.h"

namespace {

using rad::HelperCount;
using rad::HelperHdr;
using rad::HelperStamp;

struct SendArgs {
    uint8_t*     inbox;
    uint64_t*    s_in;                       /* marked 0 once the copy is out */
    uint64_t*    s_out;                      /* unused: the rank's wait re-arms it (helper.h) */
    const void*  src[rad::kHelperParts];
    uint64_t     bytes[rad::kHelperParts];   /* the part's whole copy */
    uint64_t     off[rad::kHelperParts];     /* its place in the payload, after the header */
    uint64_t*    ctr;                        /* the rank's handshake count, advanced here */
    HelperStamp* stamps;                     /* the timing ring, or null */
    uint32_t     n_seg, rows, layer, out_row, in_bytes, wide;
    const uint32_t* mask;                    /* the layer's drop mask (rank's card), or null */
    uint32_t     mask_words;
    uint64_t     mask_off;                   /* the mask's place in the inbox (the link's) */
    unsigned long long* done;                /* workgroups finished, on a launch of more than one */
};

/* The rank's half of a handshake in one dispatch: copy the parts into the inbox, then mark S_in.
 * A decode pass is one workgroup; a tall one (E-01f: megabytes across the helper's link) is many,
 * and the last to finish marks, counted in `done`. Each part is `rows` packed rows, one contiguous range into the inbox, which is the helper's
 * uncached VRAM across the link; 16-byte stores where every range allows (a narrow store into
 * uncached peer memory is a link transaction of its own). Every lane waits for its stores before the
 * barrier, so the mark, stored after it, cannot overtake a byte. */
__global__ __launch_bounds__(512) void hl_send(SendArgs a) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, nth = gridDim.x * blockDim.x;
    if (tid == 0) {
        /* The count lives on the card, so a recorded pass replays this dispatch unchanged and each
         * play still makes the next handshake. Only this stream writes it. */
        const uint64_t n = *a.ctr + 1;
        *a.ctr = n;
        if (a.stamps) a.stamps[n % (uint64_t)rad::kHelperRing].t_send = (uint64_t)wall_clock64();
        HelperHdr h{};
        h.n = n;
        h.rows = a.rows;
        h.layer = a.layer;
        h.in_bytes = a.in_bytes;
        h.out_row = a.out_row;
        h.pad[0] = a.mask_words;
        /* the layer's mask, before the header that names it (both released below) */
        uint32_t* mw = reinterpret_cast<uint32_t*>(a.inbox + a.mask_off);
        for (uint32_t w = 0; w < a.mask_words; ++w) mw[w] = a.mask[w];
        const uint4* hs = reinterpret_cast<const uint4*>(&h);
        uint4* hd = reinterpret_cast<uint4*>(a.inbox);
        for (int i = 0; i < 4; ++i) hd[i] = hs[i];
    }
    for (uint32_t p = 0; p < a.n_seg; ++p) {
        uint8_t* dst = a.inbox + sizeof(HelperHdr) + a.off[p];
        const uint8_t* src = static_cast<const uint8_t*>(a.src[p]);
        if (a.wide) {
            const uint64_t w = a.bytes[p] / 16;
            for (uint64_t k = tid; k < w; k += nth)
                reinterpret_cast<uint4*>(dst)[k] = reinterpret_cast<const uint4*>(src)[k];
        } else {
            const uint64_t w = a.bytes[p] / 4;
            for (uint64_t k = tid; k < w; k += nth)
                reinterpret_cast<uint32_t*>(dst)[k] = reinterpret_cast<const uint32_t*>(src)[k];
        }
    }
    /* A system-scope release, though the inbox is uncached memory: another card's uncached VRAM
     * is written through this card's L2, and with only an agent-scope fence the helper read stale
     * inbox headers and the rank stale partials by the million (E-01a, v3). */
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) return;
    if (gridDim.x > 1) {
        /* Each workgroup's stores are complete (its fence) before its count; the last one marks. */
        if (atomicAdd(a.done, 1ull) != (unsigned long long)gridDim.x - 1ull) return;
        *a.done = 0ull;
        __threadfence_system();
    }
    __hip_atomic_store(a.s_in, 0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* A mark: the new value, released at system scope. */
__global__ void hl_mark(uint64_t* word, uint64_t v) {
    __hip_atomic_store(word, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* The helper's re-arm: 1 unless the link is closing. */
__global__ void hl_rearm(uint64_t* word, const uint64_t* stop) {
    const uint64_t st = __hip_atomic_load(stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (!st) __hip_atomic_store(word, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ void note_bad(HelperCount* c, uint32_t bad, uint64_t n) {
    atomicAdd(&c->bad_words, bad);
    atomicAdd(&c->bad_handshakes, 1u);
    atomicMin(&c->first, (uint32_t)n);
    atomicMax(&c->last, (uint32_t)n);
}

/* The stand-in helper op (E-01a): read the header and the whole payload, stall `delay_ticks` of the
 * card's wall clock when a stress run asks, then write the zero partial, every 16 bytes carrying n
 * in its last word. A header without n is counted and nothing is written: the rank's check then
 * finds the old stamps. */
__global__ void hl_standin(const uint8_t* inbox, uint8_t* outbox, uint64_t n, uint64_t delay_ticks,
                           HelperCount* cnt) {
    const HelperHdr* h = reinterpret_cast<const HelperHdr*>(inbox);
    const uint64_t hn = __hip_atomic_load(&h->n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint32_t rows = h->rows, out_row = h->out_row, in_bytes = h->in_bytes;
    const bool ok = hn == n && rows <= (uint32_t)rad::kHelperMaxRows &&
                    out_row <= (uint32_t)rad::kHelperOutRowMax && out_row % 16u == 0 &&
                    in_bytes <= (uint32_t)(rad::kHelperMaxRows * rad::kHelperInRowMax);
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nth = (uint64_t)gridDim.x * blockDim.x;
    if (!ok) {
        if (tid == 0) note_bad(cnt, 1u, n);
        return;
    }
    if (tid == 0) atomicAdd(&cnt->checked, 1u);
    uint32_t acc = 0;
    const uint32_t* pay = reinterpret_cast<const uint32_t*>(inbox + sizeof(HelperHdr));
    for (uint64_t k = tid; k < in_bytes / 4u; k += nth) acc ^= pay[k];
    if (acc == 0x6a09e667u && tid == nth - 1) cnt->pad[0] = acc;   /* keeps the reads */
    if (delay_ticks) {
        const uint64_t t0 = (uint64_t)wall_clock64();
        while ((uint64_t)wall_clock64() - t0 < delay_ticks) __builtin_amdgcn_s_sleep(2);
    }
    const uint64_t w = (uint64_t)rows * out_row / 16u;
    const uint4 v = make_uint4(0u, 0u, 0u, (uint32_t)n);
    for (uint64_t k = tid; k < w; k += nth) reinterpret_cast<uint4*>(outbox)[k] = v;
    __threadfence_system();   /* the rank's uncached VRAM is written through this card's L2 */
}

/* Timing stamps around the rank's wait. Their slot comes from a count the rank's queue keeps itself
 * (`ctr[1]`, advanced by the stamp after the wait): the copy-out, which advances the handshake count
 * (`ctr[0]`), may run on another stream and has not necessarily run when the stamp before the wait
 * does. One send and one wait a handshake, in order, so both counts name the same handshake. */
__global__ void hl_stamp(HelperStamp* stamps, int which, uint64_t* ctr) {
    const uint64_t t = (uint64_t)wall_clock64();
    if (which == 1) {
        stamps[(ctr[1] + 1) % (uint64_t)rad::kHelperRing].t_pre = t;
    } else {
        const uint64_t n = ctr[1] + 1;
        ctr[1] = n;
        HelperStamp* s = &stamps[n % (uint64_t)rad::kHelperRing];
        s->t_post = t;
        __hip_atomic_store(&s->n, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

/* The rank's check of a partial: every 16 bytes must be (0, 0, 0, n). */
__global__ void hl_check(const uint8_t* outbox, uint32_t rows, uint32_t out_row, const uint64_t* ctr,
                         HelperCount* cnt) {
    const uint64_t n = *ctr;
    __shared__ uint32_t blk;
    if (threadIdx.x == 0) blk = 0;
    __syncthreads();
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nth = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t w = (uint64_t)rows * out_row / 16u;
    uint32_t bad = 0;
    /* System-scope loads: the rank's wait acquires at agent scope only, and this card keeps its own
     * uncached VRAM in L2, so plain loads could return a previous handshake's partial. */
    const uint64_t* o64 = reinterpret_cast<const uint64_t*>(outbox);
    for (uint64_t k = tid; k < w; k += nth) {
        const uint64_t lo = __hip_atomic_load(&o64[2 * k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t hi = __hip_atomic_load(&o64[2 * k + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        bad += (lo != 0u) | ((uint32_t)hi != 0u) | ((uint32_t)(hi >> 32) != (uint32_t)n);
    }
    if (bad) atomicAdd(&blk, bad);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (blk) note_bad(cnt, blk, n);
        if (blockIdx.x == 0) atomicAdd(&cnt->checked, 1u);
    }
}

__global__ void hl_init(HelperCount* c) {
    c->bad_words = 0;
    c->bad_handshakes = 0;
    c->first = 0xffffffffu;
    c->last = 0;
    c->checked = 0;
    c->pad[0] = c->pad[1] = c->pad[2] = 0;
}

__global__ void hl_keepalive(const volatile uint32_t* host_word, uint64_t ticks) {
    const uint64_t t0 = (uint64_t)wall_clock64();
    uint32_t acc = 0;
    while ((uint64_t)wall_clock64() - t0 < ticks) {
        acc += host_word[0];
        __builtin_amdgcn_s_sleep(64);
    }
    if (acc == 0x9e3779b9u) const_cast<uint32_t*>(host_word)[1] = acc;
}

constexpr int kGrid = 32, kBlock = 256;

}  /* namespace */

extern "C" int rad_hl_send_launch(uint8_t* inbox, uint64_t* s_in, uint64_t* s_out, const rad::HelperSeg* seg,
                                  int n_seg, uint32_t rows, uint64_t* ctr, uint32_t layer, uint32_t out_row,
                                  rad::HelperStamp* stamps, void* stream, const uint32_t* mask,
                                  uint32_t mask_words, uint32_t max_rows, uint32_t in_row_max) {
    if (n_seg < 0 || n_seg > rad::kHelperParts || rows > max_rows) return -1;
    SendArgs a{};
    a.inbox = inbox;
    a.s_in = s_in;
    a.s_out = s_out;
    a.ctr = ctr;
    a.stamps = stamps;
    a.n_seg = (uint32_t)n_seg;
    a.rows = rows;
    a.layer = layer;
    a.out_row = out_row;
    bool wide = ((uintptr_t)inbox % 16u) == 0;
    uint64_t off = 0;
    for (int p = 0; p < n_seg; ++p) {
        if (seg[p].row_bytes <= 0 || seg[p].row_bytes % 4 || seg[p].row_bytes > (int64_t)in_row_max) return -1;
        a.src[p] = seg[p].src;
        a.bytes[p] = (uint64_t)seg[p].row_bytes * rows;
        a.off[p] = off;
        wide = wide && (a.bytes[p] % 16u) == 0 && ((uintptr_t)seg[p].src % 16u) == 0 && (off % 16u) == 0;
        off += a.bytes[p];
    }
    if (off > (uint64_t)max_rows * in_row_max) return -1;
    a.in_bytes = (uint32_t)off;
    if (mask_words > rad::kHelperMaskWords) return -1;
    a.mask = mask;
    a.mask_words = mask ? mask_words : 0u;
    a.wide = wide ? 1u : 0u;
    a.mask_off = (uint64_t)rad::helper_mask_off(max_rows, in_row_max);
    a.done = reinterpret_cast<unsigned long long*>(ctr + 2);
    /* A decode pass in one workgroup, as E-01a measured it; a tall one in 64 (7 MB at 4,096 rows). */
    const uint32_t grid = rows <= (uint32_t)rad::kHelperMaxRows ? 1u : 64u;
    hipLaunchKernelGGL(hl_send, dim3(grid), dim3(512), 0, (hipStream_t)stream, a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_mark_launch(uint64_t* word, uint64_t v, void* stream) {
    hipLaunchKernelGGL(hl_mark, dim3(1), dim3(1), 0, (hipStream_t)stream, word, v);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_rearm_launch(uint64_t* word, const uint64_t* stop, void* stream) {
    hipLaunchKernelGGL(hl_rearm, dim3(1), dim3(1), 0, (hipStream_t)stream, word, stop);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_standin_launch(const uint8_t* inbox, uint8_t* outbox, uint64_t n, uint64_t delay_ticks,
                                     rad::HelperCount* cnt, void* stream) {
    hipLaunchKernelGGL(hl_standin, dim3(kGrid), dim3(kBlock), 0, (hipStream_t)stream, inbox, outbox, n,
                       delay_ticks, cnt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_stamp_launch(rad::HelperStamp* stamps, int which, uint64_t* ctr, void* stream) {
    hipLaunchKernelGGL(hl_stamp, dim3(1), dim3(1), 0, (hipStream_t)stream, stamps, which, ctr);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_check_launch(const uint8_t* outbox, uint32_t rows, uint32_t out_row, const uint64_t* ctr,
                                   rad::HelperCount* cnt, void* stream) {
    if (rows > (uint32_t)rad::kHelperMaxRows || out_row % 16u) return -1;
    hipLaunchKernelGGL(hl_check, dim3(16), dim3(kBlock), 0, (hipStream_t)stream, outbox, rows, out_row, ctr, cnt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_init_launch(rad::HelperCount* cnt, void* stream) {
    hipLaunchKernelGGL(hl_init, dim3(1), dim3(1), 0, (hipStream_t)stream, cnt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_keepalive_launch(const uint32_t* host_word, uint32_t us, void* stream) {
    int dev = 0, khz = 0;
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0)
        khz = 100000;
    hipLaunchKernelGGL(hl_keepalive, dim3(1), dim3(32), 0, (hipStream_t)stream, host_word,
                       (uint64_t)khz / 1000u * us);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_clock_khz(int device) {
    int v = 0;
    return hipDeviceGetAttribute(&v, hipDeviceAttributeWallClockRate, device) == hipSuccess ? v : -1;
}

/* ------------------------------------------------------------------ the helper's ops (helper_ops.h)
 * Block r < max_rows serves row r; block max_rows copies the layer's tables and publishes rows and layer. The
 * header was published by the copy-out and acquired by the helper's wait at system scope. A header
 * that is not a pass the ops serve gives every slot -1: an all-zero partial, counted in cur[2]. */
struct PrepArgs {
    const uint8_t* inbox; uint8_t* xq; float* xs; int32_t* lid; float* lew;
    const int32_t* remap; void* const* tabs_all; void** tabs_cur; uint32_t* cur;
    uint32_t n_layer, n_expert, n_embd, s_bytes, top_k, n_tab;
    uint32_t max_rows;   /* the chain's rows: block max_rows copies the tables */
    uint64_t mask_off;
};
__global__ __launch_bounds__(256) void hl_prep(PrepArgs a) {
    const HelperHdr* h = reinterpret_cast<const HelperHdr*>(a.inbox);
    const uint32_t rows = h->rows, layer = h->layer, k = a.top_k;
    const bool ok = rows >= 1 && rows <= a.max_rows && layer < a.n_layer &&
                    h->in_bytes == rows * (a.n_embd + a.s_bytes + 2u * k * 4u);
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    if (r == a.max_rows) {
        if (ok)
            for (uint32_t i = tid; i < 8u * a.n_tab; i += blockDim.x)
                a.tabs_cur[i] = a.tabs_all[(size_t)layer * 8u * a.n_tab + i];
        if (tid == 0) {
            a.cur[0] = ok ? rows : 0u;
            a.cur[1] = layer;
            if (!ok) atomicAdd(&a.cur[2], 1u);
        }
        return;
    }
    if (!ok || r >= rows) {
        if (tid < k) { a.lid[r * k + tid] = -1; a.lew[r * k + tid] = 0.0f; }
        return;
    }
    const uint8_t* pay = a.inbox + sizeof(HelperHdr);
    const uint4* q = reinterpret_cast<const uint4*>(pay + (size_t)r * a.n_embd);
    uint4* xq = reinterpret_cast<uint4*>(a.xq + (size_t)r * a.n_embd);
    for (uint32_t i = tid; i < a.n_embd / 16u; i += blockDim.x) xq[i] = q[i];
    const float* s = reinterpret_cast<const float*>(pay + (size_t)rows * a.n_embd + (size_t)r * a.s_bytes);
    for (uint32_t i = tid; i < a.s_bytes / 4u; i += blockDim.x) a.xs[(size_t)r * (a.s_bytes / 4u) + i] = s[i];
    const size_t at_ids = (size_t)rows * (a.n_embd + a.s_bytes);
    const int32_t* ids = reinterpret_cast<const int32_t*>(pay + at_ids + (size_t)r * k * 4u);
    const float* ew = reinterpret_cast<const float*>(pay + at_ids + (size_t)rows * k * 4u + (size_t)r * k * 4u);
    __shared__ uint32_t mine;
    if (tid == 0) mine = 0u;
    __syncthreads();
    if (tid < k) {
        const int32_t id = ids[tid];
        int32_t l = id >= 0 && id < (int32_t)a.n_expert ? a.remap[(size_t)layer * a.n_expert + id] : -1;
        /* With the rank's mask, only the experts the ranks dropped: a band expert resident on every
         * rank is theirs (the mask follows residency). */
        const uint32_t mw = h->pad[0];
        if (l >= 0 && mw) {
            const uint32_t* m = reinterpret_cast<const uint32_t*>(a.inbox + a.mask_off);
            if ((uint32_t)id / 32u >= mw || !((m[id / 32] >> (id % 32)) & 1u)) l = -1;
        }
        a.lid[r * k + tid] = l;
        a.lew[r * k + tid] = l >= 0 ? ew[tid] : 0.0f;
        if (l >= 0) atomicAdd(&mine, 1u);
    }
    __syncthreads();
    if (tid == 0 && mine) atomicAdd(&a.cur[5], mine);   /* slots the helper computes (hl_early) */
}

/* A handshake with no slot the helper computes (every band expert routed here is resident on the
 * ranks): its zero partial and S_out at once, so the rank does not wait for the chain behind (which
 * then does no work), and cur[4] tells hl_put and the last mark to stand down. One workgroup, so
 * the zero rows are written before the mark. cur[5], the count hl_prep raised, is reset here. */
__global__ __launch_bounds__(256) void hl_early(uint8_t* outbox, uint64_t* s_out, uint32_t* cur, uint32_t row_bytes,
                                                uint32_t allow) {
    __shared__ uint32_t go;
    if (threadIdx.x == 0) {
        go = allow && cur[0] > 0u && cur[5] == 0u;
        cur[4] = go;
        cur[5] = 0u;
    }
    __syncthreads();
    if (!go) return;
    const uint32_t w = cur[0] * row_bytes / 16u;
    for (uint32_t i = threadIdx.x; i < w; i += blockDim.x) reinterpret_cast<uint4*>(outbox)[i] = make_uint4(0u, 0u, 0u, 0u);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_store(s_out, 0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* The chain's last mark, unless hl_early marked already: a second 0 would release the rank's next
 * wait. */
__global__ void hl_mark_late(uint64_t* word, const uint32_t* cur) {
    if (cur[4] == 0u) __hip_atomic_store(word, 0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/* The partial's live rows into the rank's outbox (another card's uncached VRAM: written through this
 * card's L2, so released at system scope before the mark that follows on this queue). */
__global__ __launch_bounds__(256) void hl_put(const uint16_t* part, uint8_t* outbox, const uint32_t* cur,
                                             uint32_t row_bytes) {
    const uint32_t r = blockIdx.x;
    if (cur[4]) return;   /* hl_early answered */
    if (r < cur[0]) {
        const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(part) + (size_t)r * row_bytes);
        uint4* dst = reinterpret_cast<uint4*>(outbox + (size_t)r * row_bytes);
        for (uint32_t i = threadIdx.x; i < row_bytes / 16u; i += blockDim.x)
            dst[i] = cur[3] ? make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u) : src[i];
    }
    __threadfence_system();
}

/* Debug stage stamps of the helper's chain (RADIANCE_HELPER_OPSTAMP=1): ring[0] counts handshakes
 * (advanced at slot 0); entry i holds slots' wall clocks, and at slot 1 the pass's rows and the
 * helper's slots (cur[0], cur[5], before hl_early resets it). */
__global__ void hl_tick(uint64_t* ring, uint32_t slot, uint32_t n_slots, const uint32_t* cur) {
    if (slot == 0) ring[0] += 1;
    uint64_t* e = ring + 8 + (ring[0] % 1024u) * (n_slots + 2u);
    e[slot] = (uint64_t)wall_clock64();
    if (slot == 1) { e[n_slots] = cur[0]; e[n_slots + 1] = cur[5]; }
}
extern "C" int rad_hl_tick_launch(uint64_t* ring, uint32_t slot, uint32_t n_slots, const uint32_t* cur, void* stream) {
    hipLaunchKernelGGL(hl_tick, dim3(1), dim3(1), 0, (hipStream_t)stream, ring, slot, n_slots, cur);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

/* SwiGLU over the sorted slots the helper computes only (E-01f): libhalo's swiglu_clamped_bf16 at
 * a chain's fixed rows reads every slot row, 65,536 at a tall pass, a quarter of them live. The live
 * count is the sort's last offset. Each element as libhalo's kernel computes it (clamp, SiLU times
 * up, bf16 round to nearest even); four columns a thread. */
__device__ __forceinline__ float hl_bf(uint32_t h) { return __builtin_bit_cast(float, h << 16); }
__device__ __forceinline__ uint32_t hl_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__global__ __launch_bounds__(256) void hl_swiglu(const uint16_t* gu, uint16_t* y, const int32_t* live,
                                                 uint32_t n, float limit) {
    const uint32_t rows = (uint32_t)*live, q = n / 4u;
    for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint2* g4 = reinterpret_cast<const uint2*>(gu + (size_t)r * 2u * n);
        const uint2* u4 = reinterpret_cast<const uint2*>(gu + (size_t)r * 2u * n + n);
        uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)r * n);
        for (uint32_t c = threadIdx.x; c < q; c += blockDim.x) {
            const uint2 gv = g4[c], uv = u4[c];
            const uint32_t gw[4] = { gv.x & 0xffffu, gv.x >> 16, gv.y & 0xffffu, gv.y >> 16 };
            const uint32_t uw[4] = { uv.x & 0xffffu, uv.x >> 16, uv.y & 0xffffu, uv.y >> 16 };
            uint32_t o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = fminf(hl_bf(gw[j]), limit);
                const float u = fminf(fmaxf(hl_bf(uw[j]), -limit), limit);
                o[j] = hl_rne((g / (1.0f + expf(-g))) * u);
            }
            y4[c] = make_uint2(o[0] | (o[1] << 16), o[2] | (o[3] << 16));
        }
    }
}
extern "C" int rad_hl_swiglu_launch(const uint16_t* gu, uint16_t* y, const int32_t* live, uint32_t n, float limit,
                                    void* stream) {
    if (n % 4u) return -1;
    hipLaunchKernelGGL(hl_swiglu, dim3(1024), dim3(256), 0, (hipStream_t)stream, gu, y, live, n, limit);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_prep_launch(const uint8_t* inbox, uint8_t* xq, float* xs, int32_t* lid, float* lew,
                                  const int32_t* remap, void* const* tabs_all, void** tabs_cur,
                                  uint32_t* cur, uint32_t n_layer, uint32_t n_expert, uint32_t n_embd,
                                  uint32_t s_bytes, uint32_t top_k, uint32_t n_tab, uint32_t max_rows,
                                  uint32_t in_row_max, void* stream) {
    if (n_embd % 16u || s_bytes % 4u || top_k > 256u || max_rows == 0) return -1;
    PrepArgs a{ inbox, xq, xs, lid, lew, remap, tabs_all, tabs_cur, cur, n_layer, n_expert, n_embd,
                s_bytes, top_k, n_tab, max_rows, (uint64_t)rad::helper_mask_off(max_rows, in_row_max) };
    hipLaunchKernelGGL(hl_prep, dim3(max_rows + 1), dim3(256), 0, (hipStream_t)stream, a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_early_launch(uint8_t* outbox, uint64_t* s_out, uint32_t* cur, uint32_t row_bytes,
                                   uint32_t allow, void* stream) {
    if (row_bytes % 16u) return -1;
    hipLaunchKernelGGL(hl_early, dim3(1), dim3(256), 0, (hipStream_t)stream, outbox, s_out, cur, row_bytes, allow);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_mark_late_launch(uint64_t* word, const uint32_t* cur, void* stream) {
    hipLaunchKernelGGL(hl_mark_late, dim3(1), dim3(1), 0, (hipStream_t)stream, word, cur);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_put_launch(const uint16_t* part, uint8_t* outbox, const uint32_t* cur, uint32_t row_bytes,
                                 uint32_t out_row_max, uint32_t max_rows, void* stream) {
    if (row_bytes % 16u || row_bytes > out_row_max || max_rows == 0) return -1;
    hipLaunchKernelGGL(hl_put, dim3(max_rows), dim3(256), 0, (hipStream_t)stream, part, outbox,
                       cur, row_bytes);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
