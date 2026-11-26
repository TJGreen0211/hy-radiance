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
    const void*  src[rad::kHelperParts];
    uint64_t     bytes[rad::kHelperParts];   /* the part's whole copy */
    uint64_t     off[rad::kHelperParts];     /* its place in the payload, after the header */
    HelperStamp* stamp;
    uint64_t     n;
    uint32_t     n_seg, rows, layer, out_row, in_bytes, wide;
};

/* The copy-out: each part is `rows` packed rows, so one contiguous range into the inbox, which is the
 * helper's uncached VRAM across the link. 16-byte stores where every range allows (a narrow store
 * into uncached peer memory is a link transaction of its own). Each lane fences at system scope after
 * its stores, so the mark that follows on the stream cannot overtake them. */
__global__ void hl_send(SendArgs a) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nth = (uint64_t)gridDim.x * blockDim.x;
    if (tid == 0) {
        if (a.stamp) a.stamp->t_send = (uint64_t)wall_clock64();
        HelperHdr h{};
        h.n = a.n;
        h.rows = a.rows;
        h.layer = a.layer;
        h.in_bytes = a.in_bytes;
        h.out_row = a.out_row;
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
    __threadfence_system();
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
    __threadfence_system();
}

__global__ void hl_stamp(HelperStamp* s, int which, uint64_t n) {
    const uint64_t t = (uint64_t)wall_clock64();
    if (which == 1) {
        s->t_pre = t;
    } else {
        s->t_post = t;
        __hip_atomic_store(&s->n, n, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

/* The rank's check of a partial: every 16 bytes must be (0, 0, 0, n). */
__global__ void hl_check(const uint8_t* outbox, uint32_t rows, uint32_t out_row, uint64_t n,
                         HelperCount* cnt) {
    __shared__ uint32_t blk;
    if (threadIdx.x == 0) blk = 0;
    __syncthreads();
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t nth = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t w = (uint64_t)rows * out_row / 16u;
    uint32_t bad = 0;
    for (uint64_t k = tid; k < w; k += nth) {
        const uint4 v = reinterpret_cast<const uint4*>(outbox)[k];
        bad += (v.x != 0u) | (v.y != 0u) | (v.z != 0u) | (v.w != (uint32_t)n);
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

constexpr int kGrid = 32, kBlock = 256;

}  /* namespace */

extern "C" int rad_hl_send_launch(uint8_t* inbox, const rad::HelperSeg* seg, int n_seg, uint32_t rows,
                                  uint64_t n, uint32_t layer, uint32_t out_row, rad::HelperStamp* stamp,
                                  void* stream) {
    if (n_seg < 0 || n_seg > rad::kHelperParts || rows > (uint32_t)rad::kHelperMaxRows) return -1;
    SendArgs a{};
    a.inbox = inbox;
    a.stamp = stamp;
    a.n = n;
    a.n_seg = (uint32_t)n_seg;
    a.rows = rows;
    a.layer = layer;
    a.out_row = out_row;
    bool wide = ((uintptr_t)inbox % 16u) == 0;
    uint64_t off = 0;
    for (int p = 0; p < n_seg; ++p) {
        if (seg[p].row_bytes <= 0 || seg[p].row_bytes % 4 || seg[p].row_bytes > rad::kHelperInRowMax) return -1;
        a.src[p] = seg[p].src;
        a.bytes[p] = (uint64_t)seg[p].row_bytes * rows;
        a.off[p] = off;
        wide = wide && (a.bytes[p] % 16u) == 0 && ((uintptr_t)seg[p].src % 16u) == 0 && (off % 16u) == 0;
        off += a.bytes[p];
    }
    if (off > (uint64_t)rad::kHelperMaxRows * rad::kHelperInRowMax) return -1;
    a.in_bytes = (uint32_t)off;
    a.wide = wide ? 1u : 0u;
    hipLaunchKernelGGL(hl_send, dim3(kGrid), dim3(kBlock), 0, (hipStream_t)stream, a);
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

extern "C" int rad_hl_stamp_launch(rad::HelperStamp* stamp, int which, uint64_t n, void* stream) {
    hipLaunchKernelGGL(hl_stamp, dim3(1), dim3(1), 0, (hipStream_t)stream, stamp, which, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_check_launch(const uint8_t* outbox, uint32_t rows, uint32_t out_row, uint64_t n,
                                   rad::HelperCount* cnt, void* stream) {
    if (rows > (uint32_t)rad::kHelperMaxRows || out_row % 16u) return -1;
    hipLaunchKernelGGL(hl_check, dim3(16), dim3(kBlock), 0, (hipStream_t)stream, outbox, rows, out_row, n, cnt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_init_launch(rad::HelperCount* cnt, void* stream) {
    hipLaunchKernelGGL(hl_init, dim3(1), dim3(1), 0, (hipStream_t)stream, cnt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_hl_clock_khz(int device) {
    int v = 0;
    return hipDeviceGetAttribute(&v, hipDeviceAttributeWallClockRate, device) == hipSuccess ? v : -1;
}
