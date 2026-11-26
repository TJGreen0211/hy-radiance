/* E-01b: settle the gfx11 WMMA fragment map on the card, not from a doc.
 *
 * The two candidate operand maps in the tree disagree:
 *   libr3d/README.md:157  k = 8*(e>>2) + 4*(lane>>4) + (e&3), eight bf16 a lane
 *   libhalo/halo_wmma.h   k = e, sixteen bf16 a lane, lanes 16-31 replicate
 * This launches one 16x16x16 bf16 WMMA for both operand maps and both accumulator maps
 * against a host product of small exact integers. Exactly one combination should print
 * zero error; the others should be badly wrong. Compile for the card under test with
 *   /opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1100 -std=c++17 -O2 \
 *     gfx11_wmma_probe.hip -o gfx11_wmma_probe
 */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>

typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float  v8f   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t bf16(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ void put16(uint32_t* w, int i, float f) {
    const uint32_t h = bf16(f);
    w[i >> 1] |= h << ((i & 1) ? 16 : 0);
}

/* LAYOUT 0: halo_wmma.h. LAYOUT 1: libr3d/README.md (zero-fill the other eight).
 * DMAP 0: halo's D[2*e + lane/16][lane%16]. DMAP 1: the gfx12-style D row lane%16. */
template <int LAYOUT, int DMAP>
__global__ void wmma_probe(float* out) {
    const int lane = threadIdx.x;
    uint32_t au[8] = {}, bu[8] = {};
    if constexpr (LAYOUT == 0) {
        const int row = lane & 15, col = lane & 15;
        for (int e = 0; e < 16; ++e) {
            const int k = e;
            put16(au, e, (float)((row % 4 + 1) * (k % 4 + 1)));
            put16(bu, e, (float)((col % 4 + 1) * ((k >> 2) % 4 + 1)));
        }
    } else {
        const int row = lane & 15, col = lane & 15;
        for (int e = 0; e < 8; ++e) {
            const int k = 8 * (e >> 2) + 4 * (lane >> 4) + (e & 3);
            put16(au, e, (float)((row % 4 + 1) * (k % 4 + 1)));
            put16(bu, e, (float)((col % 4 + 1) * ((k >> 2) % 4 + 1)));
        }
    }
    union { uint32_t u[8]; v16bf f; } a, b;
    for (int i = 0; i < 8; ++i) { a.u[i] = au[i]; b.u[i] = bu[i]; }
    v8f c = {};
    c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.f, b.f, c);
    float cv[8];
    for (int e = 0; e < 8; ++e) cv[e] = c[e];
    if constexpr (DMAP == 0) {
        const int col = lane & 15;
        for (int e = 0; e < 8; ++e) out[(2 * e + (lane >> 4)) * 16 + col] = cv[e];
    } else {
        const int row = lane & 15;
        for (int e = 0; e < 8; ++e)
            out[row * 16 + 8 * (e >> 2) + 4 * (lane >> 4) + (e & 3)] = cv[e];
    }
}

static float av(int r, int k) { return (float)((r % 4 + 1) * (k % 4 + 1)); }
static float bv(int k, int c) { return (float)((c % 4 + 1) * ((k >> 2) % 4 + 1)); }

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1) {
        std::printf("no HIP device\n");
        return 2;
    }
    float want[256], got[256], *d = nullptr;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) {
            float s = 0.0f;
            for (int k = 0; k < 16; ++k) s += av(r, k) * bv(k, c);
            want[r * 16 + c] = s;
        }
    if (hipMalloc(&d, sizeof want) != hipSuccess) return 2;
    const char* names[4] = { "halo operands, halo D", "halo operands, README D",
                             "README operands, halo D", "README operands, README D" };
    for (int combo = 0; combo < 4; ++combo) {
        if (hipMemset(d, 0, sizeof want) != hipSuccess) return 2;
        if (combo == 0) wmma_probe<0, 0><<<1, 32>>>(d);
        else if (combo == 1) wmma_probe<0, 1><<<1, 32>>>(d);
        else if (combo == 2) wmma_probe<1, 0><<<1, 32>>>(d);
        else wmma_probe<1, 1><<<1, 32>>>(d);
        if (hipDeviceSynchronize() != hipSuccess ||
            hipMemcpy(got, d, sizeof got, hipMemcpyDeviceToHost) != hipSuccess) return 2;
        double worst = 0.0;
        for (int i = 0; i < 256; ++i) worst = std::max(worst, (double)std::fabs(got[i] - want[i]));
        std::printf("  %-26s max |err| %8.1f  %s\n", names[combo], worst,
                    worst == 0.0 ? "MATCH" : "wrong");
    }
    (void)hipFree(d);
    return 0;
}
