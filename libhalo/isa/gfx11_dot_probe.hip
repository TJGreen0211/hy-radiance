/* E-01b: does gfx1100 have v_dot4_i32_iu8? A compile of this file answers it: an
 * unsupported instruction fails in the assembler, a supported one prints the exact
 * four-byte dot below. Bytes are little-endian in the dword. Compile with
 *   /opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1100 -std=c++17 -O2 \
 *     gfx11_dot_probe.hip -o gfx11_dot_probe
 */
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

__global__ void dot_probe(const uint32_t* a, const uint32_t* b, int32_t* y) {
    const int i = threadIdx.x;
    int32_t acc = 0;
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %0" : "+v"(acc) : "v"(a[i]), "v"(b[i]));
    y[i] = acc;
}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1) {
        std::printf("no HIP device\n");
        return 2;
    }
    const uint32_t ha = 0x04030201u, hb = 0x08070605u;  /* 1,2,3,4 and 5,6,7,8 */
    uint32_t *da = nullptr, *db = nullptr;
    int32_t *dy = nullptr, got = -1;
    if (hipMalloc(&da, 4) || hipMalloc(&db, 4) || hipMalloc(&dy, 4)) return 2;
    (void)hipMemcpy(da, &ha, 4, hipMemcpyHostToDevice);
    (void)hipMemcpy(db, &hb, 4, hipMemcpyHostToDevice);
    dot_probe<<<1, 1>>>(da, db, dy);
    if (hipDeviceSynchronize() != hipSuccess ||
        hipMemcpy(&got, dy, 4, hipMemcpyDeviceToHost) != hipSuccess) return 2;
    const int32_t want = 1 * 5 + 2 * 6 + 3 * 7 + 4 * 8;
    std::printf("  v_dot4_i32_iu8: got %d, want %d, %s\n", got, want,
                got == want ? "MATCH" : "wrong");
    (void)hipFree(da); (void)hipFree(db); (void)hipFree(dy);
    return got == want ? 0 : 1;
}
