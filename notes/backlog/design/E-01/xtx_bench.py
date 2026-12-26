# Microbenchmark of the 7900 XTX as a would-be expert worker for Hy4-flash.
# Hy4: hidden 3072, expert FFN 1536 (gate+up 3072->2x1536, down 1536->3072), top-16 of 512.
import torch, time

dev = torch.device("cuda:0")
print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| hip", torch.version.hip)
H, F = 3072, 1536


def timed(fn, iters=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000.0  # us


print("\n== link: pinned host <-> XTX (the XTX's PCIe 4.0 x4) ==")
for label, nbytes in [("1 row (6 KB)", H * 2), ("4 rows (24 KB)", 4 * H * 2),
                      ("32 rows (192 KB)", 32 * H * 2), ("2048 rows (12 MiB)", 2048 * H * 2),
                      ("64 MiB", 64 << 20)]:
    h = torch.empty(nbytes, dtype=torch.uint8).pin_memory()
    d = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    it = 50 if nbytes > (8 << 20) else 500
    up = timed(lambda: d.copy_(h, non_blocking=True), iters=it)
    dn = timed(lambda: h.copy_(d, non_blocking=True), iters=it)
    print(f"  {label:>20}: up {up:8.1f} us ({nbytes/up/1e3:6.2f} GB/s)   down {dn:8.1f} us ({nbytes/dn/1e3:6.2f} GB/s)")

print("\n== XTX memory bandwidth (device copy) ==")
a = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
b = torch.empty_like(a)
t = timed(lambda: b.copy_(a), iters=20)
print(f"  512 MiB copy: {t/1000:.2f} ms -> {2*a.numel()/t/1e3:.0f} GB/s (read+write)")
del a, b

print("\n== one expert's FFN at decode row counts (bf16 weights, so 8x the bytes of the ~2-bit container) ==")
wg = torch.randn(2 * F, H, dtype=torch.bfloat16, device=dev)
wd = torch.randn(H, F, dtype=torch.bfloat16, device=dev)
wbytes = (wg.numel() + wd.numel()) * 2
for M in (1, 4, 16, 64):
    x = torch.randn(M, H, dtype=torch.bfloat16, device=dev)

    def ffn():
        gu = x @ wg.t()
        g, u = gu[:, :F], gu[:, F:]
        return (torch.nn.functional.silu(g) * u) @ wd.t()
    t = timed(ffn, iters=300)
    print(f"  M={M:3d}: {t:7.1f} us  (weights {wbytes/2**20:.1f} MiB -> {wbytes/t/1e3:.0f} GB/s effective)")

print("\n== prefill-shaped compute: 2048 rows x 16 experts a layer, grouped as bmm ==")
E, rows = 16, 2048
xg = torch.randn(E, rows, H, dtype=torch.bfloat16, device=dev)
WG = torch.randn(E, H, 2 * F, dtype=torch.bfloat16, device=dev)
WD = torch.randn(E, F, H, dtype=torch.bfloat16, device=dev)


def pf():
    gu = torch.bmm(xg, WG)
    return torch.bmm(torch.nn.functional.silu(gu[..., :F]) * gu[..., F:], WD)
t = timed(pf, iters=10, warm=3)
flops = 2 * E * rows * (H * 2 * F + F * H)
print(f"  {t/1000:.2f} ms for {flops/1e9:.0f} GFLOP -> {flops/t/1e6:.1f} TFLOPS (bf16)")
print(f"  (each row hits 16 experts, so one layer of a 2048-token chunk is {flops/1e9:.0f} GFLOP of expert math)")
del xg, WG, WD

print("\n== one layer's round trip, captured in a HIP graph (no Python in the loop) ==")
# rows up, ~k experts' FFN on the XTX, one summed row per token back
for M, k in [(4, 8), (32, 32)]:
    hx = torch.randn(M, H, dtype=torch.bfloat16).pin_memory()
    hy = torch.empty(M, H, dtype=torch.bfloat16).pin_memory()
    dx = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
    # k experts' weights at bf16 sized to the ~2-bit container's bytes: shrink F by 8 for the byte count
    f = F // 8
    wgs = [torch.randn(2 * f, H, dtype=torch.bfloat16, device=dev) for _ in range(k)]
    wds = [torch.randn(H, f, dtype=torch.bfloat16, device=dev) for _ in range(k)]
    s = torch.cuda.Stream()

    def layer():
        dx.copy_(hx, non_blocking=True)
        acc = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
        for i in range(k):
            gu = dx @ wgs[i].t()
            acc += (torch.nn.functional.silu(gu[:, :f]) * gu[:, f:]) @ wds[i].t()
        hy.copy_(acc, non_blocking=True)
    with torch.cuda.stream(s):
        for _ in range(3):
            layer()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        layer()
    t = timed(lambda: g.replay(), iters=200)
    tx = timed(lambda: (dx.copy_(hx, non_blocking=True), hy.copy_(dx, non_blocking=True)), iters=500)
    print(f"  {M:2d} rows, {k:2d} experts on the XTX: {t:7.1f} us a layer (of which the two copies alone {tx:.1f} us)")
