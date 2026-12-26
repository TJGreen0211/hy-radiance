# Porting the Hy4 fork (dfly21) onto upstream Radiance 2.13.0

Branch `up213-port` starts at upstream-ro/main fdf733d9 (Radiance 2.13.0, 2026-12-23). The fork's
own work is `855f2b6b..dfly21` (the last upstream merge is 855f2b6b): 63 files, +4,362 / -222 lines
outside notes/docs. Upstream changed ~276K lines since then (squashed releases, so 855f2b6b is not
an ancestor of main).

## Why port
No-helper timing runs (same config, KV 689K vs 684K tokens a card): main decode pass 21.8 vs 17.2 ms
at c1, ~30.5 vs ~24.2 at c4, ~42.0 vs ~35.5 at c8; cold 40K prompt beside 5 agents 28.9 vs 16.8 s.
Upstream's gains are in the routed-expert kernels, the two-rank junction / all-reduce split,
gemm_i8_kpar2, the router and the Engram path, all inside its restructuring (libgeneric,
kernelcommon, renamed ops), so they do not move as single kernels.

## Trial merge (git merge-tree, base 855f2b6b): 60 conflicts
- 47 content conflicts, 111 hunks (the regions are large because upstream rewrote the code around
  them; the fork's own lines in them are a small part).
- 13 files the fork changed that upstream deleted.

| Fork feature | Fork size | Conflicts with 2.13 |
|---|---|---|
| E-01 XTX expert helper | core/runtime helper* (~2,000 new lines, carry over), engine_bringup +606, place/mover/planner/stager, aql, ctx/issue | engine_bringup 4 hunks, engine.cpp 6, aql 6, ctx 3, mover 2, planner, stager; libr4d drop masks and gather addend: r4d_moe.hip 8, r4d_rows 4, r4d_fuse, r4d_shapes, r4d_moe_sort/gather; libhalo rows 9 hunks; upstream deleted libhalo/halo_router_scatter.hip and halo_selftest.cpp |
| DFly2.1 (Hy4.1 drafter) | arch/hyv4flash ~230 lines, rad_convert --score-calib, recipes, tests | hyv4flash_dfly.h 5 hunks; upstream deleted the dfly recipes, tests/hyv4flash_arch_test.cpp and _convert_test.cpp (the DFly2.1 tests need a new home) |
| Prompt-cache retain (X-Radiance-Cache) | server + prefix + the disk store | **upstream removed the disk prefix store** (`--prefix-cache-dir` is refused; pcstore.cpp/h and engine_pcache.cpp deleted; only VRAM + host tiers, saved at a stop with --prefix-cache-save). Keeping 3-day app chats on NVMe means carrying the whole store (~1,600 lines) back onto upstream's rewritten prefix.cpp / kvtier |
| Start-up crash fix (e7a4de65) | aql.cpp +30 | upstream does not have it (no dladdr / module_live in aql.cpp): carry |
| Kept-memory sysctl, deploy configs | deploy only | none |

- 5-bit expert down (w5nl64) exists upstream (libr4d r4d_moe.hip, r4d_rows.cpp), so the u4d5 file
  should load; not tried.

## Order
1. Start-up crash fix and helper runtime files (new files, small integration).
2. Helper integration: libr4d drop masks + gather addend, place/mover, engine_bringup, libhalo rows.
3. DFly2.1 against upstream's hyv4flash (MoeQ/ActQ renames, on-device Engram hashing), tests rehomed.
4. Retain: decision needed (port the disk store, or keep retain in host memory only).
5. Build and full suite in a window; then the no-helper and helper benches against dfly21.

## Conflicted files (hunks, conflicted lines incl. upstream side)
```
3 1573 core/config.cpp
1 1439 docs/GUIDE.md
4 1387 libr4d/r4d_rows.cpp
6 1378 core/engine.cpp
9 1342 libhalo/halo_rows.cpp
1 1100 tests/server_test.cpp
1 1043 libr4d/r4d_fuse.cpp
4 727 core/engine_bringup.cpp
1 638 libr4d/r4d_shapes.cpp
3 500 libr4d/r4d_selftest.cpp
2 428 libr3d/r3d_rows.cpp
8 254 libr4d/r4d_moe.hip
5 213 core/mem/prefix.cpp
6 134 core/device/aql.cpp
6 126 core/mem/prefix.h
2 120 core/place/mover.h
1 115 core/mem/kvtier.cpp
4 103 tools/rad_convert.cpp
2 95 core/engine.h
2 94 core/device/device.h
3 77 core/runtime/ctx.h
1 72 tests/format_test.cpp
5 67 arch/hyv4flash/hyv4flash_dfly.h
2 65 core/rad_core.h
1 60 abi/rad_runtime.h
1 57 tests/engine_e2e_test.cpp
2 53 core/server/oai.cpp
2 49 core/mem/kvtier.h
1 41 libgeneric/gen_qsa_select_bf16.hip
1 38 tests/arch_fakes.h
1 38 libhalo/halo_model_bf16.hip
2 33 libr4d/r4d_moe_gather.h
3 29 core/place/mover.cpp
2 23 tests/config_test.cpp
1 23 core/runtime/issue.cpp
1 19 core/place/planner.h
1 17 core/runtime/ctx.cpp
1 16 core/server/liveview.h
1 16 core/sched/mem_iface.h
1 14 core/server/dashboard.cpp
1 11 libhalo/CMakeLists.txt
1 10 arch/hyv4flash/hyv4flash_vision.h
1 9 core/CMakeLists.txt
1 7 core/server/oai.h
1 6 libr4d/r4d_moe_sort.h
1 6 core/place/planner.cpp
1 5 core/place/stager.cpp
```
