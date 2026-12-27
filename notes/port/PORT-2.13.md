# Porting the Hy4 fork (dfly21) onto upstream Radiance 2.13.0

Branch `up213-port` starts at upstream-ro/main fdf733d9 (Radiance 2.13.0, 2026-12-23). The fork's
own work is `855f2b6b..dfly21` (the last upstream merge is 855f2b6b): 63 files, +4,362 / -222 lines
outside notes/docs. Upstream changed ~276K lines since then (squashed releases, so 855f2b6b is not
an ancestor of main).

## Window 1 result (Dec 26-27 UTC): built, tested, benchmarked; production not switched

Image `radiance-hy4:up213` = `radiance:2.13.0` 95e0dc565cb5 (commit 50052745): 239/239 tests.

Needed before Hy4.1 u4d5 would start on 2.13 (commit 50052745):
- Clamped SwiGLU into the 5-bit (W5NL) down: upstream refuses it; the fork's a8c3aebd (clamp
  into bf16, then had_quant_act_fp8) ported to GateQuant (rad_linear.h) and MoeQ.
- libr4d `had_quant_act_fp8` entry + row restored (2.13 removed them; the rotated E4M3 kernel
  form was still there), with the fork's `moe_w4_rot` selftest (passes on R9700 and XTX).
- mover: the helper's alone region held back from `spare_host`, which 2.13's dynamic host
  arena otherwise takes whole (startup out of memory).
- Risk kept open: ~770 fork commits (Nov 17-29) are not in upstream's history; upstream
  squashes releases, so content may or may not be in 2.13. Hard gaps surface as declare
  refusals; soft (speed) ones only in benchmarks.

XTX: port's libhalo passes production's selftest in full (1,375 checks). 2.13's newer selftest
fails some cases identically on production's libhalo (libr4d-only pins; libhalo's w4nl64a8i8h
decode is off the host decode by <1%, long-standing, Hy4 4-bit down only).

Bench (speed_ab.sh, production config, port 5002, two runs each, alternating):

| | today (hy41) | 2.13 port |
|---|---|---|
| 1 stream | 69.7 / 72.9 | 78.3 / 77.7 |
| 4 streams | 176.8 / 194.4 | 230.5 / 229.8 |
| 8 streams | 261.8 / 302.7 | 308.3 / 303.2 |
| 5 agents ~100K | 120.6 / 141.4 | 173.1 / 169.0 |
| 5 agents + cold 40K | 96.7 / 103.8 | 118.4 / 121.6 |
| cold 40K TTFT | 23.1 / 21.1 s | 14.8 / 14.9 s |
| KV a card | 1,123,596 | 1,114,976 (floor 1,114,120) |

KL vs bf16 (kld-val-bf16, 1 seq, 16K chunks, span 8, pool 47616): 2.2.0 0.1746 / 91.32% / PPL
x1.0084; 2.13 0.1813 / 91.19% / x1.0183; 2.13 + helper 0.1802 / 91.28% / x1.0179.

Retain across restart (separate empty dir): retained 14,396-token prompt 14,384 cached after a
restart (2.1 s vs 6.2 s), read from disk in 0.04 s; prefix_store_* metrics report.

Switching production to this image empties production's prompt cache (key includes the image).

## Status (Dec 26, code-only pass done; nothing built or run)
Ported, as local commits on `up213-port` (90 files, +6,809 / -180 outside notes and docs):

| Piece | Commits | Notes |
|---|---|---|
| XTX helper runtime, bring-up, placement, live view | 0e38bb29, a52fab4a | helper files carried; the hooks redone against 2.13's engine_bringup, mover, planner, stager |
| Ranks' side: drop mask on every sort form, gather addend, MoeQ copy-out/wait | 4094a344 | in 2.13's shared schema table (abi/rad_op_schemas.h) and kernelcommon's fuse rule; the wide prefill gather is off when an addend is present (`wide_ok = !ad`), a possible prefill cost |
| libhalo for gfx1100, helper reads libgeneric too | 0f6567fa | libhalo's rad_plugin_open still declines here, so the engine never loads it; HelperOps dlopens it directly. zero_tail ported |
| On-card checks for the mask and addend | 5f159c7d | r4d_selftest |
| DFly2.1 drafter, rad-convert --score-calib, Hy4 recipes | 4f4084b8 | 5 conflicts in hyv4flash_dfly.h resolved by hand |
| Disk prompt cache and X-Radiance-Cache: retain | 0d09a0d1, 7dece71a, c44cd1d2 | kvtier disk records, kept conversations and the store's import/page-in/export in prefix.cpp, pcstore/pchash/engine_pcache, options in the opt_* table, metrics, header. `--prefix-cache-dir` and `--prefix-cache-save` are refused together. Page-in keys from media_keys |
| Deploy configs, E-01 notes | 130c92ff | |

Not needed on 2.13: the start-up crash fix (e7a4de65; 2.13 has no kernel-scratch scan), the
Hy4 vision `max_seg` fix (upstream has it), the per-library schema edits (one shared table now),
the 5-bit down rows (upstream has them).

Deferred to the build window:
- Tests: hyv4flash_arch_test and hyv4flash_convert_test (DFly2.1 cases; 6,700 lines on the old
  fakes, upstream deleted both), pcstore_test, mem_test (kept conversations, disk records),
  helper_alone_test, place_test, engine_e2e_test, server_test (retain header), config_test,
  format_test, trigger_test, r4d_emu test_moefuse.
- halo_selftest's Hy4 perf extras (--hy4, --draw).

Estimate for the window (production stopped):
1. First build: expect compile errors, since none of this has been compiled. 1-3 hours of fixing,
   at the build's ~30 min a pass.
2. Full suite plus the re-homed tests and on-card self-tests: 1-2 hours, more if a port bug shows.
3. Bench against dfly21 with the helper on (1/4/8 streams, 5 agents, cold 40K), KV size, RAM,
   retain page-in after a restart: about 1 hour.
So one long window (4-6 hours) or two shorter ones. The gain with the helper on is unmeasured.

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

## Long-context decode gap (Dec 27) and the drafting ports
Production on the port since Dec 27 01:31 UTC. The user's real agent prompt (161K -> 230K context,
one session), 3 runs: 98.8 / 104.3 / 105.9 tok/s vs 113.1 / 118.8 on radiance-hy4:hy41 (8-12 %
slower; per generated token +12.6 % by a per-request fit). Cold 161K alone: 48 s on both. Port
counters over those runs: 29.4 ms a decode step (best 23.6), ~2.8 tokens a step, 69 % accepted.

Differences found in code (not yet measured on the cards):
- 2.13's depth cut for a block drafter (DFly2) is the confidence threshold only; the fork's
  load-aware rule over the block (e71cb41e) and exploration (38b1dc17) were missing.
  -> ported, c71854f4 (draft_depth_block_load, block settle into the online tables,
  --draft-depth-explore, default 20).
- The global suffix cache (33cbb805, 4e32307c, 08f02b4b) was missing (production: 256 MiB,
  persisted as tj-gpt-flash.suffix in the prefix-cache dir). -> ported, next commit
  (--draft-suffix-global-mib, default 256; radiance:suffix_global*_total metrics).
  The store's startup cleanup only removes `<name>.<32 hex>` folders, so the .suffix file stays.
- 2.13 adds --draft-hybrid on (prompt lookup instead of the head on 8+ token matches): untested.
- Fork decode fusions not in 2.13 (fixed cost a step, not the context-dependent part):
  gemm_nt_q_dual, moe_gather_inv_i8g, RADIANCE_HY4_FUSE_QPROJ, lm_head chain at M <= 2, D-10.

Both ports only syntax-checked (production serving). Deferred: gsuffix_test.cpp and the fork's
block-depth cases of mtp_rrs_test / sched_test.

Window plan (~1.5 h, production stopped):
1. Build + full tests.
2. Single-stream decode at 8K / 50K / 100K / 200K, greedy and sampled, on hy41, the current
   up213 image and the new build: step ms and tokens a step from /stats deltas.
3. If drafting is the gap: --draft-hybrid off and --draft-depth-lawless 3 on the new build.
4. If step time is the gap: per-op stamps at 200K on both (stampgaps.py).

## Window 2 result (Dec 27 05:55-08:05 UTC)
Built c71854f4 (block cost rule + exploration), c4cb6f96 (global suffix cache), 384dee93 (config_test
values) and 0e51c37f (thinking off -> no_think, fork e9b13775): image radiance-hy4:up213c
(a0176c7b3377), 239/239 tests. Production switched to it at 08:05 UTC.

The real cause of the "copy" gap: on 2.13 `reasoning_effort: none` (and every other spelling of
thinking off) still reasoned, because Hy4's template takes only no_think/high and never reads
enable_thinking. Every earlier port benchmark (decode_diff, agents_pressure, longctx) used
reasoning_effort none, so the port was measured on its reasoning text and hy41 on answers: the
earlier "+20-44 %" under load was inflated, and the long-context "copy slower / prose faster"
split came from the same thing. The user's agent asks for thinking on both images, so its runs
were not hit by this directly.

Like for like after the fix (bench/lc-*, longctx.py; single stream, 8K-200K, step time equal on
both at 28-31 ms):
- answers (effort none): hy41 117.6 tok/s mean, up213c 115.8 (copy 149.5 / 147.9, prose 85.7 / 83.7)
- thinking on:           hy41 121.0, up213c 127.3
Under load (speed_ab.sh, answers): 1 stream 68.5 vs 69.7/72.9; 4 streams 214 vs 177/194;
8 streams 330 vs 262/303; 5 agents 157.5 vs 121/141; 5 agents + cold 40K 110 vs 97/104;
cold 40K TTFT under load 14.9 s vs 21-23 s. --draft-hybrid off: no change.

Not reproduced in the synthetic runs: the user's real 8-12 % gap. Left candidates: the global
suffix cache (warm on hy41 with 1,354 responses, missing on up213; up213c read the same file at
start, 1,332 responses) and run-to-run spread (hy41's own real runs spread 112-131 tok/s).
