# Port of up213-port onto Radiance 2.14.0

Branch `up214-port`, from upstream 2.14.0 (`9de96b5f`, Dec 28 2026), with the 22 commits of
`up213-port` (`fdf733d9..93a5cbf3`) replayed by `git cherry-pick -x`. Code only so far: nothing
here has been compiled or run.

## Why
2.14 brings its own DFly2.1 drafter, with the output head run once over all draft rounds instead
of once a round (the speed review's R1, `rad-up213/arch/hyv4flash/hyv4flash_dfly.h:1513`), plus
scheduler, draft-depth, MLA, IQR-MoE and placement changes.

## What was replayed, and how conflicts were settled
Rule: keep 2.14's behaviour, and put our features on top of it.

| Commit | Result |
|---|---|
| 0e92de86, 0f6567fa, 5f159c7d, 130c92ff, ab5181d0, f932b19b, da818084, c4cb6f96, 384dee93, 93a5cbf3 | clean |
| 0e38bb29 (helper runtime) | CMakeLists: 2.14's list plus `runtime/helper.hip`. device.h: 2.14's `cp_queues`/`vmem_trim_bytes` and our `wait_value` |
| a52fab4a (helper bring-up) | mover.h: our `alone_` members only (2.14 already has `zero_region_*`). planner.cpp: 2.14's tower-on-disk totals, skipped for `helper_only` |
| 4094a344 (helper ranks' side) | rad_block_moe_q.h: 2.14's `rfused/sgfused/sfused` plus our drop mask; 2.14's CPU-tail diagnostic, and no CPU tail on a pass the helper serves |
| 4f4084b8 → c90b9d94 (score-calib, DFly2.1) | **2.14's DFly2.1 replaces the fork's.** Kept: `rad-convert --score-calib` and the Hy4 recipes. Added a name alias: a container whose logit-correction weights are `dfly.lc_*` (every file the fork's converter wrote, u4d5 included) loads through `Dfly::lcp`; 2.14's own name is `dfly.logit_correct_*` |
| 0d09a0d1, 7dece71a, c44cd1d2 (prefix cache, kept conversations, disk store) | `keep` threaded through 2.14's `note_used_batch`, `take_over(..., now, keep)` and `stamp_chain`. 2.14 removed `sweep_root`; its `sweep_dead_budget` now treats a checkpoint on disk as live. 2.14's request trace and our `cache=retain` both in the request log line |
| b35f0fa5, 846dde92, 50052745 (tests, plugin) | union of both sides |
| c71854f4 (load-aware depth) | our load-aware block, then 2.14's `lawless_cap` and `draft_depth_block_cut`; our old cut loop dropped |
| 0e51c37f (thinking off → `no_think`) | **dropped**: 2.14 does this itself (`probe_off_efforts` finds `no_think`; `apply_off_effort` maps none/minimal and `enable_thinking: false` to it) and tests it in `chat_test` and `server_test` |

## Checked without building
- The u4d5 file's drafter metadata (`rad-info`): every key 2.14's drafter reads is present
  (`dfly_enable_logit_correction 1`, `dfly_mtp_fusion fuse012`, `dfly_logit_correction_num_slots 7`,
  `dfly_has_own_lm_head 0`, ...).
- Its drafter tensors: every name 2.14 needs is there, with `dfly.lc_*` for the logit correction
  (hence the alias). No reconversion should be needed.
- Production's config keys are all in 2.14's option table, apart from section keys
  (`scheduler.stuck-exit`, `load-timeout`, the model alias) that 2.13 read the same way.

## Open, for the build window
1. **Compile.** 2.14 changed `rad_block_moe_q.h` (+400), `engine_bringup.cpp`, the placement code
   and the CPU tail heavily, so expect compile fixes like 2.13's (`e34986da`).
2. **Our tests against 2.14's drafter.** `hyv4flash_arch_test` and `hyv4flash_convert_test` were
   written for the fork's DFly2.1 (`dfly.lc_*`, a head a round). Expect failures to fix or drop
   where 2.14's `hyv4flash_dfly21_test` covers the same ground.
3. **Startup on u4d5:** the drafter must load through the alias; **the KV cache must come out at
   or above 1,114,120 tokens a card.** 2.14's planner changes may move the VRAM budget, and
   `host-pool-mib` is the knob if it doesn't.
4. **Benchmarks against `up213c`**: the quick bench (1/4/8 streams, 5 agents, cold 40K under load)
   and the KL check on the eval v2 set (`tools/hy41-quant`), which should match u4d5 on up213c to
   within the ±4% batching floor.

## Window 1 (Dec 30): build, tests, quality, speed
**Build:** image `radiance-hy4:up214` = `radiance:93a09ff3bf5c`, 268/268 host tests. Fixes needed
(`93a09ff3`): two merge slips (mover.h's `zero_region_*`; `pass_route` returns bool in 2.14), the
fork's three DFly2.1 pass tests dropped (2.14's `hyv4flash_dfly21_test` covers its drafter), the
convert test on 2.14's `dfly.logit_correct_*` names, and **`dfly_mtp_fusion 'slot0'` accepted as
the anchor fusion**: Hy4-flash's own config word, which 2.14 refused, so the Hy4 rollback file would
have lost its drafter.

**Quality** (eval v2, 620 docs, same batching as u4d5's up213c baseline): KL 0.0099 vs 0.0099,
+0.2% (95% −1.4..+1.9%); top-1 97.28 vs 97.32%. No source resolved.

**KV:** 1,115,404 tokens a card (up213c 1,114,976; floor 1,114,120).

**Speed** (production's config, tok/s; up213c one run, others means of three):

| Arm | c1 | c4 | c8 | 5 agents ~100K | 5 agents + cold 40K | cold 40K TTFT |
|---|---|---|---|---|---|---|
| up213c | 65.5 | 204.5 | 328.6 | 144.9 | 113.5 | 15.3 s |
| up214 | 77.0 | 218.4 | 349.7 | 168.4 | 113.3 | 14.2 s |
| up214, no `draft-depth-load-from` | 84.5 | 237.7 | 350.2 | 153.3 | 118.0 | 14.2 s |

`draft-depth-load-from: 1` stays: without it, 1–4 streams gain ~10% but 5 agents at 100K lose 9%,
which is the production workload.

## up214-speed (branch on up214-port)
The five 2.13 speed commits replayed: P-16, S-08 (+ tests), S-09, S-06. Conflicts: sink.cpp keeps
2.14's `prog_seq_` with S-08's deferred wake; mem_iface.h keeps 2.14's reused `toks_` with S-09's
chain; sched_test keeps both suffix tests. **C-06 dropped:** 2.14 uploads only the history rows a
step changed (`upload_rows`), its own answer to the same cost. Test fixes (`e51e823c`): the
kept-chain test passed its chain where `keep` goes; the S-08 wake test takes 2.14's progress notice
before sleeping. 268/268 host tests in the dev tree (`trigger_test`'s timing check failed once at
`-j10` and passes alone).

**Speed of the speed items** (production's config, tok/s, means; `5 agents` alone swings ±10% run
to run here):

| Image | c1 | c4 | c8 | 5 agents ~100K | 5 agents + cold 40K | cold TTFT | runs |
|---|---|---|---|---|---|---|---|
| up214 | 76.0 | 217.9 | 351.3 | 168.9 | 113.2 | 14.3 s | 4 |
| up214s (P-16, S-08, S-09, S-06) | 80.0 | 215.9 | 359.1 | 149.7 | 114.2 | 14.2 s | 4 |
| up214n (up214s without P-16, `e209e7d0`) | 75.6 | 224.6 | 367.7 | 164.5 | 117.2 | 14.1 s | 3 |

P-16 is reverted on `up214-speed-nop16`: with it, three of four runs of 5 agents at 100K fell to
137–148 tok/s (one gave 171). Without it, up214n is level with or above up214 everywhere, by margins
(c8 +5%, agents + cold +4%) that are within run-to-run noise. KV 1,115,404 tokens a card on all.
