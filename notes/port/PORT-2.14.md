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
