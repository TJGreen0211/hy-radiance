You're picking up an implementation plan in the RadianceHy4Flash repo: /home/tj/Documents/llama/RadianceHy4Flash
(a fork of radiance, a C++/HIP LLM inference engine for AMD GPUs). The goal is to use one RX 7900 XTX now, and later
two, as "expert helper" cards. Each XTX holds whole routed experts of the Hy4-flash model and computes them itself,
so the two R9700 tensor-parallel ranks stop reading those experts from pinned host RAM. The aim is faster
multi-agent decode.

## Read first
1. notes/backlog/design/E-01.md: the plan (decisions D1–D12, data path, timing model, build cards E-01a..h,
   gates G1–G3, risks). It is a plan with predictions, not measured results.
2. notes/backlog/design/E-01/: the measurement scripts behind its §1 numbers (xtx_bench.py, decode_diff.py,
   agents_pressure.py, prompt40k.json, agents_pressure.out).
3. AGENTS.md and notes/backlog/CARDS.md (§2 merge bar, §3 lossy items, §6 working from outside). This feature
   changes output bits, so it ships behind a switch, off by default, with a KL report.

## Scope for this session
Do the first two build cards, and stop at their gates:
- **E-01b, gfx1100 kernels.** Bring libhalo (gfx1151, RDNA 3.5) up on the 7900 XTX (gfx1100). That means widening
  its two gfx1151-only gates (libhalo/CMakeLists.txt:24 and the gfx_target_version 110501 test in rad_plugin_open,
  halo_rows.cpp ~11877-11896), or copying the units into a new library. Run halo_selftest on the XTX for
  moe_gemm_iqr, moe_gemm_w4a8i8 (w4nl64a8i8h), had_quant_act_i8g (n=1536), swiglu_clamped_bf16,
  moe_scatter_inv and moe_gather_inv. Then measure at Hy4's shapes (gate_up N=3072 K=1536, down N=1536 K=1536;
  1–64 rows a run, 8–32 experts; 4096 rows × 16 slots at a 10–50 % share). Gate G2: decode band ≥ 300 GB/s of
  weights read, prefill ≥ 20 TOPS. Settle the gfx11 open points on the card: the WMMA fragment layout
  (libr3d/README.md vs libhalo/halo_wmma.h) and whether v_dot4_i32_iu8 exists.
- **E-01a, bring-up and the round trip.** Only after asking the user, because it needs the R9700s and so Hy4 must
  be stopped. Build the helper device path with a stand-in helper op that returns a zero partial. Implement the
  card-to-card handshake as plan D8 specifies: signal values, not event record/wait, because of the stale-partial
  race D8 explains. Gate G1: round trip ≤ 25 µs p50 / ≤ 50 µs p99 at 30 rows; ≤ +3 % step time; byte-identical
  output; a stress run that delays the helper at random and never reads a stale partial.
- Write the results to notes/backlog/measurements/E-01a.md and E-01b.md (under 40 KB). If a gate fails, write
  notes/backlog/closed/E-01x.md with the numbers and stop.

## The machine (the user's server, not a lane)
- Ryzen 5 9600X, 91 GiB RAM. 2× Radeon AI PRO R9700 (gfx1201, 32 GB) on PCIe 5.0 x8 at 00:01.1 / 00:01.3,
  power-capped 210 W by LACT. 1× RX 7900 XTX (gfx1100, 24 GB) at 0000:13:00.0 on PCIe 4.0 x4, render node
  /dev/dri/renderD130. A second XTX is planned for a chipset slot. P2P works between all cards (rocm-smi
  --showtopoaccess).
- The XTX is free for this work: nothing else needs it (ComfyUI doesn't matter).
- Hy4-flash serves agents on :5001 from docker compose: RadianceHy4Flash/deploy/compose/hy4flash.yaml with
  hy4flash.radiance.yaml, image radiance-hy4:latest (local branch local/hy4-vision-sizing-fix, commit dfebf7bb on
  upstream 0c2f91db). Rollback tag: radiance-hy4:previous. Inside the container the engine already sees the XTX as
  "device 2, not serving gfx1100".

## Hard rules
- Ask before stopping, restarting or reconfiguring Hy4: the user's agents use it. Stop it with
  `docker compose -f hy4flash.yaml stop`, a clean stop that writes its prefix cache to disk.
- Never run docker builds or heavy compiles while Hy4 is up. Hy4 pins ~72 GiB of 91 GiB RAM, and a build beside it
  caused two GPU hangs (stuck-exit watchdog). Builds either happen with Hy4 stopped, or not at all.
- The config file is bind-mounted live. Never add keys the running image doesn't know: an unknown key turns the
  next restart into a crash loop.
- Do not touch `reasoning-effort-map` in hy4flash.radiance.yaml.
- No sudo. Don't push, open PRs or comment upstream unless the user asks. Work on a new local branch off
  local/hy4-vision-sizing-fix.
- XTX-only experiments can run any time without touching Hy4. Isolate them by mapping only renderD130:
  `docker run --rm --device /dev/kfd --device /dev/dri/renderD130 --group-add <render gid> --group-add <video gid>
  --security-opt seccomp=unconfined ...`, as in E-01.md §7. A ROCm torch image (comfyui-comfyui:latest) is
  available.
- Report honestly: paste only numbers you ran, and say plainly when a gate fails.

## Build notes
- docker/build.sh builds from `git archive` of a commit, so only committed files reach the image. Commit first.
- For the XTX's code objects use `-t 'gfx1201;gfx1100'`. Use `-J 4`.
- Three host tests are broken upstream (they fail without our changes too). Skip them along with the usual list:
  `-E '^(arch_test|bailing_hybrid_arch_test|flint_arch_test|hyv4flash_calib_test|hf_logits_to_kld_test|avx_check|plugin_test|dashboard_test|artifact_sums|hyv4flash_convert_test|device_test|format_test)$'`
- `docker/build.sh --target build` stops before the tests (tagged radiance-build), so test binaries can be run
  directly. A full build is ~30 min; the Docker build cache was cleared.
- To compile a single test on the host without Docker, use /opt/rocm/llvm/bin/clang++ (host g++ fails on this
  tree).

## Measured baseline (E-01.md §1)
- 5 agents × 100K context live: 81.7 ms per decode step, 127 tok/s aggregate. ~43 % of the step is host-RAM expert
  reads (469 per step per card, ~75 µs each).
- XTX link: 7.0 GB/s bulk, ~13 µs up / ~9 µs back for a 4-row decode transfer.

Start by reading E-01.md and the libhalo sources, then plan E-01b and tell me (the user) what you will run before
touching any GPU.
