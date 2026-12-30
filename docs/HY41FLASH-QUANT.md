# Quantising Hy4.1-flash: the u4d5 recipe, how it was made and measured, and what was tried

This is the record of the Hy4.1-flash (`tencent/Hy4.1-flash`) quant that serves on one machine with two
R9700s (TP2) and an RX 7900 XTX expert helper. It covers:

- every step to rebuild the production file, `hy41-flash-iqr-v4-u4d5.rad`;
- how its quality was measured, and how much to trust the numbers;
- each experiment that tried to improve it, with its result.

The general Hy4-flash guide is [HY4FLASH-QUANT.md](HY4FLASH-QUANT.md). The calibration mode itself is in
ARCHITECTURES.md under "Calibrating Hy4-flash". The DFly2.1 drafter work is in
`notes/backlog/design/D-21.md`.

Everything named `tools/hy41-quant/*` is the script that was actually run. Those scripts have this
machine's paths at the top (`H=/mnt/data/hf`, the model dir `NV=...`, image tags), so edit them
before use. [tools/hy41-quant/README.md](../tools/hy41-quant/README.md) lists what each one does.

## Results

| File | Recipe | Size | Mean KL vs bf16, eval v2 | Top-1, eval v2 | Decode speed | Status |
|---|---|---|---|---|---|---|
| **u4d5** | `data/recipes/hy41-flash-iqr-v4-u4d5.recipe` | 145.9 GiB | **0.0099** | **97.32 %** | baseline | **production** |
| u4d5-t8 (int8 trunk) | `...-u4d5-t8.recipe` | 147.4 GiB | not scored (WikiText: −10.7 % against u4d5) | not scored (WikiText: +0.6 pp) | 10–13 % slower | not adopted |
| u4d5-r2 (recalibrated) | `...-u4d5-r2.recipe` | 145.9 GiB, byte for byte the same size | −0.1 % (95 %: −2.8 to +2.9) | −0.02 pp | the same | no gain |

- t8 was measured before eval v2 existed, only on the WikiText and own-answers set ("What was tried" below).
- **u4d5** has a size, VRAM and speed cost that fits the serving constraints:
  - a KV cache of at least 1,114,120 tokens a card;
  - the XTX's band of experts;
  - an fp8 Engram.
- Every other lever tried here gave either no gain, or a gain that costs speed or VRAM.

### u4d5 against bf16, per text type (eval v2, 620 documents, 119,487 scored tokens)

| Text type | Docs | Tokens | Mean KL | Top-1 | PPL ratio |
|---|---|---|---|---|---|
| Chat | 120 | 24,086 | 0.0065 | 97.12 % | 1.0024 |
| Code | 100 | 22,193 | 0.0062 | 97.15 % | 1.0009 |
| Reasoning | 80 | 19,570 | 0.0041 | 97.97 % | 1.0034 |
| Tool calls | 80 | 2,049 | 0.0032 | 99.07 % | 0.9891 |
| Multilingual | 80 | 13,313 | 0.0178 | 96.00 % | 1.0023 |
| Own answers | 160 | 38,276 | 0.0213 | 96.59 % | 0.9923 |
| **All (types weighted equally)** | 620 | 119,487 | **0.0099** | **97.32 %** | 0.9988 |

The 99th-percentile token KL is 0.210, and the 99.9th is 0.687.

**WikiText-2, laid out the way Xylolabs measured their GGUFs** (80 windows of 512 tokens inside an
assistant turn, second half scored):

| | Mean KL (95 %) | Top-1 | PPL |
|---|---|---|---|
| u4d5 | 0.0329 (0.0302–0.0362) | 93.18 % | 3.635, against bf16's 3.595 |
| Xylolabs Q4_K_M, their published figures | 0.0171 | 95.13 % | — |

That comparison is only approximate. Their figures are llama.cpp's, against their own bf16 reference.
radiance's own batching noise on this set is 0.0100 (see the noise floor below).

**Tasks** (greedy, no thinking; u4d5 run twice to measure the flip floor):

| Suite | Items | u4d5 run A | u4d5 run B | Flips A vs B |
|---|---|---|---|---|
| GSM8K | 1,319 | 95.91 % | 96.29 % | 17 (1.3 %) |
| MATH-500 | 500 | 86.40 % | 86.20 % | 17 (3.4 %) |
| Tool calls | 300 | 87.00 % | 87.00 % | 4 (1.3 %); 98.7 % of calls valid |

In MATH-500, 33 items hit the 2,048-token limit. That costs every candidate the same.

## What the recipe does

The recipe applies these forms by weight class. The rest is left as the checkpoint holds it.

| Weights | Form | Calibrated |
|---|---|---|
| Routed experts, gate_up | IQR trellis, u4 codes (`tcq=16 tcq_code=mad tcq_rows=128`), Hadamard (`fwht128`), f32 row scale, `tcq_gain=1.12` | GPTQ, per-expert Gram |
| Routed experts, down | `w5nl` group 64 non-linear table, fp8 group scales, `rule=search cd=3`, `fwht128` | GPTQ, per-expert Gram; an expert routed fewer than 6,144 rows uses the layer's pooled Gram |
| Trunk: attention q_a/q_nope/q_rope/gate, dense and shared gate_up, latent_in | u5 trellis, `tcq_gain=1.16` (`tcq_rows` 256 or 128; see HY4FLASH-QUANT.md on TP) | GPTQ |
| Trunk: attn_output, dense and shared down, latent_out | rotated int8, group 128 | GPTQ |
| LM head | int8, group 128 | GPTQ |
| Engram table | fp8 E4M3 rows, bf16 scale, RTN | — |
| DFly2.1 drafter linears | IQ8R (rotated int8, group 256), RTN; `lc_out` and the slot scales bf16 | — |
| kv_a, kv_b, router, indexer, norms, embeddings | as shipped | — |

- **The Engram table stays at fp8 or above.** That's a fixed requirement for this deployment, not a
  quality finding.
- **Why a 5-bit down:** each down projection's output error on held-out calibration text (layers 3, 14, 25
  and 36, `rad-convert --score-calib`):
  - u4 down: 0.0767
  - **w5nl down: 0.0406** (chosen)
  - w6nl down: 0.0231 (more bytes, slower)

  For reference on the same measure, Tencent's official INT4 g128 is 0.1007 and RTN g128 is 0.1175.

## Rebuilding u4d5

The images were built from this branch: `radiance-hy4:hy41` at a4e330f0 for conversion, and
`radiance-hy4:hy41cal` at 7498068d for calibrating an IQR model. Use `docker/build.sh` with the `-E`
exclusions in `tools/hy41-quant/calprobe_window.sh`.

The numbers above were measured on an image from the 2.13 port branch, `up213-port` (in this repo,
commit 93a5cbf3). That branch serves the same files. Its batching differs slightly from this branch's, so measure
both candidates on the same image.

Time and machine figures below are from 2× R9700 (32 GB) and 91 GB of RAM.

1. **Download** `tencent/Hy4.1-flash`, about 411 GB of bf16 safetensors.
2. **Engram hash tables:**
   ```sh
   python3 data/hy4flash_engram_tables.py <ckpt> engram-tables.safetensors
   ```
3. **bf16 reference container,** used only for KL measurement (`tools/hy41-quant/boot_convert.sh` shows the
   flags; Engram fp8, the same as the quant):
   ```sh
   rad-convert <ckpt> --add engram-tables.safetensors --recipe data/recipes/hy4-flash-bf16.recipe -o hy41-bf16.rad
   ```
   It's 351 GiB, so put it on any disk. It's read sequentially when recording a reference.
4. **Boot container,** the model calibration runs on: experts RTN `w4nl64`, trunk bf16, made with
   `data/recipes/hy4-flash-w4nl64-rtn.recipe`. `boot_convert.sh` runs it CPU-only, 3 threads, beside a
   serving machine. Put it on the fast disk, since calibration pages experts from it.
5. **Calibration corpus** (`tools/hy41-quant/build_corpus.py <chat_template.jinja> <out>`). Rows come from
   the HF datasets-server API, are rendered through Hy4.1's own chat template, and are capped at about 32K
   tokens a document.

   | Source | Dataset | Docs in `calib.jsonl` |
   |---|---|---|
   | Agent | nebius/SWE-agent-trajectories | 35 |
   | Tools | NousResearch/hermes-function-calling-v1 (func_calling) | 146 |
   | Code | ise-uiuc/Magicoder-OSS-Instruct-75K | 290 |
   | Chat | HuggingFaceH4/ultrachat_200k (train_sft) | 116 |
   | Reasoning | open-thoughts/OpenThoughts-114k | 51 |

   That makes 638 documents and 1,176,739 tokens. A disjoint `heldout.jsonl` has 76 documents, about 140K
   tokens. `build_corpus_ext.py` adds a third disjoint pass, `ext.jsonl`, and writes `calib2.jsonl`: 1,255
   documents, 2,347,694 tokens. Only r2 used `calib2.jsonl`.
6. **Calibrate** (`tools/hy41-quant/calibrate.sh`) with production stopped:
   - TP2, `placement: expert_tiered`, no XTX helper, `max-num-batched-tokens 8192`, `host-pool-mib 46080`;
   - six runs of 7 layers (`calib-layers: "0:7"` ... `"35:42"`), so the host holds about 20 GB of Grams at
     a time;
   - about 30 minutes a window over 1.18M tokens;
   - then `python3 tools/calib_st2gram.py grams` for the trunk;
   - the same six windows over `heldout.jsonl` into `grams-heldout`, for `--score-calib`.

   The Grams take about 240 GB.
7. **Convert** (`tools/hy41-quant/final_quant.sh`), about 3.7 hours. Trellis GPTQ runs on the cards and is
   bit-identical to the host's, so production must be stopped:
   ```sh
   CALIB=$PWD/grams rad-convert <ckpt> --add engram-tables.safetensors \
       --recipe data/recipes/hy41-flash-iqr-v4-u4d5.recipe --max-spec 7 --gpus 0,1,2 -o hy41-flash-iqr-v4-u4d5.rad
   ```
   - **Check the log:** `libquant: no calibration for` must not appear. The script counts it and refuses the
     file if it does.
   - **Expect fallbacks:** about 944 experts on the pooled down Gram with the 1.18M-token corpus.
   - **Expected file size:** 156,657,369,088 bytes.
8. **Serve:** production's config for this machine is `deploy/compose/hy4flash.radiance.yaml` and
   `hy4flash.yaml` in this branch. It uses TP2 with the XTX helper (`RADIANCE_HELPER_HOST_KEEP=1300`),
   `host-pool-mib 48640` and `num-speculative-tokens 7`. KV is 1,114,976 tokens a card.

## How quality was measured (eval v2)

A KL number means little without a noise floor and a paired comparison. Two early measurements on this
model were wrong for exactly that reason (see "What didn't work"). The protocol that produced the numbers
above:

- **Documents** (`tools/hy41-quant/eval2_build.py`): 620 short conversations, each up to and including one
  assistant reply. The last min(reply tokens, 256) tokens are scored. All of them are disjoint from every
  calibration corpus:

  | Type | Source |
  |---|---|
  | Chat | UltraChat test_sft |
  | Code | Magicoder-Evol-Instruct |
  | Tool calls | Hermes glaive_func_calling |
  | Multilingual | Aya, at most 6 a language |
  | Reasoning | OpenThoughts rows not in calibration |
  | Own answers | 160 answers written by the model itself (`eval2_gen_own.py`) |

- **Reference:** the bf16 container records its log-probabilities once (`kld.sh record`, 5 shards, about
  2 h 15 min each at 24,576 tokens × 128 sequences). The Engram is fp8, as in the quant.
- **Candidates** are scored against it at the **same batching** (`kld.sh score`, `host-pool-mib 57344` so
  the 24,576-token batch places). That takes about 7 minutes for all shards.
- **Paired comparison** (`eval2_paired.py BASE CAND`):
  - the KL change per text type, with a 95 % interval from a bootstrap over documents;
  - a Wilcoxon test, top-1, p99 and the PPL ratio.

  It refuses runs at different batching unless asked to (`--allow-batch-mismatch`).
- **Tails** (`eval2_tail.py`): counts of tokens above KL 0.1, 0.5 and 1.0 with document-bootstrap
  intervals, and the worst 5 % of documents picked both ways.
- **Noise floor:** u4d5 scored at 8,192 × 16 instead of 24,576 × 128 moves the overall KL by −0.4 % (95 %:
  −3.8 to +3.0). So changes under about 4 % overall are not resolvable. Tool calls score only about 26
  tokens a document and are noisier.
- **Tasks** (`eval2_tasks.py run|compare`): GSM8K (1,319), MATH-500 (500) and 300 Hermes tool calls,
  served with production's config on a second port. Compare with McNemar's test against both u4d5 runs.
  Identical runs already flip 1–3 % of answers, because batching changes greedy outputs. So only about
  1 point on GSM8K, or 2–3 points on MATH-500, is detectable.

`tools/hy41-quant/eval2_window.sh` runs the whole set-up, and `r2_window.sh` shows how a candidate is
converted, scored, task-run and benchmarked in one window.

## What was tried

| Experiment | What changed | Result | Verdict |
|---|---|---|---|
| 4-bit down (u4) | u4 trellis down | held-out down error 0.0767, against 0.0406 for w5nl | dropped; the 5-bit down is fast enough |
| 6-bit down | w6nl down | 0.0231 | not built; costs bytes and decode speed |
| **int8 trunk (t8)** | the u5 trellis trunk at rotated int8, head bf16 | WikiText KL 0.0293 against 0.0329 (−10.7 %, paired 95 % −13.0 to −8.5 %); own answers 0.0133 against 0.0148 | **not adopted**: decode 10–13 % slower (1 stream 60 against 69.5 tok/s; 8 streams 288–296 against 331), and the extra ~0.76 GiB a card has to come from expert residency |
| **Recalibrate from u4d5 (r2)** | expert Grams recorded from u4d5 itself instead of the boot container; corpus doubled to 2.35M tokens; `rescale=1` on gate_up | eval v2 −0.1 % (−2.8 to +2.9), every text type unresolved; WikiText 0.0320; tasks within the flip floor; tails the same (tokens above 0.1: 3,088 against 3,079); speed and size identical | **no gain**. Recording from the quant changes the Grams only slightly: cosine 0.996–0.9999 pooled, per-expert down medians 0.97–0.99. Experts on the pooled Gram fell from 944 to 377, but those experts are too rarely routed to move any average |

## Other measurements

- **Is radiance computing Hy4.1 correctly?** Yes:
  - radiance bf16 against the official transformers code (WikiText, 2,048 tokens): KL 0.023, with NLL and
    entropy matching;
  - llama.cpp's per-document NLL on the same token ids matches radiance's (D-21).
- **Batching sensitivity:** Hy4.1 is unusually sharp. On hard text, about 3.5 % of positions put the right
  token below a uniform guess, so float reordering from different batching moves KL a lot:
  - on WikiText, 0.0100 for the same file at two batchings;
  - on a 64K corpus of agent and chat text, 0.27.

  The first KL report for u4d5 (0.343, D-21) was mostly this. Always score reference and candidate at the
  same batching, and report the floor.

## What didn't work, and pitfalls

- **Comparing KL at different batching.** It counted engine noise as quant error (0.343 against a real
  0.0099 on eval v2).
- **Calibrating an IQR model before 050fb210** was refused: `the int8 arm ... outside calibration`. From
  050fb210 and 7498068d onward, the expert taps read the int8 codes that the expert GEMMs read. The
  per-expert down tap reads the rotated E4M3 pair behind a w5nl down, and int8 behind a trellis down.
  Covered by `hyv4flash_calib_test` and `r4d_selftest --case gram_accum`.
- **Serving a model from an HDD:** page-ins are random and stall the engine at a fraction of a MB/s. Copy
  the file to NVMe first. Recording the bf16 reference from an HDD is fine, since it reads sequentially.
- **`rescale=1` on the w5nl down** is refused: its group scales are fp8. Only the trellis gate_up takes it.
- **Converting or building beside a serving engine** caused KFD queue evictions and once a production
  hang. Run conversions with the engine stopped, or CPU-only with a guard (`boot_convert.sh`,
  `move_rad.sh`).
- **Large-batch scoring** needs a bigger host pool (57,344 MiB rather than production's 48,640). At 24,576
  tokens a step, about 5 GiB of experts a card have nowhere else to go.
- **The Xylolabs comparison** mixes engines and references, so treat it as a rough guide only. Their
  noise floor was 0.0042 in llama.cpp, against radiance's 0.0100 on the same layout.

## Open

- **The remaining gap to the best published 4-bit GGUF** (WikiText 0.0329 against 0.0171) isn't
  calibration (r2). The levers left all spend bits:
  - the int8 trunk (proven −10.7 %, costs speed);
  - more bits in layers 25–39, where both outside quants put theirs;
  - per-expert gate_up Grams weighted by routing (needs code).

  None has been tried at zero speed cost.
- **Long context** (past 1,024 tokens) isn't in eval v2.
- **Rare-expert domains** aren't targeted either. r2's better coverage there can't be shown with this set.
