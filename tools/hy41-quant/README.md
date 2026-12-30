# tools/hy41-quant: the scripts behind the Hy4.1-flash quant

These are the scripts that built, calibrated and measured `hy41-flash-iqr-v4-u4d5` and its experiments.
[docs/HY41FLASH-QUANT.md](../../docs/HY41FLASH-QUANT.md) explains the method and the results.

They are copied as run, so they're orchestration for one machine, not a packaged tool. Before running any
of them, edit the variables at the top:

| Variable | Here | What it is |
|---|---|---|
| `H` | `/mnt/data/hf` | work area: checkpoint, corpora, Grams, references, logs (large disk) |
| `NV` | `/home/tj/Documents/llama/models/rad` | fast disk the quantised files are written to and served from |
| `REL` | `$H/tencent-Hy4.1-flash` | the downloaded checkpoint |
| `TREE` | `.../rad-dfly21` | a checkout of this branch |
| `IMG` | `radiance-hy4:hy41`, `:hy41cal`, `:up213c` | images built with `docker/build.sh` |
| `PROD` | `.../deploy/compose/hy4flash.radiance.yaml` | the serving config the benchmarks and task runs copy |
| Container `radiance-hy4flash` | — | the production engine. Window scripts refuse to start while it runs and restart it when they exit |

- **Device groups:** `--group-add 992 --group-add 44` are this machine's render and video groups.
- **Python:** `$H/venv` has numpy, jinja2 and tokenizers.

## Build the inputs

| Script | Does | Time |
|---|---|---|
| `build_corpus.py TEMPLATE OUT` | calibration and held-out corpora from public datasets, rendered with the release's chat template | minutes |
| `build_corpus_ext.py TEMPLATE OUT` | a third disjoint pass, plus `calib2.jsonl` (calib + ext, 2.35M tokens) | minutes |
| `boot_convert.sh` | Engram tables, then the boot container (RTN w4nl64 experts, bf16 trunk), CPU-only and guarded against GPU evictions | hours |

## Calibrate and convert (engine stopped)

| Script | Does | Time |
|---|---|---|
| `calibrate.sh` | six 7-layer windows from the boot container over `calib.jsonl` into `work/grams`, then over `heldout.jsonl` into `work/grams-heldout`; resumable | ~3 h + ~1 h |
| `calibrate2.sh` | the same from u4d5 itself over `calib2.jsonl` into `work/grams-u4d5`; `DEADLINE=` stops between windows | ~5.3 h |
| `calprobe_window.sh` | builds the calibration image, runs its tests, records one window, and compares the Grams with `gram_compare.py` | ~1.5 h |
| `gram_compare.py OLD NEW LO HI` | scale-free comparison of two Gram sets (pooled, per-expert, trunk) | minutes |
| `final_quant.sh IMAGE RECIPE NAME` | `rad-convert` with the recipe on the cards, then counts weights with no calibration and fails on any | ~3.7 h |
| `score_recipes.sh` | `rad-convert --score-calib` on the held-out Grams, to compare recipes per weight class | — |
| `move_rad.sh SRC DST FILE` | moves a file to another drive beside a serving engine: direct I/O, paused on evictions, checksummed | ~1 h for 150 GB |

## Measure

| Script | Does |
|---|---|
| `kld.sh record\|score MODEL TAG` | one KL run in a container. `REF`, `CORPUS`, `BATCH`, `SEQS`, `POOL` and `IMG` come from the environment |
| `eval2_build.py neutral\|assemble` | builds the eval v2 documents and shards |
| `eval2_gen_own.py URL MODEL` | writes the own-answer set from a served model |
| `eval2_window.sh` | eval v2 set-up: `STEPS="own assemble ref base tasks"`, `SHARDS=`, `DEADLINE=` |
| `eval2_paired.py BASE CAND` | paired per-text-type KL change with intervals (reads `work/kld-eval2-<name>-s<i>.json`) |
| `eval2_tail.py` | tail comparison (KL thresholds, worst documents) of u4d5 against r2; edit the names in it |
| `eval2_tasks.py run URL MODEL SUITE OUT` and `compare A B` | GSM8K, MATH-500 and tool calls; McNemar test on flips |
| `xylo_corpus.py`, `xylo_summary.py`, `xylo_window.sh` | the WikiText layout Xylolabs used, the summary table, and the t8 window |
| `r2_window.sh` | one candidate end to end: convert, eval v2, WikiText, tasks, speed bench, summary |
| `speed_env.sh ARM IMG YAML KEEP [ENV=...]`, `decode_diff.py`, `agents_pressure.py` | speed bench: 1, 4 and 8 streams, 5 agents, a cold 40K prompt under load, and the KV check |

The corpora and the eval documents are not in the repo, because they're rebuilt from the public
datasets. The bf16 reference recordings aren't either: they're 5 shards of about 25 GB each.
