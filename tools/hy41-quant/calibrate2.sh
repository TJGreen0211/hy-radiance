#!/bin/bash
# Hy4.1-flash recalibration (prepared Dec 28): the routed experts' GPTQ Grams recorded from the
# production quant (u4d5) itself instead of the boot container, over the doubled corpus
# (calib/corpus/calib2.jsonl, 2.35M tokens: calib.jsonl + ext.jsonl from build_corpus_ext.py).
# Each layer's experts are then fitted to the inputs the finished model feeds them.
#
# NEEDS PRODUCTION STOPPED (both R9700s). Six runs of 7 layers (host RAM holds ~20 GB of Grams at
# a time); ~60-80 min each at 2.35M tokens. RESUMABLE: a window whose log says it wrote its Hessians
# is skipped, so the six can be spread over several quiet windows. DEADLINE (UTC, e.g.
# DEADLINE=2026-12-29T06:00) stops before starting a window that cannot finish by then
# (WINDOW_MIN, default 85, per window). Production is restarted at the end of every invocation.
# No held-out pass: grams-heldout (from the boot container) is enough for --score-calib.
#   usage: [DEADLINE=...] calibrate2.sh
set -u
H=/mnt/data/hf
NV=/home/tj/Documents/llama/models/rad
MODEL=$NV/hy41-flash-iqr-v4-u4d5.rad
CORPUS=$H/calib/corpus/calib2.jsonl
GRAMS=$H/work/grams-u4d5
TREE=/home/tj/Documents/llama/rad-dfly21
IMG=${IMG:-radiance-hy4:hy41cal}       # dfly21 7498068d: the expert taps read the int8 arm (calibrates u4d5)
LOG=$H/work/calibrate2.log
WINDOW_MIN=${WINDOW_MIN:-85}
mkdir -p "$GRAMS"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
restart_prod() {
    docker start radiance-hy4flash > /dev/null
    until curl -sf -m 5 http://127.0.0.1:5001/health > /dev/null; do sleep 10; done
    log "production healthy again"
}
[ -s "$MODEL" ] && [ -s "$CORPUS" ] || { log "missing $MODEL or $CORPUS"; exit 1; }
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then
    log "production (radiance-hy4flash) is running; stop it first"; exit 1
fi
trap restart_prod EXIT
log "calibrate2 start (deadline ${DEADLINE:-none})"
for w in 0:7 7:14 14:21 21:28 28:35 35:42; do
    wl=$H/work/calib2-fit-${w/:/-}.log
    if grep -q "wrote .* Hessian" "$wl" 2>/dev/null; then log "window $w done before, skipped"; continue; fi
    if [ -n "${DEADLINE:-}" ] && [ $(( $(date -u +%s) + WINDOW_MIN * 60 )) -gt $(date -u -d "$DEADLINE" +%s) ]; then
        log "window $w would run past $DEADLINE: stopping here (rerun to resume)"; exit 0
    fi
    ok=0
    # u4d5's experts are ~3 GiB larger than the boot container's: a larger host pool if they do not place
    for pool in 46080 51200 57344; do
        cat > "$H/work/calib2.yaml" <<EOF
server:
  kernels: libr4d,libavx
models:
  hy41-calib:
    model: $MODEL
    tp: 2
    max-num-seqs: 4
    max-model-len: 40960
    max-num-batched-tokens: 8192
    no-prefix-cache: true
    placement: expert_tiered
    host-pool-mib: $pool
    ngram-placement: disk
    calib-corpus: $CORPUS
    calib-dir: $GRAMS
    calib-layers: "$w"
EOF
        log "window $w: starting (host-pool-mib $pool)"
        docker run --rm --init --name hy41-calib --network host --user 1000:1000 \
            --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
            --security-opt seccomp=unconfined --ulimit memlock=-1 \
            -v "$H:$H" -v "$NV:$NV" --entrypoint /opt/radiance/bin/radiance "$IMG" \
            --config "$H/work/calib2.yaml" > "$wl" 2>&1
        rc=$?
        log "window $w: exit $rc; $(grep -E 'calibration:.*wrote' "$wl" | tail -1)"
        if [ $rc -eq 0 ] && grep -q "wrote .* Hessian" "$wl"; then ok=1; break; fi
        grep -q 'startup stopped: out of memory' "$wl" || break   # only a placement failure retries
    done
    [ $ok = 1 ] || { log "stopping: see $wl ($(grep -E '^E ' "$wl" | head -2 | tr '\n' ' '))"; exit 1; }
done
# Only the experts' RADGRAM2 files are read from here (the recipe's trunk keeps work/grams), so no
# calib_st2gram pass; the trunk's safetensors stay as a record.
n=$(ls "$GRAMS" | grep -cE 'ffn_(gate_up|down)_exps')
log "calibrate2 done: $n expert Gram files in $GRAMS ($(du -sh "$GRAMS" | cut -f1))"
