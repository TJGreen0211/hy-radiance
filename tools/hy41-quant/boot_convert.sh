#!/bin/bash
# Hy4.1-flash boot container (uncalibrated w4nl64 experts) for the calibration run.
# Waits for the verified download, writes the Engram hash tables, plans, then converts with
# 3 CPU threads in a capped container (no GPU) while a guard watches production's KFD queue
# evictions: on the first increase it pauses the converter (docker pause) and exits, so the run
# can be reviewed and resumed with `docker unpause hy41-convert`.
set -u
H=/mnt/data/hf
REL=$H/tencent-Hy4.1-flash
W=$H/work
TREE=/home/tj/Documents/llama/rad-dfly21
IMG=radiance-hy4:latest
NV=/home/tj/Documents/llama/models/hy41-work   # NVMe: calibration pages experts from it
OUT=$NV/hy41-w4nl64-boot.rad
LOG=$W/boot_convert.log
mkdir -p "$W"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
evicted() { cat /sys/class/kfd/kfd/proc/*/stats_*/evicted_ms 2>/dev/null | paste -sd+ | bc; }

want=$(wc -l < "$REL/.manifest.tsv")
until [ "$(find "$REL" -name '*.ok' | wc -l)" -ge "$want" ]; do sleep 60; done
grep -q FAIL "$H/hy41-get.log" && { log "download has FAIL lines; stopping"; exit 1; }
log "download verified ($want files)"

if [ ! -s "$W/engram-tables.safetensors" ]; then
    nice -n 19 "$H/venv/bin/python" -I "$TREE/data/hy4flash_engram_tables.py" "$REL" \
        "$W/engram-tables.safetensors" >> "$LOG" 2>&1 || { log "engram tables failed"; exit 1; }
    log "engram tables written"
fi

run() {   # rad-convert in a capped, GPU-less container
    docker run --rm "$@"
}
CPUS=${CPUS:-3}; MEM=${MEM:-12g}
common=(--user 1000:1000 --cpus $CPUS --memory $MEM --memory-swap $MEM -e OMP_NUM_THREADS=$CPUS -e ROCR_VISIBLE_DEVICES=99
        -v "$H:$H" -v "$NV:$NV" -v "$TREE/data/recipes:/recipes:ro" --entrypoint /opt/radiance/bin/rad-convert)
args=("$REL" --add "$W/engram-tables.safetensors" --recipe /recipes/hy4-flash-w4nl64-rtn.recipe
      --max-spec 0)

run "${common[@]}" "$IMG" "${args[@]}" -o "$OUT" --plan-only > "$W/boot_plan.txt" 2>&1 \
    || { log "plan-only failed: $(tail -3 "$W/boot_plan.txt")"; exit 1; }
log "plan written to $W/boot_plan.txt"

docker rm -f hy41-convert >/dev/null 2>&1
docker run -d --name hy41-convert "${common[@]}" "$IMG" "${args[@]}" -o "$OUT" > /dev/null \
    || { log "converter did not start"; exit 1; }
log "converter started ($CPUS threads, $MEM cap)"

prev=$(evicted)
while [ "$(docker inspect -f '{{.State.Running}}' hy41-convert 2>/dev/null)" = true ]; do
    sleep 30
    now=$(evicted)
    if [ "$now" -gt "$prev" ]; then
        docker pause hy41-convert > /dev/null
        log "PAUSED: production evicted_ms rose $prev -> $now ($((now - prev)) ms in 30 s)"
        exit 2
    fi
    prev=$now
done
rc=$(docker inspect -f '{{.State.ExitCode}}' hy41-convert)
docker logs hy41-convert > "$W/boot_convert.rad-convert.log" 2>&1
log "converter exited $rc; $(ls -la "$OUT" 2>/dev/null)"
exit "$rc"
