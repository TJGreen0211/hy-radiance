#!/bin/bash
# Quiet window 2 of the recalibration (prepared Dec 28), after calibrate2.sh has finished:
#   1. convert hy41-flash-iqr-v4-u4d5-r2 (u4d5's recipe, experts on the u4d5 Grams, gate/up
#      rescale=1) onto the NVMe, ~4 h. If libquant refuses rescale=1, it reconverts without it.
#   2. its KL against the bf16 reference, measured exactly as u4d5's on Dec 27 (xylo corpus,
#      batch 24576 x 128, host-pool-mib 57344), so the two compare directly (~5 min)
#   3. the speed bench on production's config with the r2 file (same VRAM, so the same host pool),
#      against rb-base; KV checked against the floor (~10 min)
#   4. summary in work/r2-summary.txt; production restarted unchanged on u4d5. The r2 file stays
#      on the NVMe for a switch, which is the owner's decision.
# NEEDS PRODUCTION STOPPED. Log: work/r2-window.log.
set -u
H=/mnt/data/hf; W=$H/work; S=$H/scripts; B=$H/bench
NV=/home/tj/Documents/llama/models/rad
R2N=hy41-flash-iqr-v4-u4d5-r2; R2=$NV/$R2N.rad
RECIPE=$H/recipes/$R2N.recipe
PROD=/home/tj/Documents/llama/RadianceHy4Flash/deploy/compose/hy4flash.radiance.yaml
FLOOR=1114120
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$W/r2-window.log"; }
restart_prod() {
    docker rm -f hy41-eval >/dev/null 2>&1
    docker start radiance-hy4flash > /dev/null
    until curl -sf -m 5 http://127.0.0.1:5001/health > /dev/null; do sleep 10; done
    log "production healthy again"
}
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then log "production is running; stop it first"; exit 1; fi
grep -q 'calibrate2 done' $W/calibrate2.log 2>/dev/null || { log "calibrate2.sh has not finished"; exit 1; }
[ -s "$W/kld-xylo-bf16/kld.json" ] || { log "no bf16 reference in $W/kld-xylo-bf16"; exit 1; }
trap restart_prod EXIT
log "r2 window start"

# 1. conversion
if [ ! -s "$R2" ]; then
    avail=$(df --output=avail -B1G "$NV" | tail -1 | tr -d ' ')
    [ "$avail" -ge 150 ] || { log "only ${avail} GiB free on the NVMe; not converting"; exit 1; }
    NV=$NV $S/final_quant.sh radiance-hy4:hy41 "$RECIPE" $R2N >> "$W/r2-window.log" 2>&1
    rc=$?; log "r2 conversion: exit $rc"
    if [ $rc -ne 0 ] && grep -q 'rescale=1 refits' "$W/final_$R2N.log"; then
        log "libquant refused rescale=1 on gate/up: converting without it"
        rm -f "$R2"
        sed 's| rescale=1||' "$RECIPE" > "$H/recipes/$R2N-norescale.recipe"
        mv "$W/final_$R2N.log" "$W/final_$R2N.rescale-refused.log"
        NV=$NV $S/final_quant.sh radiance-hy4:hy41 "$H/recipes/$R2N-norescale.recipe" $R2N >> "$W/r2-window.log" 2>&1
        rc=$?; log "r2 conversion without rescale: exit $rc"
    fi
    [ $rc -eq 0 ] && [ -s "$R2" ] || { log "no r2 file; stopping"; exit 1; }
fi

# 2a. eval v2: r2 on every shard at the reference's batching, exactly as u4d5's baseline (base step)
E=$H/calib/eval2; P=$H/venv/bin/python
for i in $(python3 -I -c "import json; print(' '.join(str(i + 1) for i in range(len(json.load(open('$E/manifest.json'))['shards']))))"); do
    [ -s "$W/kld-eval2-r2-s$i.json.rows" ] && continue
    REF=$W/kld-eval2-bf16-s$i IMG=radiance-hy4:up213c MAXLEN=1024 POOL=57344 BATCH=24576 SEQS=128 \
        $S/kld.sh score "$R2" eval2-r2-s$i >> "$W/r2-window.log" 2>&1
    log "eval2 r2 s$i: exit $?"
done
$P -I "$S/eval2_paired.py" u4d5 r2 > "$W/eval2-r2-paired.txt" 2>&1
log "paired u4d5 vs r2: exit $? ($W/eval2-r2-paired.txt)"

# 2b. the old xylo corpus too, so r2 sits beside the Dec 27 numbers (~5 min)
CORPUS=$H/calib/xylo/xylo.jsonl IMG=radiance-hy4:up213c MAXLEN=1024 POOL=57344 \
    REF=$W/kld-xylo-bf16 BATCH=24576 SEQS=128 $S/kld.sh score "$R2" xylo-r2 >> "$W/r2-window.log" 2>&1
log "score xylo-r2: exit $?"

# 2c. task runs (GSM8K, MATH-500, tools) on port 5002 with production's config and the r2 file,
#     compared with both u4d5 runs (whose A/A flips are the floor)
y=$B/eval2-r2.yaml
sed -e 's|^  port: 5001|  port: 5002|' \
    -e '/^    prefix-cache-dir:/d' -e '/^    prefix-cache-dir-mib:/d' \
    -e '/^    prefix-cache-retain-ttl:/d' -e '/^    prefix-cache-dir-write-mib-per-hour:/d' \
    -e "s|^    model: /models/hy41-flash-iqr-v4-u4d5.rad|    model: /models/$R2N.rad|" "$PROD" > "$y"
if grep -q 'port: 5002' "$y" && grep -q "model: /models/$R2N.rad" "$y" && \
   docker run -d --name hy41-eval --init --network host --user 1000:1000 \
        --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
        --security-opt seccomp=unconfined --ulimit memlock=-1 \
        -e RADIANCE_HELPER_HOST_KEEP=1300 -e RADIANCE_HELPER_KEEPALIVE=0 \
        -v $NV:/models:ro \
        -v /home/tj/Documents/llama/RadianceHy4Flash/deploy/chat-templates:/chat-templates:ro \
        -v "$y:/etc/radiance/radiance.yaml:ro" radiance-hy4:up213c --config /etc/radiance/radiance.yaml >/dev/null; then
    until curl -sf -m 5 http://127.0.0.1:5002/health >/dev/null || ! docker ps --format '{{.Names}}' | grep -qx hy41-eval; do sleep 10; done
    if curl -sf -m 5 http://127.0.0.1:5002/health >/dev/null; then
        log "serve r2: ready; $(docker logs hy41-eval 2>&1 | grep -E '^I   kv cache ' | tail -1 | sed 's/  */ /g')"
        for s in gsm8k math500 tools; do
            f=$W/eval2-tasks/r2-a-$s.jsonl
            [ -s "$f" ] || { $P -I "$S/eval2_tasks.py" run http://127.0.0.1:5002 tj-gpt-flash $s "$f" >> "$W/r2-window.log" 2>&1; log "tasks r2-a $s: exit $?"; }
        done
        docker stop -t 120 hy41-eval >/dev/null
    fi
    docker logs hy41-eval > "$W/eval2-serve-r2.log" 2>&1; docker rm -f hy41-eval >/dev/null
    for s in gsm8k math500 tools; do
        for b in a b; do echo "== $s: u4d5-$b vs r2-a"; $P -I "$S/eval2_tasks.py" compare "$W/eval2-tasks/u4d5-$b-$s.jsonl" "$W/eval2-tasks/r2-a-$s.jsonl"; done
    done > "$W/eval2-r2-tasks.txt" 2>&1
    log "tasks compared: $W/eval2-r2-tasks.txt"
else
    log "serve r2: could not start (see $W/eval2-serve-r2.log)"; docker rm -f hy41-eval >/dev/null 2>&1
fi

# 3. speed on production's config
Y=$B/r2-prod.yaml
sed -e "s|/models/hy41-flash-iqr-v4-u4d5.rad|/models/$R2N.rad|" "$PROD" > "$Y"
grep -q "$R2N.rad" "$Y" || { log "could not point production's yaml at the r2 file"; exit 1; }
$S/speed_env.sh rb-r2 radiance-hy4:up213c "$Y" 1300 >> "$W/r2-window.log" 2>&1
log "bench rb-r2: exit $?"

# 4. summary
{
  echo "== eval v2: u4d5 vs r2, paired on the same bf16 reference"; cat $W/eval2-r2-paired.txt
  echo "== tasks: u4d5 runs vs r2"; cat $W/eval2-r2-tasks.txt
  echo "== KL against bf16 (reference at batch 24576; Xylolabs layout)"
  python3 -I $S/xylo_summary.py $W/kld-xylo-bf16 u4d5=$W/kld-xylo-u4d5.json t8=$W/kld-xylo-t8.json r2=$W/kld-xylo-r2.json
  grep -hE 'PPL' $W/kld-xylo-u4d5.log $W/kld-xylo-r2.log
  echo "== speed (tok/s): 1 stream x2, 4, 8 | 5 agents + cold 40K | cold 40K first token | KV"
  for a in rb-base rb-r2; do
      d=$(grep -E 'stream\(s\)' $B/$a/decode.txt 2>/dev/null | grep -oE '= [0-9.]+ tok/s' | awk '{printf "%s ", $2}')
      p=$(grep -oE '5 agents: [0-9]+ tokens in [0-9.]+ s = [0-9.]+ tok/s' $B/$a/pressure.txt 2>/dev/null | tail -1 | awk '{print $(NF-1)}')
      c=$(grep -oE 'cold 40K prompt under load: [0-9]+ tokens, [0-9.]+ s' $B/$a/pressure.txt 2>/dev/null | awk '{print $(NF-1)" s"}')
      kv=$(grep -E "$a: ready" $B/ab.log | tail -1 | grep -oE '[0-9]+ tokens' | head -1)
      echo "$a | $d | $p | cold $c | KV $kv (floor $FLOOR)"
  done
} > "$W/r2-summary.txt" 2>&1
log "summary written to $W/r2-summary.txt"
