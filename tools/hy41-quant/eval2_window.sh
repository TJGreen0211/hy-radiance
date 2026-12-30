#!/bin/bash
# Eval v2 maintenance window: build the eval set's bf16 reference once and the incumbent's (u4d5)
# baseline on it, so every later candidate costs only its own scoring and task runs.
#
# NEEDS PRODUCTION STOPPED (both R9700s and the XTX). Refuses to start if it is running; restarts it
# on exit, however the script ends.
#
#   STEPS   which steps, in order (default: own assemble ref base tasks)
#     own       serve the int8-trunk file (t8, from the 8 TB drive) on port 5002 and write the
#               own-answer set (eval2_gen_own.py)                                     ~25-35 min
#     assemble  own answers + neutral documents -> calib/eval2/shard{1..N}.jsonl      ~1 min
#     ref       bf16 reference of each shard in SHARDS not recorded yet
#               (work/kld-eval2-bf16-s{i}; ~52 min a 24,576-token batch, 2 a shard)    ~2 h a shard
#     base      u4d5 on each recorded shard at the reference's batching (24576 x 128)  ~12 min a shard,
#               and the A/A floor (u4d5 at 8192 x 16) on FLOOR_SHARDS (default 1 2)    ~12 min a shard
#     tasks     serve u4d5 on 5002 with production's config; GSM8K, MATH-500, tools, twice (A/A)
#                                                                                    ~1-1.5 h
#   SHARDS  shard numbers for ref/base (default: every shard in the manifest)
#   DEADLINE UTC time (e.g. 2026-12-29T06:30) after which no step starts that cannot finish
#
#   e.g.  eval2_window.sh                                    everything (~13 h)
#         STEPS="own assemble ref" SHARDS="1 2" eval2_window.sh   first window, ~4.5 h
#         STEPS="ref" SHARDS="3 4 5" eval2_window.sh              second window, ~6 h
#         STEPS="base tasks" eval2_window.sh                        third window, ~2.5 h
set -u
H=/mnt/data/hf; W=$H/work; S=$H/scripts; E=$H/calib/eval2; B=$H/bench
P=/mnt/data/hf/venv/bin/python
IMG=radiance-hy4:up213c
PROD=/home/tj/Documents/llama/RadianceHy4Flash/deploy/compose/hy4flash.radiance.yaml
U4D5=/home/tj/Documents/llama/models/rad/hy41-flash-iqr-v4-u4d5.rad
T8=${T8:-/mnt/data/models/rad/hy41-flash-iqr-v4-u4d5-t8.rad}   # serve it from the NVMe (/models/...): page-ins from the HDD stall
STEPS=${STEPS:-own assemble ref base tasks}
LOG=$W/eval2-window.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then
    echo "production (radiance-hy4flash) is running; stop it first"; exit 1
fi
restore() {
    docker rm -f hy41-eval >/dev/null 2>&1
    log "restarting production"
    docker start radiance-hy4flash >/dev/null
    for _i in $(seq 1 120); do
        [ "$(docker inspect -f '{{.State.Health.Status}}' radiance-hy4flash 2>/dev/null)" = healthy ] && { log "production healthy"; return; }
        sleep 10
    done
    log "production NOT healthy after 20 min: check it"
}
trap restore EXIT

# time left before DEADLINE, in minutes (a large number when unset)
left() {
    [ -z "${DEADLINE:-}" ] && { echo 100000; return; }
    echo $(( ($(date -u -d "$DEADLINE" +%s) - $(date -u +%s)) / 60 ))
}
fits() {   # fits MINUTES WHAT
    local l; l=$(left)
    if [ "$l" -lt "$1" ]; then log "skip $2: needs ~$1 min, $l min to DEADLINE"; return 1; fi
}

# serve MODEL TAG: a radiance on port 5002 with production's config, the model swapped, no disk store
serve() {
    local model=$1 tag=$2 y=$B/eval2-$2.yaml
    sed -e 's|^  port: 5001|  port: 5002|' \
        -e '/^    prefix-cache-dir:/d' -e '/^    prefix-cache-dir-mib:/d' \
        -e '/^    prefix-cache-retain-ttl:/d' -e '/^    prefix-cache-dir-write-mib-per-hour:/d' \
        -e "s|^    model: /models/hy41-flash-iqr-v4-u4d5.rad|    model: $model|" "$PROD" > "$y"
    grep -q 'port: 5002' "$y" && grep -q "model: $model" "$y" || { log "serve $tag: config not rewritten"; return 1; }
    docker run -d --name hy41-eval --init --network host --user 1000:1000 \
        --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
        --security-opt seccomp=unconfined --ulimit memlock=-1 \
        -e RADIANCE_HELPER_HOST_KEEP=1300 -e RADIANCE_HELPER_KEEPALIVE=0 \
        -v /home/tj/Documents/llama/models/rad:/models:ro -v /mnt/data/models/rad:/mnt/data/models/rad:ro \
        -v /home/tj/Documents/llama/RadianceHy4Flash/deploy/chat-templates:/chat-templates:ro \
        -v "$y:/etc/radiance/radiance.yaml:ro" "$IMG" --config /etc/radiance/radiance.yaml >/dev/null \
        || { log "serve $tag: docker run failed"; return 1; }
    until curl -sf -m 5 http://127.0.0.1:5002/health >/dev/null; do
        if ! docker ps --format '{{.Names}}' | grep -qx hy41-eval; then
            docker logs hy41-eval > "$W/eval2-serve-$tag.log" 2>&1; docker rm hy41-eval >/dev/null
            log "serve $tag: exited at startup (log $W/eval2-serve-$tag.log)"; return 1
        fi
        sleep 10
    done
    log "serve $tag: ready; $(docker logs hy41-eval 2>&1 | grep -E '^I   kv cache ' | tail -1 | sed 's/  */ /g')"
}
unserve() {
    docker stop -t 120 hy41-eval >/dev/null; docker logs hy41-eval > "$W/eval2-serve-$1.log" 2>&1
    docker rm hy41-eval >/dev/null
}

shard_list() {
    if [ -n "${SHARDS:-}" ]; then echo "$SHARDS"; return; fi
    python3 -I -c "import json; print(' '.join(str(i + 1) for i in range(len(json.load(open('$E/manifest.json'))['shards']))))"
}
shard_min() {   # estimated reference minutes for shard $1
    python3 -I -c "import json, math; s = json.load(open('$E/manifest.json'))['shards'][$1 - 1]; print(math.ceil(s['tokens'] / 24576) * 52 + 15)"
}

log "eval2 window: steps [$STEPS], deadline ${DEADLINE:-none}"
for step in $STEPS; do
  case $step in
    own)
        [ -s "$E/own_answers.json" ] && { log "own: answers exist, kept"; continue; }
        fits 40 own || continue
        serve "$T8" t8 || exit 1
        $P -I "$S/eval2_gen_own.py" http://127.0.0.1:5002 tj-gpt-flash >> "$LOG" 2>&1
        rc=$?; unserve t8; log "own: exit $rc"
        case $T8 in /models/*) rm -f "/home/tj/Documents/llama/models/rad/${T8#/models/}" && log "own: deleted the NVMe copy of $T8" ;; esac
        [ $rc = 0 ] || exit 1 ;;
    assemble)
        if [ -s "$E/manifest.json" ] && ls -d "$W"/kld-eval2-bf16-s* >/dev/null 2>&1; then
            log "assemble: a reference already exists; shards kept as they are"; continue
        fi
        $P -I "$S/eval2_build.py" assemble >> "$LOG" 2>&1 || { log "assemble failed"; exit 1; } ;;
    ref)
        for i in $(shard_list); do
            R=$W/kld-eval2-bf16-s$i
            [ -s "$R/kld.json" ] && { log "ref s$i: recorded, kept"; continue; }
            fits "$(shard_min "$i")" "ref s$i" || break
            rm -rf "$R"   # a run that stopped part-way leaves no kld.json; start it over
            CORPUS=$E/shard$i.jsonl REF=$R IMG=$IMG MAXLEN=1024 BATCH=24576 SEQS=128 \
                $S/kld.sh record "$W/hy41-bf16.rad" eval2-bf16-s$i >> "$LOG" 2>&1
            log "ref s$i: exit $?"
            [ -s "$R/kld.json" ] || { log "ref s$i: no kld.json; stopping"; exit 1; }
        done ;;
    base)
        for i in $(shard_list); do
            R=$W/kld-eval2-bf16-s$i
            [ -s "$R/kld.json" ] || { log "base s$i: no reference yet"; continue; }
            fits 30 "base s$i" || break
            [ -s "$W/kld-eval2-u4d5-s$i.json.rows" ] || {
                REF=$R IMG=$IMG MAXLEN=1024 POOL=57344 BATCH=24576 SEQS=128 \
                    $S/kld.sh score "$U4D5" eval2-u4d5-s$i >> "$LOG" 2>&1; log "base s$i: exit $?"; }
            case " ${FLOOR_SHARDS:-1 2} " in *" $i "*) ;; *) continue ;; esac
            [ -s "$W/kld-eval2-u4d5b8k-s$i.json.rows" ] || {
                REF=$R IMG=$IMG MAXLEN=1024 POOL=57344 BATCH=8192 SEQS=16 \
                    $S/kld.sh score "$U4D5" eval2-u4d5b8k-s$i >> "$LOG" 2>&1; log "floor s$i: exit $?"; }
        done
        $P -I "$S/eval2_paired.py" u4d5 u4d5b8k --allow-batch-mismatch > "$W/eval2-floor.txt" 2>&1
        log "A/A floor table: $W/eval2-floor.txt" ;;
    tasks)
        fits 100 tasks || continue
        serve /models/hy41-flash-iqr-v4-u4d5.rad u4d5 || exit 1
        mkdir -p "$W/eval2-tasks"
        for run in a b; do
            for s in gsm8k math500 tools; do
                f=$W/eval2-tasks/u4d5-$run-$s.jsonl
                [ -s "$f" ] && continue
                $P -I "$S/eval2_tasks.py" run http://127.0.0.1:5002 tj-gpt-flash $s "$f" >> "$LOG" 2>&1
                log "tasks u4d5-$run $s: exit $?"
            done
        done
        unserve u4d5
        for s in gsm8k math500 tools; do
            $P -I "$S/eval2_tasks.py" compare "$W/eval2-tasks/u4d5-a-$s.jsonl" "$W/eval2-tasks/u4d5-b-$s.jsonl"
        done > "$W/eval2-tasks-floor.txt" 2>&1
        log "task A/A floor: $W/eval2-tasks-floor.txt" ;;
    *) log "unknown step $step"; exit 1 ;;
  esac
done
log "eval2 window done"
