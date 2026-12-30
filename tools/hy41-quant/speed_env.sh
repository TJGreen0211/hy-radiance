#!/bin/bash
# Speed A/B for the Hy4.1 switch: one arm = a bench container on port 5002 (never production's 5001)
# with the arm's production config, minus the on-disk prefix cache (production's store is not touched),
# then decode_diff.py (c1 x2, c4, c8) and agents_pressure.py (5 x ~100K, then the cold 40K under load).
#   usage: speed_ab.sh ARM IMAGE RADIANCE_YAML HELPER_HOST_KEEP     -> bench/ARM/*
# NEEDS PRODUCTION STOPPED (same cards).
set -u
ARM=${1:?arm}; IMG=${2:?image}; SRC=${3:?radiance yaml}; KEEP=${4:?helper host keep}; shift 4
EXTRA=(); for kv in "$@"; do EXTRA+=(-e "$kv"); done
B=/mnt/data/hf/bench
O=$B/$ARM
MODELS=/home/tj/Documents/llama/models/rad
mkdir -p "$O"
log() { echo "$(date -u +%FT%TZ) $ARM: $*" | tee -a "$B/ab.log"; }
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then log "production is running"; exit 1; fi
# the arm's config: port 5002, no disk store (its retain/ttl keys need the store)
sed -e 's|^  port: 5001|  port: 5002|' \
    -e '/^    prefix-cache-dir:/d' -e '/^    prefix-cache-dir-mib:/d' \
    -e '/^    prefix-cache-retain-ttl:/d' -e '/^    prefix-cache-dir-write-mib-per-hour:/d' \
    "$SRC" > "$O/radiance.yaml"
grep -q 'port: 5002' "$O/radiance.yaml" || { log "port not rewritten"; exit 1; }
for _i in $(seq 1 60); do ss -ltn | grep -qE ":5002\b" || break; sleep 2; done; sleep 45
log "start ($IMG, keep $KEEP, env $*)"
docker run -d --name hy41-bench --init --network host --user 1000:1000 \
    --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
    --security-opt seccomp=unconfined --ulimit memlock=-1 \
    -e RADIANCE_HELPER_HOST_KEEP="$KEEP" -e RADIANCE_HELPER_KEEPALIVE=0 "${EXTRA[@]}" \
    -v "$MODELS:/models:ro" -v /home/tj/Documents/llama/RadianceHy4Flash/deploy/chat-templates:/chat-templates:ro -v "$O/radiance.yaml:/etc/radiance/radiance.yaml:ro" \
    "$IMG" --config /etc/radiance/radiance.yaml > /dev/null || { log "run failed"; exit 1; }
until curl -sf -m 5 http://127.0.0.1:5002/health > /dev/null; do
    docker ps --format '{{.Names}}' | grep -qx hy41-bench || { docker logs hy41-bench > "$O/server.log" 2>&1; docker rm hy41-bench > /dev/null; log "server exited at startup"; exit 1; }
    sleep 10
done
log "ready; $(docker logs hy41-bench 2>&1 | grep -E '^I   kv cache ' | tail -1 | sed 's/  */ /g')"
free -m > "$O/free-ready.txt"; cat /proc/swaps >> "$O/free-ready.txt"
python3 -I "$B/decode_diff.py" > "$O/decode.txt" 2>&1; log "decode_diff exit $?"
python3 -I "$B/agents_pressure.py" "$B" 5 > "$O/pressure.txt" 2>&1; log "agents_pressure exit $?"
free -m > "$O/free-after.txt"; cat /proc/swaps >> "$O/free-after.txt"
docker stop -t 120 hy41-bench > /dev/null; docker logs hy41-bench > "$O/server.log" 2>&1; docker rm hy41-bench > /dev/null
log "done"
