#!/bin/bash
# Quiet-window run (planned Dec 27): the quality gap, measured like Xylolabs, and the int8-trunk quant.
#   1. bf16 reference on calib/xylo/xylo.jsonl (experts streamed from the 8 TB drive; in as few passes
#      as the cards take: a pass costs ~1.2 h of drive reads, whatever its tokens)
#   2. u4d5 against it, twice (same settings: determinism), and a noise floor (u4d5 against itself
#      under other batching, as Xylolabs' micro-batch 256 against 512)
#   3. the int8-trunk quant (recipes/hy41-flash-iqr-v4-u4d5-t8.recipe) onto the NVMe, then its KL
#   4. its speed (speed_env.sh), host-pool-mib raised until the KV cache holds the floor
#   5. production restarted (unchanged: u4d5), the t8 file moved to the 8 TB drive (guarded)
# NEEDS PRODUCTION STOPPED by the caller. Log: work/xylo-window.log; summary: work/xylo-summary.txt
set -u
H=/mnt/data/hf; W=$H/work; S=$H/scripts; B=$H/bench
NV=/home/tj/Documents/llama/models/rad
U=$NV/hy41-flash-iqr-v4-u4d5.rad
T8N=hy41-flash-iqr-v4-u4d5-t8; T8=$NV/$T8N.rad
PROD=/home/tj/Documents/llama/RadianceHy4Flash/deploy/compose/hy4flash.radiance.yaml
FLOOR=1114120
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$W/xylo-window.log"; }
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then log "production is running; stop it first"; exit 1; fi
export IMG=radiance-hy4:up213c CORPUS=$H/calib/xylo/xylo.jsonl MAXLEN=1024
log "window start"

# 1. bf16 reference
BREC=
for b in 24576 22528 16384; do
    rm -rf "$W/kld-xylo-bf16"
    log "bf16 reference: batch $b"
    if REF=$W/kld-xylo-bf16 BATCH=$b SEQS=128 $S/kld.sh record $W/hy41-bf16.rad xylo-bf16-b$b >> "$W/xylo-window.log" 2>&1 \
       && [ -s "$W/kld-xylo-bf16/kld.json" ]; then BREC=$b; break; fi
    log "bf16 reference at batch $b failed: $(grep -E '^E ' $W/kld-xylo-bf16-b$b.log | head -2 | tr '\n' ' ')"
done
[ -n "$BREC" ] || { log "no bf16 reference; stopping"; docker start radiance-hy4flash; exit 1; }
log "bf16 reference recorded at batch $BREC"
run_score() { # MODEL TAG [BATCH SEQS REF]
    REF=${5:-$W/kld-xylo-bf16} BATCH=${3:-$BREC} SEQS=${4:-128} $S/kld.sh score "$1" "$2" >> "$W/xylo-window.log" 2>&1
    log "score $2: exit $?"
}

# 2. u4d5, determinism, noise floor
run_score $U xylo-u4d5
run_score $U xylo-u4d5-again
rm -rf "$W/kld-xylo-u4d5ref"
REF=$W/kld-xylo-u4d5ref BATCH=$BREC SEQS=128 $S/kld.sh record $U xylo-u4d5ref >> "$W/xylo-window.log" 2>&1
log "u4d5 self-reference: exit $?"
run_score $U xylo-noise 4096 8 "$W/kld-xylo-u4d5ref"

# 3. the int8-trunk quant
avail=$(df --output=avail -B1G "$NV" | tail -1 | tr -d ' ')
T8OK=0
if [ "$avail" -lt 150 ]; then log "only ${avail} GiB free on the NVMe: t8 not converted"
else
    NV=$NV $S/final_quant.sh radiance-hy4:hy41 $H/recipes/$T8N.recipe $T8N >> "$W/xylo-window.log" 2>&1
    rc=$?; log "t8 conversion: exit $rc"
    [ $rc -eq 0 ] && [ -s "$T8" ] && T8OK=1
fi
if [ $T8OK = 1 ]; then
    run_score $T8 xylo-t8
    # 4. speed: production's config on the t8 file, the host pool raised until KV holds the floor
    for pool in 50176 51200 52224; do
        Y=$B/t8-pool$pool.yaml
        sed -e "s|/models/hy41-flash-iqr-v4-u4d5.rad|/models/$T8N.rad|" \
            -e "s|^    host-pool-mib: [0-9]*|    host-pool-mib: $pool|" "$PROD" > "$Y"
        $S/speed_env.sh rb-t8-p$pool radiance-hy4:up213c "$Y" 1300 >> "$W/xylo-window.log" 2>&1
        kv=$(grep -E "rb-t8-p$pool: ready" $B/ab.log | tail -1 | grep -oE '[0-9]+ tokens' | grep -oE '[0-9]+')
        log "t8 at host-pool-mib $pool: KV ${kv:-?} tokens a card"
        [ -n "$kv" ] && [ "$kv" -ge $FLOOR ] && break
    done
fi

# summary
{
  echo "== KL against bf16 (reference at batch $BREC; Xylolabs layout)"
  args="u4d5=$W/kld-xylo-u4d5.json u4d5-again=$W/kld-xylo-u4d5-again.json"
  [ $T8OK = 1 ] && args="$args t8=$W/kld-xylo-t8.json"
  python3 -I $S/xylo_summary.py $W/kld-xylo-bf16 $args
  echo "== noise floor: u4d5 against itself, batch 4096 x 8 against $BREC x 128"
  python3 -I $S/xylo_summary.py $W/kld-xylo-u4d5ref noise=$W/kld-xylo-noise.json | sed -n '2,3p'
  echo "== speed (tok/s): 1 stream x2, 4, 8 | 5 agents, 5 agents + cold 40K, cold 40K first token"
  for a in rb-base $(ls -d $B/rb-t8-p* 2>/dev/null | xargs -n1 basename); do
      d=$(grep -E 'stream\(s\)' $B/$a/decode.txt 2>/dev/null | grep -oE '= [0-9.]+ tok/s' | awk '{printf "%s ", $2}')
      c=$(grep -oE 'cold 40K prompt under load: [0-9]+ tokens, [0-9.]+ s' $B/$a/pressure.txt 2>/dev/null | awk '{print $(NF-1)" s"}')
      kv=$(grep -E "$a: ready" $B/ab.log | tail -1 | grep -oE '[0-9]+ tokens')
      echo "$a | $d | cold $c | KV $kv"
  done
} > "$W/xylo-summary.txt" 2>&1
log "summary written"

# 5. production back, the t8 file off the NVMe
docker start radiance-hy4flash > /dev/null
until curl -sf -m 5 http://127.0.0.1:5001/health > /dev/null; do sleep 10; done
log "production healthy again"
[ $T8OK = 1 ] && { $S/move_rad.sh "$NV" /mnt/data/models/rad "$T8N.rad" >> "$W/xylo-window.log" 2>&1; log "t8 move: exit $?"; }
log "window done"
