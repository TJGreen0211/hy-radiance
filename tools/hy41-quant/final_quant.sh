#!/bin/bash
# The Hy4.1-flash container: GPTQ with the chosen recipe against the fitted Grams (work/grams),
# the DFly2.1 drafter included (needs an image built from the dfly21 branch). Trellis GPTQ runs
# on the cards (bit-identical to the host's), so production must be stopped.
#   usage: final_quant.sh IMAGE RECIPE NAME     -> $NV/NAME.rad
set -u
IMG=${1:?usage: final_quant.sh IMAGE RECIPE NAME}; RECIPE=${2:?recipe}; NAME=${3:?name}
H=/mnt/data/hf
W=$H/work
NV=${NV:-/home/tj/Documents/llama/models/rad}
REL=$H/tencent-Hy4.1-flash
OUT=$NV/$NAME.rad
LOG=$W/final_$NAME.log
GPUS=${GPUS:-0,1,2}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$W/final.log"; }
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then
    log "production is running; stop it first"; exit 1
fi
[ -e "$OUT" ] && { log "$OUT exists; not overwriting"; exit 1; }
log "$NAME: start ($RECIPE, cards $GPUS)"
docker run --rm --name hy41-final --user 1000:1000 --cpus 11 --memory 60g --memory-swap 60g \
    -e OMP_NUM_THREADS=11 --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
    --security-opt seccomp=unconfined -v "$H:$H" -v "$NV:$NV" \
    --entrypoint /opt/radiance/bin/rad-convert "$IMG" \
    "$REL" --add "$W/engram-tables.safetensors" --recipe "$RECIPE" --max-spec 7 --gpus "$GPUS" \
    --report 40 -o "$OUT" > "$LOG" 2>&1
rc=$?
log "$NAME: exit $rc; $(grep -E '^I wrote ' "$LOG" | tail -1)"
# A weight whose Gram is missing is only warned about and rounded to nearest: count them.
nocal=$(grep -c 'libquant: no calibration for' "$LOG")
pooled=$(grep -c 'calibration rows, fewer than' "$LOG")
log "$NAME: $nocal weight(s) with no calibration (rounded to nearest), $pooled expert(s) on the pooled Gram"
[ "$nocal" -eq 0 ] || { log "$NAME: NOT READY: see 'no calibration for' in $LOG"; exit 3; }
exit $rc
