#!/bin/bash
# Scores candidate expert recipes for Hy4.1-flash out of sample: rad-convert (built from the dfly21
# branch, which has --score-calib) quantises only the routed experts of a few sample layers, with
# the fitted Grams (work/grams) as every recipe's calib=, and reports each weight class's output
# error on the held-out Grams (work/grams-heldout). Nothing else is written; each candidate's
# scratch container is deleted after its run.
#   usage: score_recipes.sh IMAGE [candidate ...]      (default candidates: u4 down5 down6)
# The trellis GPTQ on the cards (GPUS, default 0,1,2): production must be stopped.
set -u
IMG=${1:?usage: score_recipes.sh IMAGE [candidate ...]}; shift
cands=("$@"); [ ${#cands[@]} -gt 0 ] || cands=(u4 down5 down6)
H=/mnt/data/hf
W=$H/work
S=$W/score
REL=$H/tencent-Hy4.1-flash
BASE=$H/recipes/hy41-flash-iqr-v4-u4.recipe
SAMPLE=(3 14 25 36)            # MoE layers scored (of 1..41)
LOG=$S/score.log
mkdir -p "$S"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
[ -d "$W/grams-heldout" ] || { log "no held-out Grams in $W/grams-heldout"; exit 1; }

recipe_of() {   # the candidate's recipe file
    case $1 in
        u4)    echo "$BASE" ;;
        down5) sed 's/table=w4nl /table=w5nl /' "$BASE" > "$S/down5.recipe"; echo "$S/down5.recipe" ;;
        down6) sed 's/table=w4nl /table=w6nl /' "$BASE" > "$S/down6.recipe"; echo "$S/down6.recipe" ;;
        *)     echo "$1" ;;  # a recipe file
    esac
}
conv() {   # rad-convert in a capped container with the cards
    docker run --rm --user 1000:1000 --cpus 11 --memory 40g --memory-swap 40g -e OMP_NUM_THREADS=11 \
        --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
        --security-opt seccomp=unconfined -v "$H:$H" --entrypoint /opt/radiance/bin/rad-convert "$IMG" \
        "$REL" --add "$W/engram-tables.safetensors" "$@"
}

for c in "${cands[@]}"; do
    r=$(recipe_of "$c"); n=$(basename "$c" .recipe)
    # every planned weight but the sample layers' routed experts is deferred
    conv --recipe "$r" -o "$S/$n.rad" --plan-only -v > "$S/$n.plan" 2>&1 || { log "$n: plan failed"; exit 1; }
    keep=$(printf '%s|' "${SAMPLE[@]}"); keep=${keep%|}
    defers=()
    while read -r w; do defers+=(--defer "$w"); done < <(
        grep -oE '^D rad_convert\.cpp:[0-9]+ +[^ ]+' "$S/$n.plan" | awk '{print $3}' |
        grep -vE "^blk\.($keep)\.ffn_(gate_up|down)_exps\." |
        awk -F. -v keep="$keep" '
            BEGIN { split(keep, k, "|"); for (i in k) s[k[i]] = 1 }
            $1 == "blk" && !($2 in s) { if (!seen[$2]++) print "blk." $2 ".*"; next }
            { print }')
    log "$n: scoring layers ${SAMPLE[*]} (${#defers[@]} defer args)"
    conv --recipe "$r" -o "$S/$n.rad" --gpus "${GPUS:-0,1,2}" --score-calib "$W/grams-heldout" --report 0 "${defers[@]}" \
        > "$S/$n.log" 2>&1
    rc=$?
    rm -f "$S/$n.rad"
    [ $rc -eq 0 ] || { log "$n: exit $rc, see $S/$n.log"; exit $rc; }
    log "$n: done"; sed -n '/held-out output error/,$p' "$S/$n.log" | tee -a "$LOG"
done
