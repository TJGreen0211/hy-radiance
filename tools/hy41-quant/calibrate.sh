#!/bin/bash
# Hy4.1-flash calibration: record GPTQ Grams from the boot container over the public corpus.
# NEEDS PRODUCTION STOPPED (it uses both R9700s). Six runs over the same corpus, 7 layers each, so
# the host holds ~20 GB of Grams at a time (ARCHITECTURES.md "Calibrating Hy4-flash"). Resumable: a
# window whose log says it wrote its Hessians is skipped. Then calib_st2gram.py turns the trunk's
# safetensors into the RADGRAM2 files the recipe's calib= reads.
# Then the same six windows over the held-out text (heldout.jsonl, never fitted to) into
# grams-heldout, which rad-convert --score-calib reads to compare recipes out of sample.
#   usage: calibrate.sh
set -u
H=/mnt/data/hf
NV=/home/tj/Documents/llama/models/hy41-work
BOOT=$NV/hy41-w4nl64-boot.rad
CORPUS=$H/calib/corpus/calib.jsonl
HELDOUT=$H/calib/corpus/heldout.jsonl
GRAMS=$H/work/grams
GRAMS_HO=$H/work/grams-heldout
TREE=/home/tj/Documents/llama/rad-dfly21
IMG=${IMG:-radiance:latest}
LOG=$H/work/calibrate.log
mkdir -p "$GRAMS" "$GRAMS_HO"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

[ -s "$BOOT" ] || { log "no boot container at $BOOT"; exit 1; }
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then
    log "production (radiance-hy4flash) is running; stop it first"; exit 1
fi

windows=(0:7 7:14 14:21 21:28 28:35 35:42)

# run_windows CORPUS DIR TAG: the six windows over CORPUS into DIR (logs calib-TAG-<window>.log),
# then the RADGRAM2 conversion of DIR.
run_windows() {
    local corpus=$1 dir=$2 tag=$3 w wl rc
    for w in "${windows[@]}"; do
        wl=$H/work/calib-$tag-${w/:/-}.log
        if grep -q "wrote .* Hessian" "$wl" 2>/dev/null; then
            log "$tag window $w done before, skipped"; continue
        fi
        cat > "$H/work/calib.yaml" <<EOF
server:
  kernels: libr4d,libavx
models:
  hy41-boot:
    model: $BOOT
    tp: 2
    max-num-seqs: 4
    max-model-len: 40960
    max-num-batched-tokens: 8192
    no-prefix-cache: true
    placement: expert_tiered
    host-pool-mib: 46080
    ngram-placement: disk
    calib-corpus: $corpus
    calib-dir: $dir
    calib-layers: "$w"
EOF
        log "$tag window $w: starting"
        docker run --rm --init --name hy41-calib --network host --user 1000:1000 \
            --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
            --security-opt seccomp=unconfined --ulimit memlock=-1 \
            -v "$H:$H" -v "$NV:$NV" --entrypoint /opt/radiance/bin/radiance "$IMG" \
            --config "$H/work/calib.yaml" > "$wl" 2>&1
        rc=$?
        log "$tag window $w: exit $rc; $(grep -E 'calibration:.*wrote' "$wl" | tail -1)"
        [ $rc -eq 0 ] || { log "stopping: see $wl"; exit $rc; }
    done
    "$H/venv/bin/python" -I "$TREE/tools/calib_st2gram.py" "$dir" >> "$LOG" 2>&1 \
        || { log "calib_st2gram failed for $dir"; exit 1; }
    log "$tag Grams ready in $dir ($(du -sh "$dir" | cut -f1))"
}

run_windows "$CORPUS" "$GRAMS" fit
run_windows "$HELDOUT" "$GRAMS_HO" heldout
