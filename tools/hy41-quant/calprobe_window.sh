#!/bin/bash
# Calibration-on-u4d5 window: build dfly21 HEAD, run the calibration tests and the
# Gram kernel's GPU self-test, then record one layer group (28-34) from u4d5 over the corpus the
# boot model's Grams used (calib.jsonl), and compare old and new Grams. NEEDS PRODUCTION STOPPED;
# restarts it on exit however the script ends.
set -u
H=/mnt/data/hf; W=$H/work; TREE=/home/tj/Documents/llama/rad-dfly21
NV=/home/tj/Documents/llama/models/rad
MODEL=$NV/hy41-flash-iqr-v4-u4d5.rad
CORPUS=$H/calib/corpus/calib.jsonl
OUT=$W/grams-probe
IMG=radiance-hy4:hy41cal
LOG=$W/calprobe.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then
    echo "production is running; stop it first"; exit 1
fi
restore() {
    docker rm -f hy41-calib >/dev/null 2>&1
    log "restarting production"
    docker start radiance-hy4flash >/dev/null
    for _i in $(seq 1 120); do
        [ "$(docker inspect -f '{{.State.Health.Status}}' radiance-hy4flash 2>/dev/null)" = healthy ] && { log "production healthy"; return; }
        sleep 10
    done
    log "production NOT healthy after 20 min: check it"
}
trap restore EXIT
log "calprobe start ($(git -C $TREE log --oneline -1))"

# 1. build (the same test exclusions as the hy41 image: failures there predate this change and
#    hyv4flash_calib_test needs numpy for one case, so it runs on its own below)
cd "$TREE"
docker/build.sh -t 'gfx1201;gfx1100' \
    -E '^(arch_test|bailing_hybrid_arch_test|flint_arch_test|hyv4flash_calib_test|hf_logits_to_kld_test|avx_check|plugin_test|dashboard_test|artifact_sums|engine_e2e_test|sched_test|trigger_test|tokenizer_perf_test|kbench_fixtures|r4d_emu_mla_sink)$' \
    > $W/build-calprobe.log 2>&1
rc=$?; log "build: exit $rc ($(tail -1 $W/build-calprobe.log | cut -c1-120))"
[ $rc = 0 ] || exit 1
docker tag radiance:latest $IMG && log "tagged $IMG ($(docker image inspect -f '{{.Id}}' $IMG | cut -c1-19))"
docker/build.sh -t 'gfx1201;gfx1100' --target build > $W/build-calprobe-stage.log 2>&1
rc=$?; log "build stage image: exit $rc"
[ $rc = 0 ] || exit 1

# 2. host tests: the calibration test binary case by case, and arch_test (covers other models'
#    MoeFP8 calibration; its failures predate this change, so the case names are what count)
for t in hyv4flash_calib_test hyv4flash_arch_test arch_test; do
    docker run --rm radiance-build sh -c "b=\$(find /build -name $t -type f -perm -u+x | head -1); echo bin \$b; \$b" \
        > $W/calprobe-$t.log 2>&1
    log "$t: exit $? -- $(grep -cE '^\s*ok ' $W/calprobe-$t.log) ok, failing: $(grep -E 'FAIL|failed' $W/calprobe-$t.log | grep -vE '^\s*ok ' | head -6 | tr '\n' ' ' | cut -c1-400)"
done
# 3. the Gram kernel on a card, E4M3 and int8
docker run --rm --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
    --security-opt seccomp=unconfined radiance-build sh -c \
    'b=$(find /build -name r4d_selftest -type f -perm -u+x | head -1); p=$(find /build -path "*kernels/libr4d.so" | head -1); echo "$b $p"; $b $p --case gram_accum' \
    > $W/calprobe-selftest.log 2>&1
log "selftest gram_accum: exit $? -- $(grep -E '^\s*(ok|FAIL)' $W/calprobe-selftest.log | tr '\n' ' ' | cut -c1-400)"

# 4. the probe: layers 28-34 from u4d5 over calib.jsonl
rm -rf "$OUT"; mkdir -p "$OUT"
ok=0
for pool in 46080 51200 57344; do
    cat > $W/calprobe.yaml <<EOF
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
    calib-dir: $OUT
    calib-layers: "28:35"
EOF
    log "probe: starting (host-pool-mib $pool)"
    docker run --rm --init --name hy41-calib --network host --user 1000:1000 \
        --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
        --security-opt seccomp=unconfined --ulimit memlock=-1 \
        -v "$H:$H" -v "$NV:$NV" --entrypoint /opt/radiance/bin/radiance "$IMG" \
        --config $W/calprobe.yaml > $W/calprobe-run.log 2>&1
    rc=$?
    log "probe: exit $rc; $(grep -E 'calibration:.*wrote' $W/calprobe-run.log | tail -1 | cut -c1-200)"
    if [ $rc -eq 0 ] && grep -q "wrote .* Hessian" $W/calprobe-run.log; then ok=1; break; fi
    grep -q 'startup stopped: out of memory' $W/calprobe-run.log || break
done
[ $ok = 1 ] || { log "probe failed: $(grep -E '^E |radiance: ' $W/calprobe-run.log | head -4 | tr '\n' ' ' | cut -c1-500)"; exit 1; }

# 5. old (boot model) against new (u4d5), scale-invariant
nice -n 10 $H/venv/bin/python -I $H/scripts/gram_compare.py $W/grams $OUT 28 35 > $W/calprobe-compare.txt 2>&1
log "compare: exit $? -- $(tail -1 $W/calprobe-compare.txt)"
log "calprobe done"
