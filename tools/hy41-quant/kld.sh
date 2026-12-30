#!/bin/bash
# Hy4.1-flash end-to-end quality: KL divergence of a quantised container against the bf16 one, on
# the 64K-token held-out sample (calib/corpus/kld64k.jsonl, never fitted to).
#   kld.sh record                 bf16 reference (work/hy41-bf16.rad, experts streamed from the
#                                 8 TB drive) -> work/kld-ref
#   kld.sh score MODEL.rad TAG    MODEL against work/kld-ref -> work/kld-TAG.json
# NEEDS PRODUCTION STOPPED (both R9700s). radiance:calibfix has the startup-crash fix (e7a4de65).
set -u
H=/mnt/data/hf
W=$H/work
NV=/home/tj/Documents/llama/models
IMG=${IMG:-radiance:calibfix}
CORPUS=${CORPUS:-$H/calib/corpus/kld64k.jsonl}
REF=${REF:-$W/kld-ref}
mode=${1:?usage: kld.sh record | score MODEL.rad TAG}
if docker ps --format '{{.Names}}' | grep -qx radiance-hy4flash; then
    echo "production (radiance-hy4flash) is running; stop it first"; exit 1
fi
case $mode in
    record)
        MODEL=${2:-$W/hy41-bf16.rad}; TAG=${3:-ref}
        [ -d "$REF" ] && [ -n "$(ls -A "$REF")" ] && { echo "$REF is not empty"; exit 1; }
        mkdir -p "$REF"
        extra="    kld-record: $REF
    kld-corpus: $CORPUS
    weights-disk-tier: true
    max-num-batched-tokens: ${BATCH:-16384}
    max-num-seqs: ${SEQS:-8}" ;;
    score)
        MODEL=${2:?model}; TAG=${3:?tag}
        extra="    kld-ref: $REF
    kld-out: $W/kld-$TAG.json
    weights-disk-tier: true
    max-num-batched-tokens: ${BATCH:-8192}
    max-num-seqs: ${SEQS:-8}" ;;
    *) echo "unknown mode $mode"; exit 1 ;;
esac
# SPAN=N: prefill-span N (one step carries N checkpoint intervals of 2048: longer prefill chunks).
[ -n "${SPAN:-}" ] && extra="$extra
    prefill-span: $SPAN"
# HELPER=1: the XTX computes its band of routed experts, as in production (RADIANCE_HELPER_HOST_KEEP
# from KEEP, default 1300).
helper_env=()
if [ "${HELPER:-0}" = 1 ]; then
    extra="$extra
    expert-helpers: [\"0000:13:00.0\"]"
    helper_env=(-e RADIANCE_HELPER_HOST_KEEP="${KEEP:-1300}" -e RADIANCE_HELPER_KEEPALIVE=0)
fi
Y=$W/kld-$TAG.yaml
cat > "$Y" <<EOF
server:
  kernels: libr4d,libavx
models:
  hy41-kld:
    model: $MODEL
    tp: 2
    max-model-len: ${MAXLEN:-16384}
    no-prefix-cache: true
    placement: expert_tiered
    host-pool-mib: ${POOL:-46080}
    ngram-placement: disk
$extra
EOF
echo "$(date -u +%FT%TZ) kld $mode $TAG: starting ($MODEL)"
docker run --rm --init --name hy41-kld --network host --user 1000:1000 \
    --device /dev/kfd --device /dev/dri --group-add 992 --group-add 44 \
    --security-opt seccomp=unconfined --ulimit memlock=-1 "${helper_env[@]}" \
    -v "$H:$H" -v "$NV:$NV" -v /mnt/data/models:/mnt/data/models --entrypoint /opt/radiance/bin/radiance "$IMG" \
    --config "$Y" > "$W/kld-$TAG.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) kld $mode $TAG: exit $rc"
grep -vE '^T ' "$W/kld-$TAG.log" | grep -iE 'kl|top-1|agree|^E ' | tail -12
exit $rc
