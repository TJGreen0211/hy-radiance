#!/bin/bash
# Moves one file (usage: move_rad.sh SRC_DIR DST_DIR FILE) to another drive beside production: direct I/O (no page
# cache), paused while GPU queue evictions rise; verified by checksum before the original goes.
set -u
S=${1:?src dir}; T=${2:?dst dir}; F=${3:?file}; [ -e "$T/$F" ] && { echo "$T/$F exists"; exit 1; }
ev(){ cat /sys/class/kfd/kfd/proc/*/stats_*/evicted_ms 2>/dev/null | awk '{s+=$1} END{print s+0}'; }
guard(){ # $1 = pid to watch
  local last=$(ev) now
  while kill -0 $1 2>/dev/null; do
    sleep 10; now=$(ev)
    if [ $now -gt $last ]; then echo "$(date -u +%T) evictions +$((now-last)) ms: pausing 60 s"; kill -STOP $1; sleep 60; kill -CONT $1; now=$(ev); fi
    last=$now
  done; }
echo "$(date -u +%T) copy start"
ionice -c3 nice -n 19 dd if=$S/$F of=$T/$F.part bs=64M iflag=direct oflag=direct status=none & p=$!; guard $p; wait $p || { echo "copy failed"; exit 1; }
echo "$(date -u +%T) copy done; checksums"
ionice -c3 nice -n 19 sh -c "dd if=$S/$F bs=64M iflag=direct status=none | sha256sum" > /tmp/radmv.src & p=$!; guard $p; wait $p
ionice -c3 nice -n 19 sh -c "dd if=$T/$F.part bs=64M iflag=direct status=none | sha256sum" > /tmp/radmv.dst & p=$!; guard $p; wait $p
cat /tmp/radmv.src /tmp/radmv.dst
a=$(cut -d' ' -f1 /tmp/radmv.src); b=$(cut -d' ' -f1 /tmp/radmv.dst)
if [ -n "$a" ] && [ "$a" = "$b" ] && [ "$(stat -c %s $S/$F)" = "$(stat -c %s $T/$F.part)" ]; then
  mv $T/$F.part $T/$F && rm -- "$S/$F" && echo "$(date -u +%T) MOVED"
else echo "$(date -u +%T) MISMATCH: original kept"; fi
