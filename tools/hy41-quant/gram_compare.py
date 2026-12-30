#!/usr/bin/env python3
"""Compare two calibration runs' Grams layer by layer (the u4d5 probe against the boot model's).

    gram_compare.py OLD_DIR NEW_DIR LO HI

For each layer in [LO, HI): the experts' pooled gate_up and down Grams of both ranks and every
per-expert down Gram (RADGRAM2), and the trunk sites (safetensors, hessian_upper). Scale-invariant:
each H is divided by its trace first, so the int8 tap's unnormalised rotation (a constant factor)
does not count. Reports the cosine of the two matrices, the relative Frobenius difference after
normalising, the correlation of the diagonals, header fields (k, rows, domain), and for the
per-expert Grams the distribution over experts.

A correct tap from a slightly different model gives cosines near 1 (the inputs a layer sees move
only by the quantisation upstream); a wrong plane (stale, empty, the wrong codes) gives cosines far
from 1, a broken diagonal correlation, or rows / domain that do not match.
"""
import json
import os
import struct
import sys

import numpy as np


def radgram(path):
    with open(path, "rb") as f:
        h = f.read(32)
        if h[:8] != b"RADGRAM2":
            raise ValueError(path + ": not RADGRAM2")
        k, rank, rows, dom, _ = struct.unpack("<IIQII", h[8:32])
        a = np.fromfile(f, dtype=np.float32, count=k * k).reshape(k, k).astype(np.float64)
    return a, {"k": k, "rank": rank, "rows": rows, "domain": dom}


def st_upper(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr.get("__metadata__", {})
        t = hdr["hessian_upper"]
        b0, b1 = t["data_offsets"]
        f.seek(8 + n + b0)
        u = np.frombuffer(f.read(b1 - b0), dtype=np.float32).astype(np.float64)
    k = int(meta["k"])
    a = np.zeros((k, k))
    iu = np.triu_indices(k)
    a[iu] = u
    a = a + a.T - np.diag(np.diag(a))
    return a, {"k": k, "rows": int(meta.get("rows", 0)), "domain": int(meta.get("domain", 0))}


def compare(a, b):
    ta, tb = np.trace(a), np.trace(b)
    if not (ta > 0 and tb > 0) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    an, bn = a / ta, b / tb
    cos = float((an * bn).sum() / np.sqrt((an * an).sum() * (bn * bn).sum()))
    rel = float(np.linalg.norm(an - bn) / np.linalg.norm(an))
    dcor = float(np.corrcoef(np.diag(an), np.diag(bn))[0, 1])
    return cos, rel, dcor


def line(name, ma, mb, r):
    if r is None:
        return f"  {name:42s} BAD (non-finite or zero trace)  old {ma}  new {mb}"
    cos, rel, dcor = r
    rows = f"rows {ma['rows']}/{mb['rows']}"
    dom = "" if ma["domain"] == mb["domain"] else f"  DOMAIN {ma['domain']}!={mb['domain']}"
    return f"  {name:42s} cos {cos:.5f}  relF {rel:.4f}  diag r {dcor:.4f}  {rows}{dom}"


def main():
    old, new, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    worst = []
    for l in range(lo, hi):
        print(f"layer {l}")
        for stem in ("ffn_gate_up_exps", "ffn_down_exps"):
            for r in (0, 1):
                f = f"gram.r{r}.blk.{l}.{stem}.bin"
                po, pn = os.path.join(old, f), os.path.join(new, f)
                if not os.path.exists(pn):
                    print(f"  {f}: MISSING in new"); worst.append(0.0); continue
                a, ma = radgram(po); b, mb = radgram(pn)
                res = compare(a, b)
                print(line(f"pooled {stem} r{r}", ma, mb, res))
                worst.append(res[0] if res else 0.0)
        # per-expert down
        cs, rr, missing, bad = [], [], 0, 0
        pre = f".blk.{l}.ffn_down_exps."
        names = sorted(fn for fn in os.listdir(old)
                       if fn.startswith("gram.r") and pre in fn and fn[fn.index(pre) + len(pre):-4].isdigit())
        for f in names:
                po, pn = os.path.join(old, f), os.path.join(new, f)
                if not os.path.exists(pn):
                    missing += 1; continue
                a, ma = radgram(po); b, mb = radgram(pn)
                res = compare(a, b)
                if res is None:
                    bad += 1; continue
                cs.append(res[0])
                if ma["rows"]:
                    rr.append(mb["rows"] / ma["rows"])
        if cs:
            c = np.array(cs); q = np.percentile(c, [0, 1, 10, 50])
            rq = np.percentile(np.array(rr), [1, 50, 99]) if rr else [0, 0, 0]
            print(f"  per-expert down: {len(cs)} compared, {missing} missing, {bad} bad; cos min "
                  f"{q[0]:.4f} p1 {q[1]:.4f} p10 {q[2]:.4f} median {q[3]:.5f}; rows new/old p1 "
                  f"{rq[0]:.3f} median {rq[1]:.3f} p99 {rq[2]:.3f}")
        # trunk sites
        for fn in sorted(os.listdir(old)):
            if not (fn.startswith(f"blk.{l}.") and fn.endswith(".input.safetensors")):
                continue
            pn = os.path.join(new, fn)
            if not os.path.exists(pn):
                print(f"  {fn}: MISSING in new"); continue
            a, ma = st_upper(os.path.join(old, fn)); b, mb = st_upper(pn)
            res = compare(a, b)
            print(line("trunk " + fn[len(f"blk.{l}."):-len(".input.safetensors")], ma, mb, res))
            worst.append(res[0] if res else 0.0)
    print(f"lowest pooled / trunk cosine: {min(worst):.5f}" if worst else "nothing compared")


if __name__ == "__main__":
    main()
