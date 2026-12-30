#!/usr/bin/env python3
"""Paired comparison of two quants scored against the same bf16 reference (kld.sh score), per text
type, with document-level statistics.

Both runs must have scored the same reference rows (same corpus, same reference directory), and,
for the comparison to measure the quants rather than the batching, at the same
max-num-batched-tokens / max-num-seqs: the script reads each score's kld.sh yaml and refuses a
mismatch (--allow-batch-mismatch for an A/A noise-floor run, which differs on purpose).

For each source and for all sources at equal weight:
  KL         pooled mean of per-position KL(bf16 || run) for BASE and CAND
  change     CAND / BASE - 1, with a 95 % paired bootstrap interval (10,000 draws of whole
             documents, the same documents for both runs; equal-weight row: drawn within each
             source)
  wilcoxon   two-sided p of the signed-rank test on per-document mean KL differences
  top-1      agreement with bf16's argmax, and its paired change in points (bootstrap interval)
  p99        99th percentile of per-position KL
  ppl x      the run's perplexity over bf16's on the scored tokens
  verdict    better / worse when the interval excludes zero, else "not resolved"

  usage:
    eval2_paired.py BASE CAND                         eval2 shards in /mnt/data/hf/work:
                                                      ref kld-eval2-bf16-s{i}/, runs
                                                      kld-eval2-{BASE,CAND}-s{i}.json
    eval2_paired.py --shard REF BASE.json CAND.json [--shard ...]    any reference / score files
  options: --allow-batch-mismatch   --boot N   --seed S
"""
import argparse
import json
import math
import os
import re

import numpy as np

W = "/mnt/data/hf/work"


def load(ref_dir, score_json):
    ref = json.load(open(os.path.join(ref_dir, "kld.json")))
    rows = np.fromfile(score_json + ".rows", dtype="<f4").reshape(-1, 4)
    if rows.shape[0] != ref["rows"]:
        raise SystemExit(f"{score_json}: {rows.shape[0]} rows, reference {ref_dir} has {ref['rows']}")
    sj = json.load(open(score_json))
    if os.path.realpath(sj.get("ref_dir", ref_dir)) != os.path.realpath(ref_dir):
        raise SystemExit(f"{score_json} was scored against {sj.get('ref_dir')}, not {ref_dir}")
    docs = []
    for d in ref["docs"]:
        n = d["tokens"] - 1 - d["score_from"]
        r = rows[d["row0"]:d["row0"] + n]
        docs.append((d["source"], r))
    return docs, sj.get("model", "?")


def batching(score_json):
    y = score_json[:-len(".json")] + ".yaml" if score_json.endswith(".json") else None
    if not y or not os.path.exists(y):
        return None
    t = open(y).read()
    g = lambda k: (re.search(rf"^\s*{k}:\s*(\S+)", t, re.M) or [None, None])[1]
    return g("max-num-batched-tokens"), g("max-num-seqs")


def wilcoxon(d):
    d = d[d != 0]
    n = len(d)
    if n < 10:
        return float("nan")
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    sa = a[order]
    i = 0
    tie = 0.0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    w = ranks[d > 0].sum()
    mu = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tie / 48)
    z = (w - mu) / sd if sd > 0 else 0.0
    return math.erfc(abs(z) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--shard", nargs=3, action="append", metavar=("REF", "BASE", "CAND"))
    ap.add_argument("--allow-batch-mismatch", action="store_true")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    shards = a.shard or []
    if a.names:
        base, cand = a.names
        i = 1
        while os.path.isdir(f"{W}/kld-eval2-bf16-s{i}"):
            b, c = f"{W}/kld-eval2-{base}-s{i}.json", f"{W}/kld-eval2-{cand}-s{i}.json"
            if os.path.exists(b + ".rows") and os.path.exists(c + ".rows"):
                shards.append((f"{W}/kld-eval2-bf16-s{i}", b, c))
            else:
                print(f"shard {i}: no {'base' if not os.path.exists(b + '.rows') else 'cand'} "
                      f"score yet; left out")
            i += 1
    if not shards:
        raise SystemExit("no shard has both scores")

    B, C, src = [], [], []
    for ref, b, c in shards:
        bb, cb = batching(b), batching(c)
        if bb != cb and not a.allow_batch_mismatch:
            raise SystemExit(f"{b} ran at batching {bb}, {c} at {cb}: the difference would include "
                             f"the batching noise floor (--allow-batch-mismatch for an A/A run)")
        db, mb = load(ref, b)
        dc, mc = load(ref, c)
        for (s1, r1), (s2, r2) in zip(db, dc):
            B.append(r1)
            C.append(r2)
            src.append(s1)
    src = np.array(src)
    print(f"{len(shards)} shard(s), {len(src)} documents, {sum(len(r) for r in B)} scored positions")
    print(f"BASE {shards[0][1]}\nCAND {shards[0][2]}\n")

    def sums(R):   # per document: KL sum, positions, top-1 sum, NLL(run) sum, NLL(ref) sum
        return np.array([[r[:, 0].sum(dtype=np.float64), len(r), r[:, 3].sum(), r[:, 1].sum(),
                          r[:, 2].sum()] for r in R])

    SB, SC = sums(B), sums(C)
    rng = np.random.default_rng(a.seed)
    hdr = (f"{'source':13s} {'docs':>4s} {'pos':>6s} {'KL base':>8s} {'KL cand':>8s} "
           f"{'change':>7s} {'95% interval':>17s} {'wilcoxon':>8s} {'top-1 b/c':>13s} "
           f"{'Δtop-1 pp (95%)':>19s} {'p99 b/c':>15s} {'ppl x b/c':>15s}  verdict")
    print(hdr)
    print("-" * len(hdr))
    sources = sorted(set(src))
    per_src_draws = {}
    for s in sources + ["ALL (equal weight)"]:
        if s.startswith("ALL"):
            # equal weight: mean of per-source pooled KL, bootstrap within each source
            kb = np.mean([SB[src == x, 0].sum() / SB[src == x, 1].sum() for x in sources])
            kc = np.mean([SC[src == x, 0].sum() / SC[src == x, 1].sum() for x in sources])
            db = np.mean([per_src_draws[x][0] for x in sources], axis=0)
            dc = np.mean([per_src_draws[x][1] for x in sources], axis=0)
            t1b = np.mean([SB[src == x, 2].sum() / SB[src == x, 1].sum() for x in sources])
            t1c = np.mean([SC[src == x, 2].sum() / SC[src == x, 1].sum() for x in sources])
            dt = np.mean([per_src_draws[x][2] for x in sources], axis=0)
            idx = np.ones(len(src), bool)
            nd = len(src)
            pw = float("nan")
        else:
            idx = src == s
            nd = int(idx.sum())
            sb, sc = SB[idx], SC[idx]
            cnt = rng.multinomial(nd, np.full(nd, 1 / nd), size=a.boot).astype(np.float64)
            db = (cnt @ sb[:, 0]) / (cnt @ sb[:, 1])
            dc = (cnt @ sc[:, 0]) / (cnt @ sc[:, 1])
            dt = (cnt @ sc[:, 2] - cnt @ sb[:, 2]) / (cnt @ sb[:, 1])
            per_src_draws[s] = (db, dc, dt)
            kb, kc = sb[:, 0].sum() / sb[:, 1].sum(), sc[:, 0].sum() / sc[:, 1].sum()
            t1b, t1c = sb[:, 2].sum() / sb[:, 1].sum(), sc[:, 2].sum() / sc[:, 1].sum()
            pw = wilcoxon(sc[:, 0] / sc[:, 1] - sb[:, 0] / sb[:, 1])
        ratio = dc / db - 1
        lo, hi = np.quantile(ratio, [0.025, 0.975])
        tlo, thi = np.quantile(dt, [0.025, 0.975]) * 100
        pos_b = np.concatenate([B[i][:, 0] for i in np.flatnonzero(idx)])
        pos_c = np.concatenate([C[i][:, 0] for i in np.flatnonzero(idx)])
        nll_b = np.concatenate([B[i][:, 1] for i in np.flatnonzero(idx)])
        nll_c = np.concatenate([C[i][:, 1] for i in np.flatnonzero(idx)])
        nll_p = np.concatenate([B[i][:, 2] for i in np.flatnonzero(idx)])
        pxb, pxc = math.exp(nll_b.mean() - nll_p.mean()), math.exp(nll_c.mean() - nll_p.mean())
        same = all(np.array_equal(B[i], C[i]) for i in np.flatnonzero(idx))
        verdict = "identical" if same else "better" if hi < 0 else "worse" if lo > 0 else "not resolved"
        print(f"{s[:13]:13s} {nd:4d} {len(pos_b):6d} {kb:8.4f} {kc:8.4f} {100 * (kc / kb - 1):+6.1f}% "
              f"{100 * lo:+7.1f}..{100 * hi:+6.1f}% {(f'{pw:8.3f}' if pw == pw else '       -')} {100 * t1b:6.2f}/{100 * t1c:6.2f} "
              f"{100 * (t1c - t1b):+6.2f} ({tlo:+5.2f}..{thi:+5.2f}) "
              f"{np.quantile(pos_b, .99):7.4f}/{np.quantile(pos_c, .99):7.4f} "
              f"{pxb:7.4f}/{pxc:7.4f}  {verdict}")
    print("\nchange < 0 and top-1 > 0 favour CAND. The interval is over documents; positions within a "
          "document are not independent, so no per-token interval is shown.")


if __name__ == "__main__":
    main()
