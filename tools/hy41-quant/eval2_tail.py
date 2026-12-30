import json, os, sys, numpy as np
W = "/mnt/data/hf/work"
def load(i, name):
    ref = json.load(open(f"{W}/kld-eval2-bf16-s{i}/kld.json"))
    rows = np.fromfile(f"{W}/kld-eval2-{name}-s{i}.json.rows", dtype="<f4").reshape(-1, 4)
    out = []
    for d in ref["docs"]:
        n = d["tokens"] - 1 - d["score_from"]
        out.append((d["source"], rows[d["row0"]:d["row0"] + n]))
    return out
docs = {"u4d5": [], "r2": []}
for i in range(1, 6):
    for k in docs: docs[k] += load(i, k)
srcs = sorted(set(s for s, _ in docs["u4d5"]))
rng = np.random.default_rng(0)
TH = [0.1, 0.5, 1.0]
def stats(R):
    k = np.concatenate([r[:, 0] for r in R]); t = np.concatenate([r[:, 3] for r in R])
    return k, t
def metric_vec(Rb, Rc):
    # per-doc counts for exceedances and top-1 misses, for a paired doc bootstrap
    rows = []
    for (b, c) in zip(Rb, Rc):
        rows.append([len(b)] + [(b[:, 0] > x).sum() for x in TH] + [(c[:, 0] > x).sum() for x in TH]
                    + [(b[:, 3] < 0.5).sum(), (c[:, 3] < 0.5).sum()])
    return np.array(rows, dtype=np.float64)
print(f"{'source':13s} {'pos':>6s} | {'p99 b/c':>15s} {'p99.9 b/c':>15s} {'max b/c':>13s} | " +
      " | ".join(f"KL>{x} b/c (chg, 95%)" for x in TH) + " | top-1 miss b/c")
for src in srcs + ["ALL"]:
    sel = [j for j, (s, _) in enumerate(docs["u4d5"]) if src == "ALL" or s == src]
    Rb = [docs["u4d5"][j][1] for j in sel]; Rc = [docs["r2"][j][1] for j in sel]
    kb, tb = stats(Rb); kc, tc = stats(Rc)
    M = metric_vec(Rb, Rc)
    cells = []
    for a, x in enumerate(TH):
        nb, nc = M[:, 1 + a].sum(), M[:, 4 + a].sum()
        bs = []
        for _ in range(2000):
            idx = rng.integers(0, len(M), len(M)); sb, sc = M[idx, 1 + a].sum(), M[idx, 4 + a].sum()
            if sb > 0: bs.append(sc / sb - 1)
        lo, hi = (np.percentile(bs, [2.5, 97.5]) * 100) if bs else (np.nan, np.nan)
        cells.append(f"{int(nb):5d}/{int(nc):5d} ({(nc/nb-1)*100 if nb else 0:+5.1f}%, {lo:+.0f}..{hi:+.0f})")
    print(f"{src:13s} {len(kb):6d} | {np.percentile(kb,99):.4f}/{np.percentile(kc,99):.4f} "
          f"{np.percentile(kb,99.9):.4f}/{np.percentile(kc,99.9):.4f} {kb.max():5.2f}/{kc.max():5.2f} | "
          + " | ".join(cells) + f" | {int(M[:,7].sum())}/{int(M[:,8].sum())}")
# worst documents: per-doc mean KL, the 5% worst docs under u4d5 and the 5% worst under r2
b = np.array([r[:, 0].mean() for _, r in docs["u4d5"]]); c = np.array([r[:, 0].mean() for _, r in docs["r2"]])
q = int(len(b) * 0.05)
wb = np.argsort(-b)[:q]; wc = np.argsort(-c)[:q]
print(f"\nworst 5% of documents ({q}): picked by u4d5: u4d5 {b[wb].mean():.4f} r2 {c[wb].mean():.4f};"
      f" picked by r2: u4d5 {b[wc].mean():.4f} r2 {c[wc].mean():.4f}")
print("worst-doc sources (by u4d5):", dict(zip(*np.unique([docs['u4d5'][j][0] for j in wb], return_counts=True))))
