# Summarises kld.sh scores on the Xylolabs-layout corpus (xylo_corpus.py): per source, the mean KL
# and top-1 agreement over the scored positions, with a 95 % interval from 10,000 bootstrap draws of
# whole documents (as Xylolabs draw questions), beside their published Q4_K_M figures.
#   usage: python -I xylo_summary.py REF_DIR NAME=SCORE.json [NAME=SCORE.json ...]
import json, random, struct, sys

ref = json.load(open(sys.argv[1] + "/kld.json"))
docs = ref["docs"]
XYLO = {"wikitext2": (0.0171, 95.13), "own_answers": (0.0095, 97.97)}   # Q4_K_M, BENCHMARKS.md

def per_doc(rows_path):
    raw = open(rows_path, "rb").read()
    n = len(raw) // 16
    vals = struct.unpack(f"<{n * 4}f", raw)
    out = []   # (source, sum KL, sum top1, n)
    for d in docs:
        r0, k = d["row0"], d["tokens"] - 1 - d["score_from"]
        kl = sum(vals[(r0 + i) * 4] for i in range(k))
        t1 = sum(vals[(r0 + i) * 4 + 3] for i in range(k))
        out.append((d["source"], kl, t1, k))
    return out

def boot(ds, B=10000, seed=0):
    rng = random.Random(seed)
    m = []
    for _ in range(B):
        s = [ds[rng.randrange(len(ds))] for _ in ds]
        m.append(sum(x[1] for x in s) / sum(x[3] for x in s))
    m.sort()
    return m[int(0.025 * B)], m[int(0.975 * B)]

print(f"{'run':24s} {'source':12s} {'docs':>4s} {'positions':>9s} {'KL mean':>8s} {'95% interval':>17s} {'top-1':>7s}")
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    pd = per_doc(path + ".rows")
    for src in ("wikitext2", "own_answers"):
        ds = [x for x in pd if x[0] == src]
        n = sum(x[3] for x in ds)
        kl, t1 = sum(x[1] for x in ds) / n, 100 * sum(x[2] for x in ds) / n
        lo, hi = boot(ds)
        print(f"{name:24s} {src:12s} {len(ds):4d} {n:9d} {kl:8.4f} {lo:8.4f}-{hi:8.4f} {t1:6.2f}%")
for src, (kl, t1) in XYLO.items():
    print(f"{'Xylolabs Q4_K_M (pub.)':24s} {src:12s} {'':>4s} {'':>9s} {kl:8.4f} {'':>17s} {t1:6.2f}%")
