# E-01a output parity: greedy completions of fixed prompts, saved as JSON, so two server arms (K = 0
# and K = 1, or K = 0 twice) can be compared byte for byte.
#   python3 -I parity.py run OUT.json [--concurrent N]   # against the server on :5001
#   python3 -I parity.py diff A.json B.json
# "run" sends the prompts one at a time (the sequential set), then N at once (the concurrent set,
# where batch composition can differ between runs; compare K = 0 against K = 0 to see that floor).
import json, sys, threading, urllib.request

BASE = "http://127.0.0.1:5001"
PROMPTS = [
    "Explain how a bloom filter works and when it gives false positives.",
    "Write a Python function that merges overlapping intervals, with a short explanation.",
    "Summarise the causes of the First World War in five bullet points.",
    "What is the difference between TCP congestion control algorithms Reno and CUBIC?",
    "Describe the life cycle of a star like the Sun, from formation to its end.",
    "Give a step-by-step derivation of the quadratic formula.",
    "Write a short story, about 200 words, about a lighthouse keeper who finds a message in a bottle.",
    "List the trade-offs between B-trees and LSM-trees for a storage engine.",
]
MAX_TOKENS = 192


def one(prompt, effort="none"):
    body = {"model": "tj-gpt-flash", "max_tokens": MAX_TOKENS, "temperature": 0, "top_k": 1, "seed": 7,
            "reasoning_effort": effort, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "tokens": d["usage"]["completion_tokens"]}


def run(out, conc):
    res = {"sequential": [], "concurrent": [None] * conc}
    for p in PROMPTS:
        res["sequential"].append(one(p))
    # one thinking request too: a longer decode through the drafter's deeper passes
    res["sequential"].append(one(PROMPTS[0], effort="high"))

    def worker(i):
        res["concurrent"][i] = one(PROMPTS[i % len(PROMPTS)])
    th = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
    [t.start() for t in th]
    [t.join() for t in th]
    json.dump(res, open(out, "w"), indent=1)
    print(f"wrote {out}: {len(res['sequential'])} sequential, {conc} concurrent")


def diff(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    for k in ("sequential", "concurrent"):
        same = sum(1 for x, y in zip(A[k], B[k]) if x == y)
        print(f"{k}: {same} of {len(A[k])} byte-identical")
        for i, (x, y) in enumerate(zip(A[k], B[k])):
            if x != y:
                s, t = x["reasoning"] + x["content"], y["reasoning"] + y["content"]
                j = next((j for j in range(min(len(s), len(t))) if s[j] != t[j]), min(len(s), len(t)))
                print(f"  [{i}] differs at char {j} of {len(s)}/{len(t)}: ...{s[max(0, j-40):j+40]!r}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        conc = int(sys.argv[sys.argv.index("--concurrent") + 1]) if "--concurrent" in sys.argv else 5
        run(sys.argv[2], conc)
    else:
        diff(sys.argv[2], sys.argv[3])
