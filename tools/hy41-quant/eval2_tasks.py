#!/usr/bin/env python3
"""Paired task checks for quant comparisons: the same items, greedy and thinking off, against a
served model; then which items flipped between two runs (McNemar).

Suites (items cached in calib/eval2/tasks/ on first use):
  gsm8k    GSM8K test, 1,319 problems; the last \\boxed{} (else the last number) against the answer
  math500  MATH-500, 500 problems; the last \\boxed{} against the answer after light normalisation
  tools    300 Hermes glaive function-calling turns not in the KL eval set or any calibration set:
           the model gets the tools and the conversation up to the reference's first call; correct
           when its first call names the same function with every required argument present and
           its arguments equal the reference's (string-normalised); also reports valid-call rate

  run:      eval2_tasks.py run URL MODEL SUITE OUT.jsonl [--workers 32] [--max-tokens 2048]
  compare:  eval2_tasks.py compare A.jsonl B.jsonl [C.jsonl ...]   (B, C... each against A)

A run twice on the same model gives the A/A flip floor (batching changes greedy decoding too);
a candidate's flips should be judged against it. Completion length is reported, since a quant that
answers correctly but at much greater length is a regression for a thinking model.
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

D = "/mnt/data/hf/calib/eval2/tasks"
API = "https://datasets-server.huggingface.co/rows"


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split,
                                    offset=offset, length=length))
    err = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{dataset} @{offset}: {err}")


def items(suite):
    os.makedirs(D, exist_ok=True)
    p = f"{D}/{suite}.json"
    if os.path.exists(p):
        return json.load(open(p))
    out = []
    if suite == "gsm8k":
        for off in range(0, 1319, 100):
            for r in rows("openai/gsm8k", "main", "test", off, 100):
                out.append({"id": f"gsm8k-{len(out)}", "q": r["question"],
                            "gold": r["answer"].split("####")[-1].strip().replace(",", "")})
    elif suite == "math500":
        for off in range(0, 500, 100):
            for r in rows("HuggingFaceH4/MATH-500", "default", "test", off, 100):
                out.append({"id": r["unique_id"], "q": r["problem"], "gold": r["answer"],
                            "level": r["level"], "subject": r["subject"]})
    elif suite == "tools":
        seen = "\n".join(json.loads(l)["prompt"] for f in
                         ["/mnt/data/hf/calib/eval2/neutral.jsonl",
                          "/mnt/data/hf/calib/corpus/calib.jsonl",
                          "/mnt/data/hf/calib/corpus/heldout.jsonl",
                          "/mnt/data/hf/calib/corpus/ext.jsonl"] if os.path.exists(f)
                         for l in open(f, encoding="utf-8"))
        rng = random.Random(20261229)
        offs = list(range(0, 5209 - 50, 50))
        rng.shuffle(offs)
        while len(out) < 300 and offs:
            for r in rows("NousResearch/hermes-function-calling-v1", "glaive_func_calling", "train",
                          offs.pop(), 50):
                it = tool_item(r)
                if it and it["msgs"][-1]["content"][:80] not in seen:
                    it["id"] = f"tools-{len(out)}"
                    out.append(it)
                    if len(out) >= 300:
                        break
    json.dump(out, open(p, "w"), ensure_ascii=False, indent=1)
    return out


def tool_item(r):
    try:
        tools = json.loads(r["tools"])
    except (json.JSONDecodeError, TypeError):
        return None
    if not tools:
        return None
    msgs = [{"role": "system", "content": "You are a helpful assistant that can call functions to "
             "complete the user's request."}]
    for c in r["conversations"]:
        if c["from"] == "human":
            msgs.append({"role": "user", "content": c["value"]})
        elif c["from"] == "gpt":
            m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", c["value"], re.S)
            if not m:
                msgs.append({"role": "assistant", "content": c["value"]})
                continue
            try:
                j = json.loads(m.group(1).replace("'", '"'))
                args = j.get("arguments", {})
                args = json.loads(args) if isinstance(args, str) else args
            except (json.JSONDecodeError, AttributeError):
                return None
            fn = next((t["function"] for t in tools if t["function"]["name"] == j.get("name")), None)
            if fn is None or msgs[-1]["role"] != "user":
                return None
            return {"msgs": msgs, "tools": tools, "gold": {"name": j["name"], "arguments": args},
                    "required": fn.get("parameters", {}).get("required", [])}
        elif c["from"] == "tool":
            return None   # a tool turn before any call: not a first-call item
    return None


def ask(url, model, it, suite, max_tokens):
    if suite == "tools":
        body = {"messages": it["msgs"], "tools": it["tools"]}
    else:
        body = {"messages": [{"role": "user", "content":
                              it["q"] + "\n\nPut your final answer in \\boxed{}."}]}
    body.update({"model": model, "max_tokens": max_tokens, "temperature": 0,
                 "reasoning_effort": "no_think"})
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=3600))
            break
        except Exception as e:
            if attempt == 2:
                return {"id": it["id"], "error": str(e)}
            time.sleep(10)
    c = d["choices"][0]
    m = c["message"]
    rec = {"id": it["id"], "finish": c["finish_reason"],
           "tokens": d.get("usage", {}).get("completion_tokens")}
    if suite == "tools":
        calls = m.get("tool_calls") or []
        rec["call"] = None
        if calls:
            f = calls[0].get("function", {})
            try:
                args = f.get("arguments")
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = None
            rec["call"] = {"name": f.get("name"), "arguments": args}
        rec["answer"] = json.dumps(rec["call"], sort_keys=True)
        rec["correct"] = tool_correct(rec["call"], it)
        rec["valid"] = bool(rec["call"] and isinstance(rec["call"]["arguments"], dict))
        rec["name_ok"] = bool(rec["valid"] and rec["call"]["name"] == it["gold"]["name"] and
                              all(k in rec["call"]["arguments"] for k in it["required"]))
    else:
        txt = m.get("content") or ""
        rec["answer"] = extract(txt, suite)
        rec["correct"] = same(rec["answer"], it["gold"], suite)
    return rec


def norm_val(v):
    if isinstance(v, (int, float)):
        return f"{float(v):g}"
    if isinstance(v, str):
        try:
            return f"{float(v):g}"
        except ValueError:
            return v.strip().lower()
    if isinstance(v, list):
        return [norm_val(x) for x in v]
    if isinstance(v, dict):
        return {k: norm_val(x) for k, x in v.items()}
    return v


def tool_correct(call, it):
    if not call or call["name"] != it["gold"]["name"] or not isinstance(call["arguments"], dict):
        return False
    if any(k not in call["arguments"] for k in it["required"]):
        return False
    return norm_val(call["arguments"]) == norm_val(it["gold"]["arguments"])


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(s):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k]
        k += 1
    return None


def norm_math(a):
    if a is None:
        return None
    a = a.strip()
    for x in ["\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", "$", "\\displaystyle"]:
        a = a.replace(x, "")
    a = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", a)
    a = a.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    a = re.sub(r"\s+", "", a).rstrip(".")
    if a.startswith("x=") or a.startswith("y="):
        a = a[2:]
    return a


def extract(txt, suite):
    b = last_boxed(txt)
    if suite == "gsm8k":
        s = b if b is not None else txt
        nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
        return nums[-1].replace(",", "").rstrip(".") if nums else None
    return norm_math(b)


def same(ans, gold, suite):
    if ans is None:
        return False
    if suite == "gsm8k":
        try:
            return abs(float(ans) - float(gold)) < 1e-6
        except ValueError:
            return False
    g = norm_math(gold)
    if ans == g:
        return True
    try:
        return abs(float(ans) - float(g)) < 1e-6
    except ValueError:
        return False


def run(a):
    its = items(a.suite)
    if a.limit:
        its = its[:a.limit]
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(lambda it: ask(a.url.rstrip("/"), a.model, it, a.suite, a.max_tokens), its))
    with open(a.out, "w") as f:
        f.write(json.dumps({"suite": a.suite, "url": a.url, "model": a.model,
                            "started": time.strftime("%FT%TZ", time.gmtime(t0)),
                            "seconds": round(time.time() - t0)}) + "\n")
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    err = sum("error" in r for r in out)
    ok = sum(bool(r.get("correct")) for r in out)
    print(f"{a.suite}: {ok}/{len(out)} correct ({100 * ok / len(out):.2f}%), {err} errors, "
          f"{sum(r.get('finish') == 'length' for r in out)} cut at max_tokens, "
          f"{time.time() - t0:.0f} s -> {a.out}")
    return 1 if err else 0


def binom_two_sided(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(files):
    def load(p):
        lines = open(p).read().splitlines()
        return json.loads(lines[0]), {r["id"]: r for r in map(json.loads, lines[1:])}

    ha, A = load(files[0])
    print(f"A = {files[0]}  ({ha['suite']}, {ha['model']})")
    for f in files[1:]:
        hb, Bm = load(f)
        if hb["suite"] != ha["suite"]:
            raise SystemExit(f"{f} is {hb['suite']}, A is {ha['suite']}")
        ids = [i for i in A if i in Bm and "error" not in A[i] and "error" not in Bm[i]]
        n = len(ids)
        ca = sum(bool(A[i]["correct"]) for i in ids)
        cb = sum(bool(Bm[i]["correct"]) for i in ids)
        b = sum(bool(A[i]["correct"]) and not Bm[i]["correct"] for i in ids)   # A right, B wrong
        c = sum(not A[i]["correct"] and bool(Bm[i]["correct"]) for i in ids)   # A wrong, B right
        changed = sum(A[i].get("answer") != Bm[i].get("answer") for i in ids)
        ta = [A[i]["tokens"] for i in ids if A[i].get("tokens")]
        tb = [Bm[i]["tokens"] for i in ids if Bm[i].get("tokens")]
        print(f"\nB = {f}")
        print(f"  items {n}: A {100 * ca / n:.2f}%  B {100 * cb / n:.2f}%  (B - A {100 * (cb - ca) / n:+.2f} pp)")
        print(f"  flips: {b} right->wrong, {c} wrong->right ({100 * (b + c) / n:.2f}% of items); "
              f"McNemar exact p = {binom_two_sided(b, c):.3f}")
        print(f"  answer changed on {changed} items ({100 * changed / n:.2f}%)")
        if ha["suite"] == "tools":
            va = sum(bool(A[i].get("valid")) for i in ids)
            vb = sum(bool(Bm[i].get("valid")) for i in ids)
            print(f"  valid calls: A {100 * va / n:.2f}%  B {100 * vb / n:.2f}%")
            na = sum(bool(A[i].get("name_ok")) for i in ids)
            nb = sum(bool(Bm[i].get("name_ok")) for i in ids)
            b2 = sum(bool(A[i].get("name_ok")) and not Bm[i].get("name_ok") for i in ids)
            c2 = sum(not A[i].get("name_ok") and bool(Bm[i].get("name_ok")) for i in ids)
            print(f"  right function, required arguments present: A {100 * na / n:.2f}%  "
                  f"B {100 * nb / n:.2f}%  flips {b2}/{c2}, McNemar p = {binom_two_sided(b2, c2):.3f}")
        if ta and tb:
            print(f"  completion tokens: A mean {sum(ta) / len(ta):.0f}, B mean {sum(tb) / len(tb):.0f} "
                  f"({100 * (sum(tb) / len(tb)) / (sum(ta) / len(ta)) - 100:+.1f}%)")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        return compare(sys.argv[2:])
    if len(sys.argv) > 2 and sys.argv[1] == "items":      # fetch and cache a suite's items
        its = items(sys.argv[2])
        print(f"{sys.argv[2]}: {len(its)} items in {D}/{sys.argv[2]}.json")
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run"])
    ap.add_argument("url")
    ap.add_argument("model")
    ap.add_argument("suite", choices=["gsm8k", "math500", "tools"])
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke test)")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
