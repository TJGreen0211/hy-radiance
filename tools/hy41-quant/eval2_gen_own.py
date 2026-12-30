#!/usr/bin/env python3
"""Own-answer set for eval v2: greedy, thinking-off answers to calib/eval2/own_prompts.json from a
served Hy4.1 container.

Run it against the int8-trunk file (hy41-flash-iqr-v4-u4d5-t8.rad), the closest to bf16 of the
containers here (WikiText KL 0.0293, own answers 0.0133): bf16 itself cannot decode at a usable
speed from the 8 TB drive. The text is then written by a model that is not the incumbent u4d5 or
any later candidate. t8 shares u4d5's expert codes, so the set still leans slightly toward u4d5;
decisions should rest on the neutral sources first (eval2_paired.py reports them separately).

  usage: python3 -I eval2_gen_own.py URL MODEL      (e.g. http://127.0.0.1:5002 tj-gpt-flash)
"""
import concurrent.futures as cf
import json
import sys
import urllib.request

D = "/mnt/data/hf/calib/eval2"
url, model = sys.argv[1].rstrip("/"), sys.argv[2]
prompts = json.load(open(f"{D}/own_prompts.json"))


def ask(q):
    body = {"model": model, "max_tokens": 320, "temperature": 0, "reasoning_effort": "no_think",
            "messages": [{"role": "user", "content": q}]}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    c = d["choices"][0]
    return {"q": q, "a": c["message"]["content"], "finish": c["finish_reason"],
            "tokens": d.get("usage", {}).get("completion_tokens")}


with cf.ThreadPoolExecutor(16) as ex:
    out = list(ex.map(ask, prompts))
bad = [o for o in out if not o["a"] or "<think" in o["a"]]
if bad:
    sys.exit(f"{len(bad)} answers empty or carrying think tags; not written")
json.dump({"model": model, "answers": out}, open(f"{D}/own_answers.full.json", "w"),
          ensure_ascii=False, indent=1)
json.dump(out, open(f"{D}/own_answers.json", "w"), ensure_ascii=False, indent=1)
print(f"{len(out)} answers, {sum(o['tokens'] or 0 for o in out)} tokens, "
      f"{sum(o['finish'] == 'length' for o in out)} stopped at max_tokens")
