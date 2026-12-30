#!/usr/bin/env python3
"""Build Hy4.1-flash calibration and held-out corpora from public datasets.

Writes JSONL lines {"prompt": <chat-template-rendered text>, "source": <mix name>} for
radiance's --calib-corpus / --kld-corpus. The mix follows the production traffic (agents with
tools, code, chat, long reasoning). Rows come from the HF datasets-server rows API (JSON, so no
pyarrow is needed). Calibration and held-out rows are disjoint (different offsets).

usage: build_corpus.py TEMPLATE.jinja OUT_DIR

build_corpus_ext.py (Dec 28): replays the same offsets (same seed) to skip what calib and heldout
took, then a third pass "ext" of the same per-source targets from fresh offsets; ext docs whose
text is already in calib/heldout are dropped. Writes OUT_DIR/ext.jsonl and OUT_DIR/calib2.jsonl
(= the existing calib.jsonl + ext.jsonl). usage: build_corpus_ext.py TEMPLATE.jinja OUT_DIR
"""
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import jinja2

API = "https://datasets-server.huggingface.co/rows"
CHARS_PER_TOKEN = 3.4          # rough, for budgeting only
MAX_DOC_CHARS = 110_000        # ~32K tokens: fits a 64K calibration context with room


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split,
                                    offset=offset, length=length))
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:  # rate limits, timeouts
            time.sleep(5 * (attempt + 1))
            err = e
    raise RuntimeError(f"{dataset} @{offset}: {err}")


def make_env(template_path):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii)
    return env.from_string(Path(template_path).read_text())


# --- converters: dataset row -> (messages, tools) or None --------------------------------

def swe_agent(row):
    t = row["trajectory"]
    msgs, size = [], 0
    for x in t:
        role = {"system": "system", "user": "user", "ai": "assistant"}.get(x["role"])
        text = x.get("system_prompt") if x["role"] == "system" else x.get("text")
        if not role or not text:
            continue
        if size + len(text) > MAX_DOC_CHARS and len(msgs) >= 3:
            break
        msgs.append({"role": role, "content": text})
        size += len(text)
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    return (msgs, None) if len(msgs) >= 3 else None


def hermes(row):
    try:
        tools = json.loads(row["tools"]) if row.get("tools") else None
    except json.JSONDecodeError:
        tools = None
    msgs, n = [], 0
    for c in row["conversations"]:
        f, v = c["from"], c["value"]
        if f == "system":
            msgs.append({"role": "system", "content": "You are a helpful assistant that can call "
                         "functions to complete the user's request."} if tools else
                        {"role": "system", "content": v})
        elif f == "human":
            msgs.append({"role": "user", "content": v})
        elif f == "gpt":
            calls, text = [], v
            while "<tool_call>" in text and "</tool_call>" in text:
                a, rest = text.split("<tool_call>", 1)
                body, text = rest.split("</tool_call>", 1)
                try:
                    j = json.loads(body.strip())
                    args = j.get("arguments", {})
                    if isinstance(args, str):   # the template iterates the arguments as a dict
                        args = json.loads(args)
                    if not isinstance(args, dict):
                        return None
                    calls.append({"id": f"call_{n}", "type": "function", "function": {
                        "name": j["name"], "arguments": args}})
                    n += 1
                except (json.JSONDecodeError, KeyError):
                    return None
                text = a + text
            m = {"role": "assistant", "content": text.strip()}
            if calls:
                m["tool_calls"] = calls
            msgs.append(m)
        elif f == "tool":
            body = v.replace("<tool_response>", "").replace("</tool_response>", "").strip()
            for part in [p for p in body.split("\n\n") if p.strip()] or [body]:
                msgs.append({"role": "tool", "content": part.strip(),
                             "tool_call_id": f"call_{max(n - 1, 0)}"})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    return (msgs, tools) if len(msgs) >= 2 else None


def magicoder(row):
    return ([{"role": "user", "content": row["problem"]},
             {"role": "assistant", "content": row["solution"]}], None)


def ultrachat(row):
    msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]
            if m["role"] in ("user", "assistant")]
    return (msgs, None) if len(msgs) >= 2 else None


def openthoughts(row):
    c = row["conversations"]
    if len(c) < 2:
        return None
    v = c[1]["value"]
    think, ans = "", v
    if "<|end_of_thought|>" in v:
        think = v.split("<|end_of_thought|>")[0].replace("<|begin_of_thought|>", "").strip()
        ans = v.split("<|end_of_thought|>", 1)[1]
    ans = ans.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
    if len(think) + len(ans) > MAX_DOC_CHARS:
        return None
    return ([{"role": "user", "content": c[0]["value"]},
             {"role": "assistant", "content": ans, "reasoning_content": think}], None)


# name, dataset, config, split, rows available, converter, page size, target tokens (calib, held-out)
MIX = [
    ("agent",     "nebius/SWE-agent-trajectories", "default", "train", 80036, swe_agent, 5, 520_000, 60_000),
    ("tools",     "NousResearch/hermes-function-calling-v1", "func_calling", "train", 1893, hermes, 50, 300_000, 30_000),
    ("code",      "ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", 75197, magicoder, 100, 220_000, 25_000),
    ("chat",      "HuggingFaceH4/ultrachat_200k", "default", "train_sft", 207865, ultrachat, 100, 220_000, 25_000),
    ("reasoning", "open-thoughts/OpenThoughts-114k", "default", "train", 113957, openthoughts, 20, 240_000, 25_000),
]


def main():
    tpl, out = make_env(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261224)
    seen = set()
    for k in ("calib", "heldout"):
        for line in open(out / f"{k}.jsonl"):
            seen.add(hash(json.loads(line)["prompt"]))
    files = {"calib": open("/dev/null", "w"), "heldout": open("/dev/null", "w"),
             "ext": open(out / "ext.jsonl", "w")}
    dup = 0
    stats = {}
    for name, ds, cfg, split, total, conv, page, t_cal, t_held in MIX:
        offsets = list(range(0, total - page, page))
        rng.shuffle(offsets)
        for kind, target in (("calib", t_cal), ("heldout", t_held), ("ext", t_cal)):
            got = docs = 0
            while got < target and offsets:
                for row in rows(ds, cfg, split, offsets.pop(), page):
                    r = conv(row)
                    if not r:
                        continue
                    msgs, tools = r
                    try:
                        text = tpl.render(messages=msgs, tools=tools, add_generation_prompt=False,
                                          reasoning_effort="high")
                    except Exception as e:
                        print(f"  {name}: skipped a row: {e}", file=sys.stderr)
                        continue
                    if len(text) > MAX_DOC_CHARS * 1.2:
                        continue
                    if kind == "ext" and hash(text) in seen:
                        dup += 1
                        continue
                    files[kind].write(json.dumps({"prompt": text, "source": name},
                                                 ensure_ascii=False) + "\n")
                    got += len(text) / CHARS_PER_TOKEN
                    docs += 1
                    if got >= target:
                        break
            stats[(name, kind)] = (docs, int(got))
            print(f"{name:10s} {kind:8s} {docs:5d} docs ~{int(got):8d} tokens", flush=True)
    for f in files.values():
        f.close()
    for kind in ("calib", "heldout", "ext"):
        print(kind, "total ~", sum(v[1] for (n, k), v in stats.items() if k == kind), "tokens")
    print("ext docs dropped as already in calib/heldout:", dup)
    with open(out / "calib2.jsonl", "w") as f:
        for k in ("calib", "ext"):
            f.write(open(out / f"{k}.jsonl").read())


if __name__ == "__main__":
    main()
