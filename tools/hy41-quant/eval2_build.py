#!/usr/bin/env python3
"""Eval set v2 for Hy4.1-flash quant comparisons (the audit's protocol: many short documents per
text type, disjoint from every calibration corpus, rendered through the release's chat template).

Two phases:
  eval2_build.py neutral        -> calib/eval2/neutral.jsonl, own_prompts.json
      Public text written by other models or people, so no quant under test wrote it:
        chat          UltraChat-200k test_sft (calibration used train_sft)        120 docs
        code          Magicoder-Evol-Instruct-110K (calibration used OSS-Instruct) 100 docs
        tools         Hermes function calling, glaive_func_calling subset
                      (calibration used func_calling)                              80 docs
        multilingual  Aya train split, non-English, <= 6 a language                                  80 docs
        reasoning     OpenThoughts-114k rows not in any calibration corpus,
                      thinking on, the reasoning truncated                         80 docs
      own_prompts.json: 160 prompts for the own-answer set (the 32 earlier questions plus Dolly-15k
      instructions without context), answered later by eval2_gen_own.py.
  eval2_build.py assemble       -> calib/eval2/shard{1..N}.jsonl, manifest.json
      Adds the own answers (calib/eval2/own_answers.json) and splits everything into shards of at
      most SHARD_TOKENS tokens (two reference batches of 24,576), each with every source mixed in,
      so each shard is one ~2 h bf16 recording and a partial run still covers every text type.

Each document is the conversation up to and including one assistant reply; the last
min(reply tokens, 256) tokens are scored (score_tail). Token counts use the release tokenizer as
radiance encodes a rendered template (control tokens parsed, nothing prepended). A document whose
user text appears in calib.jsonl, heldout.jsonl, ext.jsonl or the old xylo/val32k sets is dropped.

  usage: /mnt/data/hf/venv/bin/python -I eval2_build.py neutral|assemble
"""
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

H = Path("/mnt/data/hf")
OUT = H / "calib/eval2"
TPL = H / "tencent-Hy4.1-flash/chat_template.jinja"
API = "https://datasets-server.huggingface.co/rows"
SCORE = 256              # scored tokens per document at most
CAP = 512                # tokens per document at most (tools: 1024)
SHARD_TOKENS = 2 * 24576 - 256    # two reference batches: a shard is ~1.9 h of bf16 recording
SEED = 20261228

tok = Tokenizer.from_file(str(H / "tencent-Hy4.1-flash/tokenizer.json"))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split,
                                    offset=offset, length=length))
    err = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:  # rate limits, timeouts
            err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{dataset} @{offset}: {err}")


def make_env():
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii)
    return env.from_string(TPL.read_text())


TEMPLATE = make_env()


def render(msgs, tools, effort, gen):
    return TEMPLATE.render(messages=msgs, tools=tools, add_generation_prompt=gen,
                           reasoning_effort=effort)


def make_doc(msgs, tools, effort, source, cap=CAP):
    """The conversation ending in its last assistant reply, as one scored document, or None.
    A single-turn reply too long for `cap` is cut at a token boundary."""
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    head = render(msgs[:-1], tools, effort, True)
    full = render(msgs, tools, effort, False)
    if not full.startswith(head):
        return None
    n_head = len(enc(head))
    if n_head > cap - 32:
        return None
    reply_ids = enc(full[len(head):])
    if n_head + len(reply_ids) > cap:
        reply_ids = reply_ids[:cap - n_head]
        text = head + tok.decode(reply_ids, skip_special_tokens=False)
    else:
        text = full
    n = len(enc(text))
    n_reply = n - n_head
    if n_reply < 16:
        return None
    return {"prompt": text, "source": source, "score_tail": min(n_reply, SCORE), "tokens": n}


# --- converters: dataset row -> (messages, tools, effort) or None ------------------------------

def ultrachat(row):
    m = [x for x in row["messages"] if x["role"] in ("user", "assistant")]
    if len(m) < 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
        return None
    return [{"role": "user", "content": m[0]["content"]},
            {"role": "assistant", "content": m[1]["content"]}], None, "no_think"


def evol(row):
    return [{"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["response"]}], None, "no_think"


def hermes(row):
    """The conversation up to its first assistant turn that makes a tool call, else its first
    assistant turn: the scored reply is the model choosing and writing a call."""
    try:
        tools = json.loads(row["tools"]) if row.get("tools") else None
    except json.JSONDecodeError:
        return None
    if not tools:
        return None
    msgs, n = [], 0
    for c in row["conversations"]:
        f, v = c["from"], c["value"]
        if f == "system":
            msgs.append({"role": "system", "content": "You are a helpful assistant that can call "
                         "functions to complete the user's request."})
        elif f == "human":
            msgs.append({"role": "user", "content": v})
        elif f == "gpt":
            calls, text = [], v
            while "<tool_call>" in text and "</tool_call>" in text:
                a, rest = text.split("<tool_call>", 1)
                body, text = rest.split("</tool_call>", 1)
                try:
                    j = json.loads(body.strip().replace("'", '"'))
                    args = j.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not isinstance(args, dict):
                        return None
                    calls.append({"id": f"call_{n}", "type": "function",
                                  "function": {"name": j["name"], "arguments": args}})
                    n += 1
                except (json.JSONDecodeError, KeyError):
                    return None
                text = a + text
            m = {"role": "assistant", "content": text.strip()}
            if calls:
                m["tool_calls"] = calls
            msgs.append(m)
            if calls:
                break
        elif f == "tool":
            msgs.append({"role": "tool", "content": v.replace("<tool_response>", "")
                         .replace("</tool_response>", "").strip(),
                         "tool_call_id": f"call_{max(n - 1, 0)}"})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    return (msgs, tools, "no_think") if len(msgs) >= 2 else None


def aya(row):
    if row.get("language_code") in ("eng", None):
        return None
    if len(row["targets"]) < 80:      # one-word answers score almost nothing
        return None
    return [{"role": "user", "content": row["inputs"]},
            {"role": "assistant", "content": row["targets"]}], None, "no_think"


def openthoughts(row):
    c = row["conversations"]
    if len(c) < 2 or "<|end_of_thought|>" not in c[1]["value"]:
        return None
    think = c[1]["value"].split("<|end_of_thought|>")[0].replace("<|begin_of_thought|>", "").strip()
    # The reply is the reasoning only, cut by make_doc at CAP: what is scored is thinking text.
    return [{"role": "user", "content": c[0]["value"]},
            {"role": "assistant", "content": "", "reasoning_content": think[:6000]}], None, "high"


# name, dataset, config, split, rows, converter, page, docs, cap
MIX = [
    ("chat", "HuggingFaceH4/ultrachat_200k", "default", "test_sft", 23110, ultrachat, 50, 120, CAP),
    ("code", "ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train", 111183, evol, 50, 100, CAP),
    ("tools", "NousResearch/hermes-function-calling-v1", "glaive_func_calling", "train", 5209, hermes,
     50, 80, 1024),
    ("multilingual", "CohereLabs/aya_dataset", "default", "train", 202362, aya, 100, 80, CAP),
    ("reasoning", "open-thoughts/OpenThoughts-114k", "default", "train", 113957, openthoughts, 20, 80,
     CAP),
]


def seen_text():
    """Every calibration and earlier validation text, to keep the eval set disjoint."""
    parts = []
    for p in ["calib/corpus/calib.jsonl", "calib/corpus/heldout.jsonl", "calib/corpus/ext.jsonl",
              "calib/corpus/kld64k.jsonl", "calib/val/val32k.jsonl", "calib/xylo/xylo.jsonl"]:
        f = H / p
        if f.exists():
            parts += [json.loads(l)["prompt"] for l in open(f, encoding="utf-8")]
    return "\n".join(parts)


def user_snippet(msgs):
    for m in msgs:
        if m["role"] == "user" and len(m["content"]) >= 40:
            s = m["content"].strip()
            return s[len(s) // 2 - 20:len(s) // 2 + 60] if len(s) > 200 else s[:80]
    return None


def neutral():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = seen_text()
    rng = random.Random(SEED)
    docs, stats = [], {}
    for name, ds, cfg, split, total, conv, page, want, cap in MIX:
        offsets = list(range(0, max(total - page, 1), page))
        rng.shuffle(offsets)
        got = dropped = overlap = 0
        langs = {}
        while got < want and offsets:
            for row in rows(ds, cfg, split, offsets.pop(), page):
                r = conv(row)
                if not r:
                    dropped += 1
                    continue
                msgs, tools, effort = r
                snip = user_snippet(msgs)
                if snip and snip in seen:
                    overlap += 1
                    continue
                if name == "multilingual":   # at most 6 documents a language
                    lc = row["language_code"]
                    if langs.get(lc, 0) >= 6:
                        continue
                    langs[lc] = langs.get(lc, 0) + 1
                try:
                    d = make_doc(msgs, tools, effort, name, cap)
                except Exception as e:
                    print(f"  {name}: skipped a row: {e}", file=sys.stderr)
                    d = None
                if not d:
                    dropped += 1
                    continue
                docs.append(d)
                got += 1
                if got >= want:
                    break
        stats[name] = (got, dropped, overlap)
        n_tok = sum(d["tokens"] for d in docs if d["source"] == name)
        n_sc = sum(d["score_tail"] for d in docs if d["source"] == name)
        extra = f", {len(langs)} languages" if langs else ""
        print(f"{name:12s} {got:4d} docs {n_tok:7d} tokens {n_sc:6d} scored; "
              f"{dropped} unusable, {overlap} already in a calibration set{extra}", flush=True)
    with open(OUT / "neutral.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # own-answer prompts: the 32 earlier questions, then Dolly instructions without context
    sys.path.insert(0, str(H / "calib/val"))
    old = [x["q"] for x in json.load(open(H / "calib/val/answers.json"))]
    prompts = list(old)
    cats = ("open_qa", "brainstorming", "creative_writing", "general_qa", "classification")
    offsets = list(range(0, 15011 - 100, 100))
    rng.shuffle(offsets)
    while len(prompts) < 160 and offsets:
        for row in rows("databricks/databricks-dolly-15k", "default", "train", offsets.pop(), 100):
            q = row["instruction"].strip()
            if row["context"].strip() or row["category"] not in cats or len(q) < 25 or q in seen:
                continue
            prompts.append(q)
            if len(prompts) >= 160:
                break
    json.dump(prompts, open(OUT / "own_prompts.json", "w"), ensure_ascii=False, indent=1)
    print(f"own prompts: {len(prompts)} ({len(old)} earlier questions + {len(prompts) - len(old)} Dolly)")


def assemble():
    docs = [json.loads(l) for l in open(OUT / "neutral.jsonl", encoding="utf-8")]
    own = json.load(open(OUT / "own_answers.json", encoding="utf-8"))
    cut = 0
    for qa in own:
        if qa.get("finish") == "length":
            cut += 1
        d = make_doc([{"role": "user", "content": qa["q"]},
                      {"role": "assistant", "content": qa["a"]}], None, "no_think", "own_answers")
        if d:
            docs.append(d)
    print(f"own answers: {sum(d['source'] == 'own_answers' for d in docs)} documents "
          f"({cut} answers stopped at max_tokens; their tail is still the model's own text)")
    # round-robin the sources into shards so every shard holds every text type
    rng = random.Random(SEED)
    by = {}
    for d in docs:
        by.setdefault(d["source"], []).append(d)
    for v in by.values():
        rng.shuffle(v)
    order = []
    while any(by.values()):
        for k in sorted(by):
            if by[k]:
                order.append(by[k].pop())
    total = sum(d["tokens"] for d in order)
    # Shards of at most SHARD_TOKENS, as many as the total fills (a batch left part-empty costs as
    # much as a full one); each document goes to the shard with the most room, in the interleaved
    # order, so every shard holds every source. Documents with no room left are dropped.
    n_sh = max(1, round(total / SHARD_TOKENS))
    shards, room, dropped = [[] for _ in range(n_sh)], [SHARD_TOKENS] * n_sh, {}
    for d in order:
        j = max(range(n_sh), key=lambda k: room[k])
        if room[j] < d["tokens"]:
            dropped[d["source"]] = dropped.get(d["source"], 0) + 1
            continue
        shards[j].append(d)
        room[j] -= d["tokens"]
    if dropped:
        print(f"dropped for room: {dropped}")
    order = [d for sh in shards for d in sh]
    total = sum(d["tokens"] for d in order)
    man = {"created": time.strftime("%FT%TZ", time.gmtime()), "shards": []}
    for i, sh in enumerate(shards, 1):
        p = OUT / f"shard{i}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for d in sh:
                f.write(json.dumps({"prompt": d["prompt"], "source": d["source"],
                                    "score_tail": d["score_tail"]}, ensure_ascii=False) + "\n")
        n_tok = sum(d["tokens"] for d in sh)
        src = {}
        for d in sh:
            src[d["source"]] = src.get(d["source"], 0) + 1
        man["shards"].append({"file": str(p), "docs": len(sh), "tokens": n_tok,
                              "scored": sum(d["score_tail"] for d in sh), "sources": src})
        print(f"shard{i}: {len(sh)} docs, {n_tok} tokens, "
              f"{sum(d['score_tail'] for d in sh)} scored, {src}")
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)
    print(f"{len(order)} documents, {total} tokens in {n_sh} shards "
          f"(~{total / 24576 * 52 / 60:.1f} h of bf16 reference at ~52 min a 24,576-token batch)")


if __name__ == "__main__":
    {"neutral": neutral, "assemble": assemble}[sys.argv[1]]()
