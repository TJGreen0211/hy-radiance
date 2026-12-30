# Multi-agent memory pressure on Hy4-flash: N sessions of ~100K tokens live at once.
# Phase 1 prefills each session (max_tokens 1). Phase 2 decodes all N at once from cached
# contexts. Phase 3 decodes all N again with a cold 40K prompt arriving mid-way.
# /stats is polled throughout; expert counters are per card.
#   python3 -I agents_pressure.py DIR [N] [quick|cold3]   # quick: phases 1-2 only; cold3: 1, then 3 x 3
import json, sys, time, uuid, threading, urllib.request

S = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
BASE = "http://127.0.0.1:5002"
text = json.load(open(f"{S}/prompt40k.json"))["messages"][0]["content"]
CTX = (text * 3)[:380000]          # ~100K tokens
ASK = "\n\nNow write a long, detailed essay on the history of the printing press and its effects on Europe."


def get_stats():
    with urllib.request.urlopen(BASE + "/stats", timeout=30) as r:
        d = json.load(r)
    e = d.get("experts") or {"layer_routed":[1],"layer_missed":[0],"tiers":[{"units":0},{"units":0}]}
    return dict(t=time.time(), steps=d.get("steps",0), pf=d.get("steps_prefill",0), running=d.get("running"),
                kv=d.get("kv_util",0), kv_used=d.get("kv_tokens_used",0), routed=sum(e.get("layer_routed",[1])),
                missed=sum(e.get("layer_missed",[0])), vram=e["tiers"][0]["units"],
                pinned=e["tiers"][1]["units"], staged=e.get("staged_bytes", 0))


def chat(msgs, n, out, key):
    body = {"model": "tj-gpt-flash", "max_tokens": n, "ignore_eos": n > 1, "reasoning_effort": "none",
            "messages": msgs}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    out[key] = (d["usage"], time.time() - t)


samples, stop = [], threading.Event()


def poll():
    while not stop.is_set():
        try:
            samples.append(get_stats())
        except Exception:
            pass
        time.sleep(0.5)


sessions = [[{"role": "user", "content": f"[agent {i} {uuid.uuid4()}]\n" + CTX + ASK}] for i in range(N)]
threading.Thread(target=poll, daemon=True).start()

print(f"phase 1: prefill {N} sessions one after another", flush=True)
res = {}
for i, m in enumerate(sessions):
    chat(m, 1, res, i)
    u, w = res[i]
    print(f"  agent {i}: {u['prompt_tokens']} tokens, {w:.1f} s", flush=True)


def window(a, b, label):
    steps = b["steps"] - a["steps"]
    pf = b["pf"] - a["pf"]
    missed = b["missed"] - a["missed"]
    routed = b["routed"] - a["routed"]
    dt = b["t"] - a["t"]
    if steps <= 0 or routed <= 0:
        return
    print(f"  {label}: {steps} steps ({pf} with prefill) in {dt:.1f} s = {dt/max(steps,1)*1000:.1f} ms a step; "
          f"hit {100*(1-missed/max(routed,1)):.2f}%, {missed/max(steps,1):.1f} host reads a step a card; "
          f"vram units {b['vram']} pinned {b['pinned']}; kv {100*b['kv']:.0f}% ({b['kv_used']:,} tokens); "
          f"staged {(b['staged']-a['staged'])/2**30:.2f} GiB", flush=True)


def decode_phase(label, n, cold=None):
    print(label, flush=True)
    out = {}
    s0 = len(samples)
    th = [threading.Thread(target=chat, args=(m, n, out, i)) for i, m in enumerate(sessions)]
    t0 = time.time()
    [x.start() for x in th]
    if cold:
        time.sleep(cold)
        ct = threading.Thread(target=chat, args=(
            [{"role": "user", "content": f"[cold {uuid.uuid4()}]\n" + text}], 1, out, "cold"))
        ct.start()
        th.append(ct)
    [x.join() for x in th]
    wall = time.time() - t0
    toks = sum(out[i][0]["completion_tokens"] for i in range(N))
    print(f"  {N} agents: {toks} tokens in {wall:.1f} s = {toks/wall:.1f} tok/s aggregate, "
          f"{toks/wall/N:.1f} a stream", flush=True)
    for i in range(N):
        u = out[i][0]
        print(f"    agent {i}: prompt {u['prompt_tokens']} gen {u['completion_tokens']} in {out[i][1]:.1f} s", flush=True)
    if cold:
        print(f"    cold 40K prompt under load: {out['cold'][0]['prompt_tokens']} tokens, {out['cold'][1]:.1f} s to first token", flush=True)
    sm = samples[s0:]
    # pure decode windows: all N running, no prefill step inside
    full = [x for x in sm if x["running"] >= N]
    best = None
    for i in range(len(full)):
        for j in range(len(full) - 1, i, -1):
            if full[j]["pf"] == full[i]["pf"] and full[j]["t"] - full[i]["t"] > 2:
                best = (full[i], full[j])
                break
        if best:
            break
    if best:
        window(*best, "pure decode, all agents live")
    if cold:
        pfw = [x for x in sm if x["running"] > N]
        if len(pfw) > 1:
            window(pfw[0], pfw[-1], "while the cold prompt prefills")
    window(sm[0], sm[-1], "whole phase")


MODE = sys.argv[3] if len(sys.argv) > 3 else ""
# `cold3` (third argument): no phase 2, and phase 3 three times: three samples of prefill under load.
if MODE == "cold3":
    for r in range(3):
        decode_phase(f"phase 3 ({r + 1}/3): {N} agents decode 768 tokens each; a cold 40K prompt arrives after 4 s", 768, cold=4)
else:
    decode_phase(f"phase 2: {N} agents decode 384 tokens each from their ~100K contexts", 384)
# `quick` (third argument): phase 3 only measures prefill under load, which a decode change leaves alone.
if MODE == "":
    decode_phase(f"phase 3: {N} agents decode 768 tokens each; a cold 40K prompt arrives after 4 s", 768, cold=4)
stop.set()
