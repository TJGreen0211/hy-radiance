# Diff radiance's /stats expert counters across a decode-only load (short prompts, long outputs),
# at 1 and at 4 concurrent streams, to get the decode hit rate and the misses a step.
import json, sys, time, uuid, urllib.request, threading

BASE = "http://127.0.0.1:5002"


def stats():
    with urllib.request.urlopen(BASE + "/stats", timeout=30) as r:
        d = json.load(r)
    e = d.get("experts") or {"layer_routed":[1],"layer_missed":[0],"tiers":[{"units":0},{"units":0}]}
    return dict(routed=sum(e.get("layer_routed",[1])), missed=sum(e.get("layer_missed",[0])),
                staged=e.get("staged_bytes", 0), steps=d.get("steps", 0),
                steps_prefill=d.get("steps_prefill", 0), vram=e["tiers"][0]["units"],
                pinned=e["tiers"][1]["units"], running=d.get("running"))


def one(n):
    body = {"model": "tj-gpt-flash", "max_tokens": n, "ignore_eos": True, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"[{uuid.uuid4()}] Write a long, detailed essay on "
                          "the history of the printing press and its effects on Europe."}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["usage"]["completion_tokens"]


def run(streams, n):
    a = stats()
    out = []
    t = time.time()
    th = [threading.Thread(target=lambda: out.append(one(n))) for _ in range(streams)]
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t
    b = stats()
    steps = b["steps"] - a["steps"]
    routed = b["routed"] - a["routed"]
    missed = b["missed"] - a["missed"]
    toks = sum(out)
    print(f"{streams} stream(s): {toks} tokens in {wall:.2f} s = {toks/wall:.1f} tok/s aggregate; "
          f"{steps} steps ({(b['steps_prefill']-a['steps_prefill'])} with prefill), "
          f"{wall/max(steps,1)*1000:.2f} ms a step, {toks/max(steps,1):.2f} tokens a step")
    print(f"   routed {routed:,}  missed {missed:,}  hit {100*(1-missed/max(routed,1)):.2f}%  "
          f"-> {missed/max(steps,1):.1f} missed expert-halves a step a card "
          f"({missed/max(steps,1)/41:.2f} a layer); staged bytes {(b['staged']-a['staged'])/2**20:.0f} MiB; "
          f"vram units {b['vram']} pinned {b['pinned']}", flush=True)


print("before:", stats())
run(1, 512)
run(1, 512)
run(4, 384)
run(8, 256)
