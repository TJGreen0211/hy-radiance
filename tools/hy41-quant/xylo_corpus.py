# KL corpus in Xylolabs' layout (their BENCHMARKS.md), for a like-for-like comparison with their
# published Hy4.1-flash GGUF figures:
#   - wikitext2: 80 windows of 512 tokens of the WikiText-2 test text, consecutive from its start,
#     each inside an assistant turn of the chat template (thinking off); the window's second half
#     (its last 256 tokens) is scored (score_tail 256).
#   - own_answers: the 32 neutral greedy answers in calib/val/answers.json (written by Hy4, not
#     either Hy4.1 container under test; Xylolabs used 120 of the bf16 model's own), each its own
#     document after its question; only the answer's tokens are scored.
# Token counts come from the release's tokenizer.json, encoded as radiance encodes a rendered
# template (control tokens parsed, nothing prepended).
#   usage: python -I xylo_corpus.py OUT.jsonl
import json, sys
from tokenizers import Tokenizer

H = "/mnt/data/hf"
tok = Tokenizer.from_file(f"{H}/tencent-Hy4.1-flash/tokenizer.json")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids

S, M, E = "<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>"
def head(user):
    return (f"{S}system{M}<｜reasoning_mode:opensource｜>reasoning_effort:no_think{E}"
            f"{S}user{M}{user}{E}{S}assistant{M}<think:opensource></think:opensource>")

out = []
wt = open(f"{H}/calib/val/wikitext2-test.txt", encoding="utf-8").read()
ids = enc(wt)
WIN, N = 512, 80
assert len(ids) >= WIN * N, len(ids)
h = head("Write a passage of an encyclopedia article.")
for i in range(N):
    text = tok.decode(ids[i * WIN:(i + 1) * WIN], skip_special_tokens=False)
    out.append({"prompt": h + text, "source": "wikitext2", "score_tail": 256})

for qa in json.load(open(f"{H}/calib/val/answers.json")):
    hq = head(qa["q"])
    n = len(enc(hq + qa["a"])) - len(enc(hq))
    out.append({"prompt": hq + qa["a"], "source": "own_answers", "score_tail": n})

with open(sys.argv[1], "w", encoding="utf-8") as f:
    for d in out: f.write(json.dumps(d, ensure_ascii=False) + "\n")
wt_n = sum(len(enc(d["prompt"])) for d in out if d["source"] == "wikitext2")
oa = [d for d in out if d["source"] == "own_answers"]
print(f"{N} wikitext2 windows ({wt_n} tokens, {256 * N} scored), {len(oa)} answers "
      f"({sum(d['score_tail'] for d in oa)} scored of {sum(len(enc(d['prompt'])) for d in oa)} tokens)")
