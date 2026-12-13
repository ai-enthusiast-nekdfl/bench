"""HomeBench zero-shot run against an OpenAI-compatible endpoint (ninfer).

Prompt is built with HomeBench's own chang_json2str + system.txt (code/model_test.py,
no_few_shot path); scoring mirrors code/eval.py (EM + multiset P/R/F1).
usage: run_hb.py <repo> <out.jsonl> <url> <n_per_group> <zero|few> [concurrency]
"""
import ast, collections, json, random, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

repo, out_path, url, n_per = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
shots = sys.argv[5]
conc = int(sys.argv[6]) if len(sys.argv) > 6 else 4

src = open(f"{repo}/code/model_test.py").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "chang_json2str")
ns = {}
exec(ast.get_source_segment(src, fn), ns)
chang_json2str = ns["chang_json2str"]
system = open(f"{repo}/code/system.txt").read()
examples = open(f"{repo}/code/example.txt").read() if shots == "few" else ""

homes = {}
for l in open(f"{repo}/dataset/home_status_method.jsonl"):
    d = json.loads(l)
    homes[d["home_id"]] = d


def group(t):
    if not t.startswith("multi"):
        return t
    return "multi_" + t.split("_", 1)[1]  # multi_mix / multi_normal / multi_unexist_*


cases = [json.loads(l) for l in open(f"{repo}/dataset/test_data.jsonl")]
by = collections.defaultdict(list)
for c in cases:
    by[group(c["type"])].append(c)
rnd = random.Random(0)
sample = []
for g in sorted(by):
    sample += rnd.sample(by[g], min(n_per, len(by[g])))

done = set()
try:
    done = {json.loads(l)["id"] for l in open(out_path)}
except FileNotFoundError:
    pass


def prompt(c):
    h = homes[c["home_id"]]
    s, m = chang_json2str(h["home_status"], h["method"])
    return (system
            + "<home_state>\n  The following provides the status of all devices in each room of the current household, the adjustable attributes of each device, and the threshold values for adjustable attributes:" + s + "\n</home_state>\n"
            + "<device_method>\n     The following provides the methods to control each device in the current household:" + m + "\n</device_method>\n"
            + examples
            + "-------------------------------\nHere are the user instructions you need to reply to.\n<User instructions:> \n" + c["input"] + "\n<Machine instructions:>")


def call(c):
    body = json.dumps({"model": "ninfer", "messages": [{"role": "user", "content": prompt(c)}],
                       "temperature": 0, "max_tokens": 512}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return {"id": c["id"], "type": c["type"], "group": group(c["type"]), "gold": c["output"],
            "pred": r["choices"][0]["message"]["content"], "usage": r.get("usage")}


todo = [c for c in sample if c["id"] not in done]
print(f"sample={len(sample)} todo={len(todo)}", flush=True)
with open(out_path, "a") as f, ThreadPoolExecutor(conc) as ex:
    for i, r in enumerate(ex.map(call, todo), 1):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        if i % 25 == 0:
            print(i, flush=True)
