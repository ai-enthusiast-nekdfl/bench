#!/usr/bin/env python3
"""Подбор параметров NInfer на новой плате (29.11.2026): sweep по gpu2-инференсу.

Цикл варианта: stop -> PATCH cli_options -> start -> ожидание running -> замер
через роутер :8899 (measure.py): эссе/код 512, промпты 4k/16k, для варианта с
max-concurrency 4 — скан 2/4 потока. Базовые флаги — профиль gpu3-copy (те же у gpu1-3).
"""
import json, os, pathlib, random, string, subprocess, sys, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tinycode" / "scripts"))
import measure  # noqa: E402

BASE = "http://127.0.0.1:8899"
TOKEN = pathlib.Path("~/.eva-branin-token").expanduser().read_text().strip()
_REQ = urllib.request.Request
class AuthReq(_REQ):
    def __init__(self, *a, headers=None, **kw):
        headers = dict(headers or {}); headers["Authorization"] = f"Bearer {TOKEN}"
        super().__init__(*a, headers=headers, **kw)
measure.urllib.request.Request = AuthReq

SOCK = "/opt/eva/llm-launcher/var/run/llm-launcher.sock"
INF = "e9d1d0a0-c0e9-4515-b41f-a2472f93074c"  # qwen38-ninfer-200k-gpu2
MODEL = "qwen38-ninfer-200k-gpu2"

BASE_FLAGS = ("--max-concurrency 1 --prefill-chunk 4096 --max-context 204800 "
              "--kv-capacity 204800 --fit-context 32768 --kv-dtype rk4v4 --gdn-state-fp16 "
              "--prefill-cublas --vision --vision-residency overlay --max-pending-requests 16 "
              "--pending-timeout-ms 600000 --host-context-mib 2560 --spec dflash2 "
              "--draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15 --embedding-q4")

REAL = {
    "essay": "Напиши эссе на русском языке (около 400 слов) о том, как изменились города "
              "за последние сто лет: транспорт, жильё, общественные пространства.",
    "code": "Напиши на Python модуль с классом LRU-кеша с TTL для каждого ключа: методы get, "
            "set, delete, очистка просроченных, потокобезопасность. Добавь docstring и "
            "несколько тестов на pytest.",
}

VARIANTS = [
    ("baseline", {}),
    ("chunk8192", {"--prefill-chunk": "8192"}),
    ("chunk16384", {"--prefill-chunk": "16384"}),
    ("chunk2048", {"--prefill-chunk": "2048"}),
    ("draft14", {"--draft-tokens": "14"}),
    ("host8192", {"--host-context-mib": "8192"}),
    ("host16384", {"--host-context-mib": "16384"}),
    ("host32768", {"--host-context-mib": "32768"}),
    ("a8decode", {"add": ["--mlp-a8-decode"]}),
    ("emb-bf16", {"drop": ["--embedding-q4"]}),
    ("conc4", {"--max-concurrency": "4"}),
    ("int8", {"--kv-dtype": "int8"}),
]


def orch(method, path, body=None):
    cmd = ["curl", "-s", "--max-time", "60", "--unix-socket", SOCK, "-X", method,
           f"http://localhost{path}", "-H", "Content-Type: application/json"]
    if body is not None:
        cmd += ["-d", json.dumps(body)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"_raw": out[:400]}


def wait_status(inf, want, timeout_s=420, silent_stuck_s=0):
    t0 = time.time()
    last, last_beat, stuck = None, 0.0, 0.0
    while time.time() - t0 < timeout_s:
        st = orch("GET", f"/inferences/{inf}/status").get("status")
        if st != last:
            print(f"    status={st} (+{int(time.time()-t0)}s)", flush=True)
            last, stuck = st, 0.0
        else:
            stuck += 5
            if silent_stuck_s and stuck > silent_stuck_s and time.time() - last_beat > 60:
                print(f"    still {st} (+{int(time.time()-t0)}s)", flush=True)
                last_beat = time.time()
        if st == want:
            return True
        if st == "error":
            return False
        time.sleep(5)
    print(f"    timeout waiting for {want}", flush=True)
    return False


def start_verified(inf):
    """POST start + контроль: статус должен уйти из stopped, иначе повторить.

    Падение start-запроса на сокеете — уже случалось: 45 секунд в stopped
    после POST считаем потерей и шлём start снова."""
    for attempt in range(4):
        resp = orch("POST", f"/inferences/{inf}/start")
        if isinstance(resp, dict) and resp.get("detail"):
            print(f"    start resp: {resp}", flush=True)
        t0, last, last_beat, stopped_s = time.time(), None, 0.0, 0.0
        while time.time() - t0 < 420:
            st = orch("GET", f"/inferences/{inf}/status").get("status")
            if st != last:
                print(f"    status={st} (+{int(time.time()-t0)}s)", flush=True)
                last = st
            if st == "running":
                return True
            if st == "error":
                print("    engine error", flush=True)
                return False
            if st == "stopped":
                stopped_s += 5
                if stopped_s >= 45:
                    print(f"    start lost? retry {attempt + 1} (+{int(time.time()-t0)}s)", flush=True)
                    break
            elif time.time() - last_beat > 60:
                print(f"    still {st} (+{int(time.time()-t0)}s)", flush=True)
                last_beat = time.time()
            time.sleep(5)
    return False


VALUED = {"--max-concurrency", "--prefill-chunk", "--max-context", "--kv-capacity",
          "--fit-context", "--kv-dtype", "--vision-residency", "--max-pending-requests",
          "--pending-timeout-ms", "--host-context-mib", "--spec", "--draft-tokens",
          "--ngram-draft-tokens"}


def parse_flags(s):
    toks, pairs, i = s.split(), [], 0
    while i < len(toks):
        t = toks[i]
        if t in VALUED:
            pairs.append((t, toks[i + 1])); i += 2
        else:
            pairs.append((t, None)); i += 1
    return pairs


def flags_for(spec):
    drop = set(spec.get("drop", []))
    res = []
    for f, v in parse_flags(BASE_FLAGS):
        if f in drop:
            continue
        res.append(f)
        if v is not None:
            res.append(str(spec.get(f, v)))
    res += spec.get("add", [])
    return " ".join(res)


def quick(model):
    salt = "".join(random.choices(string.ascii_lowercase, k=24))
    measure.stream_request(BASE, model, measure.build_prompt(512, salt + "-warm"), 16)
    r = {}
    for k, p in REAL.items():
        r[k] = measure.stream_request(BASE, model, p, 512)
    r["pp4k"] = measure.stream_request(BASE, model, measure.build_prompt(4096, f"{salt}-4k"), 128)
    r["pp16k"] = measure.stream_request(BASE, model, measure.build_prompt(16384, f"{salt}-16k"), 128)
    return r


def line(name, r):
    e, c, p4, p16 = r["essay"], r["code"], r["pp4k"], r["pp16k"]
    print(f"{name}: essay {e['decode_tok_s']} (ttft {e['ttft_ms']:.0f}ms, acc "
          f"{e['engine_timings']['draft_n_accepted']}/{e['engine_timings']['draft_n']})  "
          f"code {c['decode_tok_s']} (ttft {c['ttft_ms']:.0f}ms)  "
          f"pp4k {p4['prefill_tok_s']} (ttft {p4['ttft_ms']:.0f}ms)  "
          f"pp16k {p16['prefill_tok_s']} (ttft {p16['ttft_ms']:.0f}ms)", flush=True)
    return {"name": name,
            "essay_tok_s": e["decode_tok_s"], "essay_ttft_ms": round(e["ttft_ms"]),
            "essay_acc": f"{e['engine_timings']['draft_n_accepted']}/{e['engine_timings']['draft_n']}",
            "code_tok_s": c["decode_tok_s"], "code_ttft_ms": round(c["ttft_ms"]),
            "pp4k_tok_s": p4["prefill_tok_s"], "pp4k_ttft_ms": round(p4["ttft_ms"]),
            "pp16k_tok_s": p16["prefill_tok_s"], "pp16k_ttft_ms": round(p16["ttft_ms"])}


def main():
    out_dir = HERE / "sweep"
    out_dir.mkdir(exist_ok=True)
    results = []
    start_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for name, spec in VARIANTS[start_idx:]:
        fl = flags_for(spec)
        print(f"==> {name}: {fl}", flush=True)
        orch("POST", f"/inferences/{INF}/stop")
        if not wait_status(INF, "stopped"):
            print("    stop timeout, skip", flush=True)
            continue
        patch = orch("PATCH", f"/inferences/{INF}", {"cli_options": fl})
        if "_raw" in patch and "error" in str(patch).lower():
            print(f"    PATCH rejected: {patch}", flush=True)
            continue
        if not start_verified(INF):
            print("    not running", flush=True)
            continue
        time.sleep(3)
        try:
            r = quick(MODEL)
        except Exception as exc:
            print(f"    measure failed: {exc}", flush=True)
            continue
        row = line(name, r)
        if name == "conc4":
            for n in (2, 4):
                rr = measure.run_concurrent(BASE, MODEL, REAL["essay"] + " (вариант sweep)", 256, n)
                row[f"conc{n}_agg"] = rr["aggregate_decode_tok_s"]
                row[f"conc{n}_ttft_med_ms"] = round(rr["ttft_ms_median"])
                print(f"    conc{n}: agg {rr['aggregate_decode_tok_s']} ttft_med {rr['ttft_ms_median']:.0f}ms", flush=True)
        results.append(row)
        (out_dir / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    (out_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
