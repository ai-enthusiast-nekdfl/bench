#!/usr/bin/env python3
"""Параллельный sweep NInfer на трёх картах (29.11.2026): gpu1/gpu2/gpu3-copy.

Каждый воркер: stop -> PATCH cli_options -> start (с ретраем) -> замер через
роутер :8899 (measure.py): эссе/код 512, промпты 4k/16k; вариант conc4 — ещё
скан 2/4 потока. Базовые флаги — профиль gpu3-copy (baseline уже измерен:
sweep.out: essay 77.6 / code 108.3 / pp4k 3018 / pp16k 2925).
"""
import json, pathlib, random, string, subprocess, sys, threading, time, urllib.request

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
WORKERS = [
    ("gpu1", "ab6d0ed8-3a69-48f1-8427-b6f636c469ea", "qwen38-ninfer-200k-gpu1",
     ["chunk8192", "host32768", "a8decode", "emb-bf16"]),
    ("gpu2", "e9d1d0a0-c0e9-4515-b41f-a2472f93074c", "qwen38-ninfer-200k-gpu2",
     ["chunk16384", "host16384", "draft14", "conc4"]),
    ("gpu3", "55c3c73f-f3ab-4248-9eb8-bc9529b1d5d9", "qwen38-ninfer-200k-gpu3-copy",
     ["chunk2048", "host8192", "int8"]),
]

BASE_FLAGS = ("--max-concurrency 1 --prefill-chunk 4096 --max-context 204800 "
              "--kv-capacity 204800 --fit-context 32768 --kv-dtype rk4v4 --gdn-state-fp16 "
              "--prefill-cublas --vision --vision-residency overlay --max-pending-requests 16 "
              "--pending-timeout-ms 600000 --host-context-mib 2560 --spec dflash2 "
              "--draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15 --embedding-q4")

SPEC = {
    "chunk8192": {"--prefill-chunk": "8192"},
    "chunk16384": {"--prefill-chunk": "16384"},
    "chunk2048": {"--prefill-chunk": "2048"},
    "draft14": {"--draft-tokens": "14"},
    "host8192": {"--host-context-mib": "8192"},
    "host16384": {"--host-context-mib": "16384"},
    "host32768": {"--host-context-mib": "32768"},
    "a8decode": {"add": ["--mlp-a8-decode"]},
    "emb-bf16": {"drop": ["--embedding-q4"]},
    "conc4": {"--max-concurrency": "4"},
    "int8": {"--kv-dtype": "int8"},
}

REAL = {
    "essay": "Напиши эссе на русском языке (около 400 слов) о том, как изменились города "
              "за последние сто лет: транспорт, жильё, общественные пространства.",
    "code": "Напиши на Python модуль с классом LRU-кеша с TTL для каждого ключа: методы get, "
            "set, delete, очистка просроченных, потокобезопасность. Добавь docstring и "
            "несколько тестов на pytest.",
}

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


def wait_status(inf, want, timeout_s=420):
    t0, last = time.time(), None
    while time.time() - t0 < timeout_s:
        st = orch("GET", f"/inferences/{inf}/status").get("status")
        if st != last:
            print(f"    status={st} (+{int(time.time()-t0)}s)", flush=True)
            last = st
        if st == want:
            return True
        if st == "error":
            return False
        time.sleep(5)
    print(f"    timeout waiting for {want}", flush=True)
    return False


def start_verified(inf):
    """POST start + контроль: 45 секунд в stopped после POST = потерянный start."""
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


def quick(model):
    salt = "".join(random.choices(string.ascii_lowercase, k=24))
    measure.stream_request(BASE, model, measure.build_prompt(512, salt + "-warm"), 16)
    r = {}
    for k, p in REAL.items():
        r[k] = measure.stream_request(BASE, model, p, 512)
    r["pp4k"] = measure.stream_request(BASE, model, measure.build_prompt(4096, f"{salt}-4k"), 128)
    r["pp16k"] = measure.stream_request(BASE, model, measure.build_prompt(16384, f"{salt}-16k"), 128)
    return r


def line(gpu, name, r):
    e, c, p4, p16 = r["essay"], r["code"], r["pp4k"], r["pp16k"]
    print(f"[{gpu}] {name}: essay {e['decode_tok_s']} (ttft {e['ttft_ms']:.0f}ms, acc "
          f"{e['engine_timings']['draft_n_accepted']}/{e['engine_timings']['draft_n']})  "
          f"code {c['decode_tok_s']} (ttft {c['ttft_ms']:.0f}ms)  "
          f"pp4k {p4['prefill_tok_s']} (ttft {p4['ttft_ms']:.0f}ms)  "
          f"pp16k {p16['prefill_tok_s']} (ttft {p16['ttft_ms']:.0f}ms)", flush=True)
    return {"gpu": gpu, "name": name,
            "essay_tok_s": e["decode_tok_s"], "essay_ttft_ms": round(e["ttft_ms"]),
            "essay_acc": f"{e['engine_timings']['draft_n_accepted']}/{e['engine_timings']['draft_n']}",
            "code_tok_s": c["decode_tok_s"], "code_ttft_ms": round(c["ttft_ms"]),
            "pp4k_tok_s": p4["prefill_tok_s"], "pp4k_ttft_ms": round(p4["ttft_ms"]),
            "pp16k_tok_s": p16["prefill_tok_s"], "pp16k_ttft_ms": round(p16["ttft_ms"])}


def worker(gpu, inf, model, variants, out):
    rows = []
    for name in variants:
        fl = flags_for(SPEC[name])
        print(f"[{gpu}] ==> {name}: {fl}", flush=True)
        orch("POST", f"/inferences/{inf}/stop")
        if not wait_status(inf, "stopped"):
            print(f"[{gpu}]     stop timeout, skip {name}", flush=True)
            continue
        patch = orch("PATCH", f"/inferences/{inf}", {"cli_options": fl})
        if "_raw" in patch and "error" in str(patch).lower():
            print(f"[{gpu}]     PATCH rejected: {patch}", flush=True)
            continue
        if not start_verified(inf):
            print(f"[{gpu}]     not running, skip {name}", flush=True)
            continue
        time.sleep(3)
        try:
            r = quick(model)
        except Exception as exc:
            print(f"[{gpu}]     measure failed: {exc}", flush=True)
            continue
        row = line(gpu, name, r)
        if name == "conc4":
            for n in (2, 4):
                rr = measure.run_concurrent(BASE, model, REAL["essay"] + " (вариант sweep3)", 256, n)
                row[f"conc{n}_agg"] = rr["aggregate_decode_tok_s"]
                row[f"conc{n}_ttft_med_ms"] = round(rr["ttft_ms_median"])
                print(f"[{gpu}]     conc{n}: agg {rr['aggregate_decode_tok_s']} "
                      f"ttft_med {rr['ttft_ms_median']:.0f}ms", flush=True)
        rows.append(row)
        (out / f"{gpu}-{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    (out / f"summary-{gpu}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"[{gpu}] DONE {len(rows)}/{len(variants)}", flush=True)


def main():
    out = HERE / "sweep"
    out.mkdir(exist_ok=True)
    threads = [threading.Thread(target=worker, args=(g, i, m, v, out), daemon=True)
               for g, i, m, v in WORKERS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
