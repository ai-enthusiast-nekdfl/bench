#!/usr/bin/env python3
"""Финальный раунд (29.11.2026): полный протокол на трёх картах параллельно.

gpu1: chunk8192 (лучший по 4k + decode)
gpu2: chunk8192 + --max-concurrency 4 (полный протокол + скан conc 1/2/4/8)
gpu3: chunk16384 (лучший по 16k prefill)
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
BASE_FLAGS = ("--max-concurrency 1 --prefill-chunk 4096 --max-context 204800 "
              "--kv-capacity 204800 --fit-context 32768 --kv-dtype rk4v4 --gdn-state-fp16 "
              "--prefill-cublas --vision --vision-residency overlay --max-pending-requests 16 "
              "--pending-timeout-ms 600000 --host-context-mib 2560 --spec dflash2 "
              "--draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15 --embedding-q4")

WORKERS = [
    ("gpu1", "ab6d0ed8-3a69-48f1-8427-b6f636c469ea", "qwen38-ninfer-200k-gpu1",
     "final-chunk8192", {"--prefill-chunk": "8192"}, False),
    ("gpu2", "e9d1d0a0-c0e9-4515-b41f-a2472f93074c", "qwen38-ninfer-200k-gpu2",
     "final-conc4-chunk8192", {"--prefill-chunk": "8192", "--max-concurrency": "4"}, True),
    ("gpu3", "55c3c73f-f3ab-4248-9eb8-bc9529b1d5d9", "qwen38-ninfer-200k-gpu3-copy",
     "final-chunk16384", {"--prefill-chunk": "16384"}, False),
]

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


def flags_for(spec):
    res = []
    toks = BASE_FLAGS.split()
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in VALUED:
            res += [t, str(spec.get(t, toks[i + 1]))]; i += 2
        else:
            res.append(t); i += 1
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
    for attempt in range(4):
        orch("POST", f"/inferences/{inf}/start")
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
                    print(f"    start lost? retry {attempt + 1}", flush=True)
                    break
            elif time.time() - last_beat > 60:
                print(f"    still {st} (+{int(time.time()-t0)}s)", flush=True)
                last_beat = time.time()
            time.sleep(5)
    return False


def full_protocol(model):
    salt = "".join(random.choices(string.ascii_lowercase, k=24))
    measure.stream_request(BASE, model, measure.build_prompt(512, salt + "-warm"), 16)
    r = {}
    r["ttft_short"] = measure.stream_request(BASE, model, measure.build_prompt(512, salt + "-s"), 1)
    r["ttft_long"] = measure.stream_request(BASE, model, measure.build_prompt(16384, salt + "-l"), 1)
    r["essay"] = measure.stream_request(BASE, model, REAL["essay"], 512)
    r["code"] = measure.stream_request(BASE, model, REAL["code"], 512)
    r["long_5k"] = measure.stream_request(BASE, model, measure.build_prompt(1024, salt + "-5k"), 1536)
    r["long_60k"] = measure.stream_request(BASE, model, measure.build_prompt(1024, salt + "-60k"), 4096)
    r["pp4k"] = measure.stream_request(BASE, model, measure.build_prompt(4096, salt + "-p4k"), 128)
    r["pp16k"] = measure.stream_request(BASE, model, measure.build_prompt(16384, salt + "-p16k"), 128)
    return r


def summarize(gpu, name, r, conc=None):
    g = lambda k: r[k]
    acc = g("essay")["engine_timings"]
    print(f"[{gpu}] {name}: essay {g('essay')['decode_tok_s']} ttft {g('essay')['ttft_ms']:.0f} "
          f"acc {acc['draft_n_accepted']}/{acc['draft_n']}  code {g('code')['decode_tok_s']}  "
          f"5k {g('long_5k')['decode_tok_s']}  60k {g('long_60k')['decode_tok_s']}  "
          f"pp4k {g('pp4k')['prefill_tok_s']} ttft {g('pp4k')['ttft_ms']:.0f}  "
          f"pp16k {g('pp16k')['prefill_tok_s']} ttft {g('pp16k')['ttft_ms']:.0f}  "
          f"ttft_short {g('ttft_short')['ttft_ms']:.0f} ttft_long {g('ttft_long')['ttft_ms']:.0f}"
          + (f"  conc " + " ".join(f"{n}:{v['aggregate_decode_tok_s']}" for n, v in conc.items())
             if conc else ""), flush=True)


def worker(gpu, inf, model, name, spec, with_conc, out):
    fl = flags_for(spec)
    print(f"[{gpu}] ==> {name}: {fl}", flush=True)
    orch("POST", f"/inferences/{inf}/stop")
    if not wait_status(inf, "stopped"):
        print(f"[{gpu}] stop timeout", flush=True)
        return
    patch = orch("PATCH", f"/inferences/{inf}", {"cli_options": fl})
    if "_raw" in patch and "error" in str(patch).lower():
        print(f"[{gpu}] PATCH rejected: {patch}", flush=True)
        return
    if not start_verified(inf):
        print(f"[{gpu}] not running", flush=True)
        return
    time.sleep(3)
    try:
        r = full_protocol(model)
    except Exception as exc:
        print(f"[{gpu}] protocol failed: {exc}", flush=True)
        return
    conc = {}
    if with_conc:
        for n in (1, 2, 4, 8):
            rr = measure.run_concurrent(BASE, model, REAL["essay"] + " (final3 conc)", 512, n)
            conc[n] = rr
            print(f"[{gpu}]     conc{n}: agg {rr['aggregate_decode_tok_s']} "
                  f"ttft_med {rr['ttft_ms_median']:.0f}ms", flush=True)
    (out / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    summarize(gpu, name, r, conc)


def main():
    out = HERE / "sweep"
    out.mkdir(exist_ok=True)
    threads = [threading.Thread(target=worker, args=(g, i, m, n, s, c, out), daemon=True)
               for g, i, m, n, s, c in WORKERS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
