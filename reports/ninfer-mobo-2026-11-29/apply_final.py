#!/usr/bin/env python3
"""Вернуть дефолты профиля (conc1, chunk4096 — полный 200k-контекст на GPU)."""
import json, subprocess, threading

SOCK = "/opt/eva/llm-launcher/var/run/llm-launcher.sock"
FLAGS = ("--max-concurrency 1 --prefill-chunk 4096 --max-context 204800 "
         "--kv-capacity 204800 --fit-context 32768 --kv-dtype rk4v4 --gdn-state-fp16 "
         "--prefill-cublas --vision --vision-residency overlay --max-pending-requests 16 "
         "--pending-timeout-ms 600000 --host-context-mib 2560 --spec dflash2 "
         "--draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15 --embedding-q4")
WORKERS = [
    ("gpu1", "ab6d0ed8-3a69-48f1-8427-b6f636c469ea"),
    ("gpu2", "e9d1d0a0-c0e9-4515-b41f-a2472f93074c"),
    ("gpu3", "55c3c73f-f3ab-4248-9eb8-bc9529b1d5d9"),
]
import time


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
        t0, last, stopped_s = time.time(), None, 0.0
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
            time.sleep(5)
    return False


def worker(gpu, inf):
    print(f"[{gpu}] stop", flush=True)
    orch("POST", f"/inferences/{inf}/stop")
    if not wait_status(inf, "stopped"):
        print(f"[{gpu}] STOP TIMEOUT", flush=True)
        return
    patch = orch("PATCH", f"/inferences/{inf}", {"cli_options": FLAGS})
    if "_raw" in patch and "error" in str(patch).lower():
        print(f"[{gpu}] PATCH rejected: {patch}", flush=True)
        return
    if start_verified(inf):
        print(f"[{gpu}] OK (chunk 16384, conc 4)", flush=True)
    else:
        print(f"[{gpu}] FAILED to start", flush=True)


threads = [threading.Thread(target=worker, args=(g, i)) for g, i in WORKERS]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("ALL DONE", flush=True)
