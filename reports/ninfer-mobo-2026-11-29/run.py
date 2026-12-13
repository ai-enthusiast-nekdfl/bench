#!/usr/bin/env python3
"""Повторный замер после смены материнской платы (29.11.2026): инстансы gpu1/gpu2/gpu3-copy.

Профиль тот же, что в reports/ninfer-synthetic4-2026-11-22 (qwen38-ninfer-200k-gpu3-copy,
команда запуска — через API лаунчера; на новом стенде все карты PCIe x16, тест на GPU1–3).
Все запросы — через роутер лаунчера (:8899, Bearer), протокол measure.py:
эссе/код по 512 токенов, промпты 4k/16k, параллельность 1/2/4/8 (эссе, 256 токенов).
"""
import json, os, pathlib, random, string, subprocess, sys, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tinycode" / "scripts"))
import measure  # noqa: E402

BASE = "http://127.0.0.1:8899"
TOKEN = pathlib.Path("~/.eva-branin-token").expanduser().read_text().strip()
_Req = urllib.request.Request
class AuthReq(_Req):
    def __init__(self, *a, headers=None, **kw):
        headers = dict(headers or {}); headers["Authorization"] = f"Bearer {TOKEN}"
        super().__init__(*a, headers=headers, **kw)
measure.urllib.request.Request = AuthReq

REAL = {
    "essay": "Напиши эссе на русском языке (около 400 слов) о том, как изменились города "
             "за последние сто лет: транспорт, жильё, общественные пространства.",
    "code": "Напиши на Python модуль с классом LRU-кеша с TTL для каждого ключа: методы get, "
            "set, delete, очистка просроченных, потокобезопасность. Добавь docstring и "
            "несколько тестов на pytest.",
}
TARGETS = sys.argv[1:] or ["qwen38-ninfer-200k-synthetic4", "qwen38-ninfer-200k-gpu0", "qwen38-ninfer-200k-gpu1",
                           "qwen38-ninfer-200k-gpu2", "qwen38-ninfer-200k-gpu3-copy"]


class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.rows = []; self.stop_ = threading.Event()
    def run(self):
        while not self.stop_.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,power.draw",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            self.rows.append((time.time(), [tuple(float(x) for x in l.split(",")) for l in out.strip().splitlines()]))
            time.sleep(0.5)
    def busy(self):
        """доля сэмплов, где карта загружена > 30 %"""
        if not self.rows: return {}
        n = len(self.rows); res = {}
        for _, gs in self.rows:
            for idx, util, _p in gs:
                res[int(idx)] = res.get(int(idx), 0) + (util > 30)
        return {k: round(v / n, 2) for k, v in sorted(res.items())}


def conc(model, n, max_tokens=256):
    s = GpuSampler(); s.start()
    r = measure.run_concurrent(BASE, model, REAL["essay"] + f" (вариант {random.randint(0, 10**6)})", max_tokens, n)
    s.stop_.set(); s.join()
    r["gpu_busy_share"] = s.busy()
    r.pop("per_request_full", None)
    return r


def target(model):
    salt = "".join(random.choices(string.ascii_lowercase, k=24))
    out = {"model": model, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    measure.stream_request(BASE, model, measure.build_prompt(512, salt + "-warm"), 16)
    out["real"] = {k: measure.stream_request(BASE, model, p, 512) for k, p in REAL.items()}
    out["prefill"] = []
    for L in (4096, 16384):
        m = measure.stream_request(BASE, model, measure.build_prompt(L, f"{salt}-{L}"), 128)
        m["target_prompt_tokens"] = L; out["prefill"].append(m)
    out["conc4_measure"] = measure.run_concurrent(BASE, model, measure.build_prompt(4096, f"{salt}-conc"), 64, 4)
    out["conc_scan"] = {n: conc(model, n) for n in (1, 2, 4, 8)}
    return out


for m in TARGETS:
    print("==>", m, flush=True)
    res = target(m)
    (HERE / "raw" / f"{m}{os.environ.get('TAG', '')}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    r = res["real"]; c = res["conc_scan"]
    print(f"  essay/code {r['essay']['decode_tok_s']}/{r['code']['decode_tok_s']}  "
          f"pp16k {res['prefill'][1]['prefill_tok_s']}  conc agg " +
          " ".join(f"{n}:{c[n]['aggregate_decode_tok_s']}" for n in c), flush=True)
