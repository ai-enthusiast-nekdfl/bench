#!/usr/bin/env python3
"""NInfer-3090 v0.25.0, Qwen4-35B-A3B UD-IQ4_XS, окно 512k — 1 запрос (не 4 потока).

Повтор фазы «4 параллельных запроса» (промпт 4k, генерация 64) из
run_ninfer512.py одиночным запросом: тот же inference `ninfer-qwen4-512k`
(плагин NInfer-3090, GPU1, контекст 524288), прогрев, затем один замер
4096/64 по measure.stream_request (та же набивка, что у run_concurrent:
salt «conc», метрики по протоколу). Сырьё — raw/ninfer-qwen4-512k-c1.*.
"""
import json
import pathlib
import sys
import time
import urllib.request

ROOT = pathlib.Path("/home/nek/projects/bench")
sys.path.insert(0, str(ROOT / "scripts"))
import bench  # noqa: E402
import measure  # noqa: E402

bench.LAUNCHER_SOCKET = "/opt/eva/llm-launcher/var/run/llm-launcher.sock"

TC_SCRIPTS = ROOT / "tinycode" / "scripts"
sys.path.insert(0, str(TC_SCRIPTS))
import protocol  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"
LABEL = "ninfer-qwen4-512k"
LABEL_C1 = "ninfer-qwen4-512k-c1"
GPU = "1"
CONC_PROMPT = 4096
CONC_MAX = 64

WARMUP = [
    ("warmup-ready", "Какая столица Франции? Ответь одним словом.", 64),
    ("warmup-decode", "Напиши три коротких предложения о том, зачем нужен прогрев двигателя.", 128),
]


def api(method: str, path: str, body=None):
    import http.client
    import socket

    class U(http.client.HTTPConnection):
        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.connect(bench.LAUNCHER_SOCKET)

    c = U("localhost", timeout=120)
    c.request(method, path, json.dumps(body) if body is not None else None,
              {"Content-Type": "application/json"})
    r = c.getresponse()
    text = r.read().decode() or "{}"
    if r.status >= 400:
        raise RuntimeError(f"{method} {path} -> {r.status} {text[:300]}")
    return json.loads(text)


def wait_health(base: str, timeout: int) -> float:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.monotonic() - started, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"NInfer не ответил на /health за {timeout} с")


def main() -> int:
    info = next(i for i in api("GET", "/inferences") if i["name"] == LABEL)
    iid = info["id"]
    base = f"http://127.0.0.1:{info['port']}"
    if info.get("status") not in (None, "stopped"):
        api("POST", f"/inferences/{iid}/stop")
        bench.launcher_wait(iid, "stopped", 300)
    proto = RAW / f"{LABEL_C1}.protocol.jsonl"
    protocol.install(measure, proto, label=LABEL_C1,
                     meta={"gpus": GPU, "ctx": 524288, "engine": "NInfer-3090 v0.25.0-rtx3090",
                           "model": "WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090",
                           "note": "1 запрос (повтор фазы 4 потока, промпт 4k, генерация 64)"})
    t_start = time.monotonic()
    protocol.event("launch", inference_id=iid, inference=info["name"], cli_options=info["cli_options"],
                   gpu_ids=info["gpu_ids"], port=info["port"])
    api("POST", f"/inferences/{iid}/start")
    try:
        status = bench.launcher_wait(iid, "running", 1800)
        if status != "running":
            raise RuntimeError(f"inference не запустился (статус {status})")
        protocol.event("running", start_to_running_s=round(time.monotonic() - t_start, 2))
        load_s = wait_health(base, 1800)
        model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
        protocol.event("ready", model_id_api=model, start_to_ready_s=round(time.monotonic() - t_start, 2),
                       load_to_health_s=load_s)
        for name, prompt, max_tokens in WARMUP:
            with protocol.phase(name):
                r = measure.stream_request(base, model, prompt, max_tokens)
            if not r.get("answer_chars") and not r.get("reasoning_chars"):
                raise RuntimeError(f"прогрев {name}: модель не дала ответа (finish={r.get('finish_reason')})")
        protocol.event("warm", phases=[w[0] for w in WARMUP])
        prompt = measure.build_prompt(CONC_PROMPT, "c1-conc")
        with protocol.phase("conc-1"):
            r = measure.stream_request(base, model, prompt, CONC_MAX)
        out = {
            "label": LABEL_C1,
            "base_url": base,
            "model": model,
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "ttft_ms": r["ttft_ms"],
            "decode_tok_s": r["decode_tok_s"],
            "e2e_ms": r["e2e_ms"],
            "e2e_tok_s_incl_ttft": round(r["completion_tokens"] / (r["e2e_ms"] / 1000), 1),
            "prefill_tok_s": r["prefill_tok_s"],
            "reasoning_share": r.get("reasoning_share"),
            "finish_reason": r.get("finish_reason"),
            "engine_timings": r.get("engine_timings"),
            "load_s": load_s,
            "start_to_ready_s": round(time.monotonic() - t_start, 2),
        }
        (RAW / f"{LABEL_C1}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        protocol.event("done", **{k: out[k] for k in
                                  ("prompt_tokens", "completion_tokens", "ttft_ms", "decode_tok_s",
                                   "e2e_ms", "prefill_tok_s")})
        print(json.dumps({k: out[k] for k in ("prompt_tokens", "ttft_ms", "decode_tok_s", "e2e_ms")},
                         ensure_ascii=False), flush=True)
        return 0
    except BaseException as e:
        protocol.event("error", error=f"{type(e).__name__}: {e}")
        print(f"FAIL: {e}", flush=True)
        return 1
    finally:
        api("POST", f"/inferences/{iid}/stop")
        bench.launcher_wait(iid, "stopped", 300)
        protocol.event("stop", inference_id=iid)
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main())
