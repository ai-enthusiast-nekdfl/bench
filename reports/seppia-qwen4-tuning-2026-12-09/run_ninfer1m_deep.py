#!/usr/bin/env python3
"""Глубокий тест NInfer v0.25.0 + Qwen4-35B-A3B на окне 1M — 09.12.2026.

Продолжение проверки 1M: seppia+DFlash2+seal2 гоняется в run_seppia1m_df2.py,
здесь — NInfer на том же окне (inference `ninfer-qwen4-1m`, GPU2, порт из
лаунчера). Старт-чек уже прошёл: context_reported 1048576, KV int8 12.03 ГиБ,
кэш экспертов ужат до 4092 кадров (40% из 10240) против 7930 на 512k, свободно
499 МиБ, предупреждение движка о MEMLOCK 0.0 ГиБ при пине 15.9 ГиБ.

Тест: прогрев; одиночный промпт ~947k (build_prompt(1044480), окно − 4096),
генерация 128. Needle не гоняется (время); сырьё — raw/ninfer-1m-deep.*.
"""
import json
import pathlib
import subprocess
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
LABEL = "ninfer-1m-deep"
IID_LABEL = "ninfer-qwen4-1m"
GPU = "2"
TARGET = 1044480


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
    info = next(i for i in api("GET", "/inferences") if i["name"] == IID_LABEL)
    iid = info["id"]
    base = f"http://127.0.0.1:{info['port']}"
    proto = RAW / f"{LABEL}.protocol.jsonl"
    protocol.install(measure, proto, label=LABEL, meta={"gpus": GPU, "ctx": 1048576,
                                                        "engine": "NInfer-3090 v0.25.0-rtx3090 + MTP2"})
    out = {"label": LABEL, "base_url": base, "gpu": GPU, "ctx": 1048576, "target": TARGET}
    t_start = time.monotonic()
    api("POST", f"/inferences/{iid}/start")
    try:
        status = bench.launcher_wait(iid, "running", 1800)
        if status != "running":
            raise RuntimeError(f"inference не запустился (статус {status})")
        load_s = wait_health(base, 1800)
        md = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]
        model = md["id"]
        out["context_reported"] = md.get("max_model_len")
        out["start_to_ready_s"] = round(time.monotonic() - t_start, 2)
        out["load_to_health_s"] = load_s
        protocol.event("ready", model_id_api=model, context_reported=out["context_reported"],
                       start_to_ready_s=out["start_to_ready_s"])
        with protocol.phase("warmup"):
            measure.stream_request(base, model, "Какая столица Франции? Ответь одним словом.", 32)
        prompt = measure.build_prompt(TARGET, "1m-ninfer")
        with protocol.phase("single-1m"):
            r = measure.stream_request(base, model, prompt, 128)
        out["single-1m"] = {k: r.get(k) for k in ("prompt_tokens", "completion_tokens", "ttft_ms",
                                                  "decode_tok_s", "e2e_ms", "prefill_tok_s_by_ttft",
                                                  "finish_reason", "reasoning_share")}
        print(json.dumps(out["single-1m"], ensure_ascii=False), flush=True)
        (RAW / f"{LABEL}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"ok, {time.monotonic() - t_start:.0f} с", flush=True)
        return 0
    except BaseException as e:
        out["error"] = f"{type(e).__name__}: {e}"
        (RAW / f"{LABEL}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        protocol.event("error", error=out["error"])
        print(f"FAIL: {e}", flush=True)
        return 1
    finally:
        try:
            lines, off = [], 0
            while True:
                page = api("GET", f"/inferences/{iid}/logs?offset={off}&limit=600")
                lines += page.get("lines", [])
                off += len(page.get("lines", []))
                if not page.get("lines") or off >= page.get("total", 0):
                    break
            (RAW / f"{LABEL}.log").write_text("\n".join(lines) + "\n")
        except Exception:  # noqa: BLE001
            pass
        api("POST", f"/inferences/{iid}/stop")
        bench.launcher_wait(iid, "stopped", 300)
        protocol.event("stop", inference_id=iid)
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main())
