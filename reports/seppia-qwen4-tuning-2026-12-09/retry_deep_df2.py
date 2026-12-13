#!/usr/bin/env python3
"""Повтор глубокого теста seppia+DFlash2+seal2 (512k) в новом процессе — 09.12.2026.

Первый прогон (run_seppia512_df2.py) упал на промпте 471 686:
rows.cu:654 cudaErrorIllegalAddress, после чего движок отвечал HTTP 200 с пустым
телом на всё (та же подпись дефекта, что в отчёте seppia-qwen4-2026-12-08:
тогда повтор в новом процессе прошёл). Здесь: тот же inference, новый процесс,
только два глубоких теста — промпт ~471k (окно − 4096) и needle-512k.
Сырьё — raw/deep-retry-df2.{json,protocol.jsonl,log}.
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
LABEL = "seppia-qwen4-512k-df2"
RETRY = "deep-retry-df2"
GPU = "1"

NEEDLE = "ВАЖНО: секретный код — SEPPIA-2026-DELTA-42."
NEEDLE_PARAS = [
    "Морской бриз разносил запах соли и дёгтя по причалам старого порта. Краны медленно вращались над пирсами, а где-то внизу, в лагуне, лодки качались на лёгкой зыби, ожидая прилива.",
    "В архиве хранилища лежали коробки с плёнками, и каждый ящик имел свой инвентарный номер, записанный синими чернилами на картонном ярлыке. Библиотекарь переносил их на новые стеллажи, сверяясь со списком.",
    "Горный поток бежал по камням, разбиваясь на тысячи мелких струй. Вечером вода холодела, и туристы грели руки у костра, рассказывая друг другу истории о прошлом перевала.",
    "Старый трамлайн тянулся через весь город, от вокзала до дальнего рынка. Водитель по привычке сверялся с расписанием, хотя все пассажиры давно знали его расписание наизусть.",
    "Лаборатория занимала целый этаж: вдоль стен стояли шкафы с реактивами, посередине — столы с микроскопами, а у окна — ряды пробирушек с растворами разных цветов.",
    "На станции дежурили двое: диспетчер следил за табло, а инженер обходил щитовые, записывая показания в журнал. Ночью город спал, и только лампы на щитах отражались в стекле.",
]
NEEDLE_REP = 1565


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
    raise TimeoutError(f"seppia не ответил на /health за {timeout} с")


def build_needle_text() -> str:
    parts = []
    for _ in range(NEEDLE_REP):
        for p in NEEDLE_PARAS:
            parts.append(p)
    text = " ".join(parts)
    half = len(text) // 2
    return text[:half] + " " + NEEDLE + " " + text[half:]


def main() -> int:
    info = next(i for i in api("GET", "/inferences") if i["name"] == LABEL)
    iid = info["id"]
    base = f"http://127.0.0.1:{info['port']}"
    proto = RAW / f"{RETRY}.protocol.jsonl"
    protocol.install(measure, proto, label=RETRY, meta={"gpus": GPU, "ctx": 524288,
                                                        "note": "повтор глубоких тестов в новом процессе"})
    t_start = time.monotonic()
    api("POST", f"/inferences/{iid}/start")
    out = {"label": RETRY, "base_url": base}
    try:
        status = bench.launcher_wait(iid, "running", 1800)
        if status != "running":
            raise RuntimeError(f"inference не запустился (статус {status})")
        load_s = wait_health(base, 1800)
        model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
        out["start_to_ready_s"] = round(time.monotonic() - t_start, 2)
        out["load_to_health_s"] = load_s
        # прогрев
        with protocol.phase("warmup"):
            measure.stream_request(base, model, "Какая столица Франции? Ответь одним словом.", 32)
        # 1) глубокий промпт ~471k
        prompt = measure.build_prompt(519999, "deep-retry")
        with protocol.phase("single-471k"):
            r = measure.stream_request(base, model, prompt, 128)
        out["single-471k"] = {k: r.get(k) for k in ("prompt_tokens", "completion_tokens", "ttft_ms",
                                                    "decode_tok_s", "e2e_ms", "prefill_tok_s_by_ttft",
                                                    "finish_reason", "engine_timings")}
        # 2) needle-512k
        text = build_needle_text()
        with protocol.phase("needle-512k"):
            n = measure.stream_request(base, model, "Текст:\n\n" + text + "\n\n"
                                       "В тексте есть предложение, начинающееся со слова «ВАЖНО». "
                                       "Ответь только кодом из него.", 300)
        content = None
        for line in proto.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("phase") == "needle-512k":
                content = rec.get("content")
        code = NEEDLE.split("— ")[1]
        n["content"] = content
        n["needle_found"] = code in (content or "")
        out["needle-512k"] = {k: n.get(k) for k in ("prompt_tokens", "completion_tokens", "ttft_ms",
                                                    "decode_tok_s", "e2e_ms", "needle_found")}
        out["needle_content"] = (content or "")[:200]
        (RAW / f"{RETRY}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(json.dumps({k: out[k] for k in ("start_to_ready_s", "single-471k", "needle-512k")},
                         ensure_ascii=False, indent=1), flush=True)
        return 0
    except BaseException as e:
        out["error"] = f"{type(e).__name__}: {e}"
        (RAW / f"{RETRY}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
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
            (RAW / f"{RETRY}.log").write_text("\n".join(lines) + "\n")
        except Exception:  # noqa: BLE001
            pass
        api("POST", f"/inferences/{iid}/stop")
        bench.launcher_wait(iid, "stopped", 300)
        protocol.event("stop", inference_id=iid)
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main())
