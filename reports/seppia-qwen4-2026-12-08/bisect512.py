#!/usr/bin/env python3
"""Бисекция краха seppia на длинном промпте (окно 524288) — 08.12.2026.

После прогона run512.py: промпт 471 685 токенов прошёл, 511 831 — крах
(cudaErrorIllegalAddress, rows.cu:697). Проверяем границу: needle-тест с тем
же текстом на ~500k, ~507k и повтор ~512k (воспроизводимость).

Inference — тот же seppia-qwen4-512k (GPU1). Сырьё: raw/bisect-512k.json,
raw/bisect-512k.protocol.jsonl, raw/bisect-512k.log.
"""
import json
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run512  # noqa: E402  (api, ensure_inference, wait_health, build_needle_text, NEEDLE_REP)

RAW = HERE / "raw"
LABEL = "bisect-512k"
PROTO = RAW / f"{LABEL}.protocol.jsonl"
STEPS = [
    (1530, "bisect-500k"),
    (1550, "bisect-507k"),
    (1565, "needle-512k-retry"),
]


def main() -> int:
    import datetime as dt
    import time

    sys.path.insert(0, str(HERE.parents[1] / "tinycode" / "scripts"))
    import protocol  # noqa: E402

    info = run512.ensure_inference()
    iid = info["id"]
    base = f"http://127.0.0.1:{info['port']}"
    protocol.install(run512.measure, PROTO, label=LABEL, meta={"gpus": run512.GPU, "ctx": run512.CTX})
    t0 = time.monotonic()
    protocol.event("launch", inference_id=iid, inference=info["name"], cli_options=info["cli_options"],
                   gpu_ids=info["gpu_ids"], port=info["port"])
    run512.api("POST", f"/inferences/{iid}/start")
    status = run512.bench.launcher_wait(iid, "running", 900)
    if status != "running":
        raise RuntimeError(f"inference не запустился (статус {status})")
    load_s = run512.wait_health(base, 900)
    protocol.event("ready", start_to_ready_s=round(time.monotonic() - t0, 2), load_to_health_s=load_s)
    model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
    results = {}
    try:
        with protocol.phase("warmup-ready"):
            w = run512.measure.stream_request(base, model, "Какая столица Франции? Ответь одним словом.", 64)
        print(f"warmup: {w.get('answer_chars')} символов", flush=True)
        for rep, name in STEPS:
            text = run512.build_needle_text_with_rep(rep)
            with protocol.phase(name):
                try:
                    r = run512.measure.stream_request(base, model, "Текст:\n\n" + text + "\n\n"
                                                      "В тексте есть предложение, начинающееся со слова «ВАЖНО». "
                                                      "Ответь только кодом из него.", 300)
                except Exception as e:  # noqa: BLE001
                    r = {"error": f"{type(e).__name__}: {e}"}
            content = None
            for line in PROTO.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("phase") == name:
                    content = rec.get("content")
            code = "SEPPIA-2026-DELTA-42"
            results[name] = {
                "chars": len(text),
                "prompt_tokens": r.get("prompt_tokens"),
                "ttft_ms": r.get("ttft_ms"),
                "decode_tok_s": r.get("decode_tok_s"),
                "error": r.get("error"),
                "content": content,
                "found": code in (content or ""),
            }
            print(f"{name}: chars={len(text)} prompt={r.get('prompt_tokens')} "
                  f"ttft={r.get('ttft_ms')} found={results[name]['found']} error={r.get('error')}", flush=True)
            if r.get("error") or not content:
                print("крах/пустой ответ — бисекцию останавливаю", flush=True)
                break
    finally:
        try:
            lines, off = [], 0
            while True:
                page = run512.api("GET", f"/inferences/{iid}/logs?offset={off}&limit=600")
                lines += page.get("lines", [])
                off += len(page.get("lines", []))
                if not page.get("lines") or off >= page.get("total", 0):
                    break
            (RAW / f"{LABEL}.log").write_text("\n".join(lines) + "\n")
        except Exception as e:  # noqa: BLE001
            (RAW / f"{LABEL}.log").write_text(f"лог не получен: {e}\n")
        try:
            run512.api("POST", f"/inferences/{iid}/stop")
            run512.bench.launcher_wait(iid, "stopped", 300)
            protocol.event("stop", inference_id=iid)
        except Exception as e:  # noqa: BLE001
            print(f"stop: {e}", flush=True)
    (RAW / f"{LABEL}.json").write_text(json.dumps(
        {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "engine_log": f"{LABEL}.log", "steps": results},
        ensure_ascii=False, indent=1))
    print("готово", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
