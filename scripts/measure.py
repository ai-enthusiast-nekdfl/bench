#!/usr/bin/env python3
"""Замер одного запущенного движка: TTFT, скорость префилла и генерации, VRAM/RAM.

Запускается из scripts/bench.py после того, как движок ответил на /health.
Результат — одна JSON-строка в stdout (её сохраняет bench.py).

Метрики берутся из одного транспорта (SSE), чтобы сравнение между движками
было корректным:
  * TTFT        — время от отправки до первого токена ответа;
  * prefill     — prompt_tokens / TTFT (tok/s);
  * decode      — токены после первого / (последний - первый токен);
  * end-to-end  — полное время запроса.

Движок может вернуть собственные тайминги (llama.cpp: timings.prompt_ms) —
они сохраняются отдельно, как контроль, и в рейтинг не подмешиваются.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
import statistics
import string
import subprocess
import threading
import time
import urllib.error
import urllib.request

BASE_PASSAGE = (
    "Бенчмарк измеряет скорость инференса больших языковых моделей на локальном "
    "оборудовании. Сервер поднимает процесс модели, отслеживает занятую память "
    "и отдаёт OpenAI-совместимый интерфейс. Скорость префилла определяется "
    "вычислительной мощностью и пропускной способностью шины, а скорость "
    "генерации — пропускной способностью памяти и квантованием весов. "
)


def build_prompt(target_tokens: int, salt: str) -> str:
    """Грубая набивка промпта: ~3.5 символа на токен для русского текста.

    Точное число токенов не нужно — его вернёт движок в usage, и метрики
    считаются от фактического prompt_tokens. Соль в начале делает каждый
    промпт уникальным: без неё префиксный кеш движка (llama.cpp кеширует
    общий префикс KV) отдаёт большую часть промпта из кеша, и замеренный
    префилл оказывается многократно завышен.
    """
    target_chars = max(64, int(target_tokens * 3.5))
    repeats = target_chars // len(BASE_PASSAGE) + 1
    return salt + " " + (BASE_PASSAGE * repeats)[:target_chars]


class VramSampler(threading.Thread):
    """Пик VRAM по картам профиля и пик RAM юнита, пока идёт замер.

    gpus — индексы карт профиля: на соседних картах может работать чужой
    inference (например на GPU3), и его память не должна попасть в пик.
    None — все карты (как раньше, когда остальные карты были пусты)."""

    def __init__(self, unit: str | None = None, interval: float = 0.25, gpus: set[int] | None = None) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.unit = unit
        self.gpus = gpus
        self._stop_event = threading.Event()
        self.peak_mib = 0
        self.per_gpu_peak: dict[int, int] = {}
        self.peak_ram_mib = 0

    def sample_unit_ram(self) -> None:
        if not self.unit:
            return
        try:
            out = subprocess.run(
                ["systemctl", "--user", "show", f"{self.unit}.service", "-p", "MemoryCurrent"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            value = out.split("=", 1)[1] if "=" in out else ""
            if value.isdigit():
                self.peak_ram_mib = max(self.peak_ram_mib, int(value) // (1024 * 1024))
        except Exception:
            pass

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout
                total = 0
                for line in out.strip().splitlines():
                    index, used = (part.strip() for part in line.split(","))
                    if self.gpus is not None and int(index) not in self.gpus:
                        continue
                    used_mib = int(used)
                    total += used_mib
                    self.per_gpu_peak[int(index)] = max(self.per_gpu_peak.get(int(index), 0), used_mib)
                self.peak_mib = max(self.peak_mib, total)
            except Exception:
                pass
            self.sample_unit_ram()
            self._stop_event.wait(self.interval)

    def stop(self) -> None:
        self._stop_event.set()


def stream_request(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    """Один потоковый запрос; возвращает тайминги по фактическим токенам."""
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    started = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    token_times: list[float] = []
    usage: dict = {}
    engine_timings: dict = {}
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None

    with urllib.request.urlopen(request, timeout=1800) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            now = time.perf_counter()
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                engine_timings = chunk["timings"]
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if reasoning:
                    reasoning_parts.append(reasoning)
                if piece:
                    text_parts.append(piece)
                if piece or reasoning:
                    token_times.append(now)
                    if first_token_at is None:
                        first_token_at = now
                    last_token_at = now

    finished = time.perf_counter()
    prompt_tokens = usage.get("prompt_tokens") or engine_timings.get("prompt_n") or 0
    completion_tokens = usage.get("completion_tokens") or engine_timings.get("predicted_n") or len(token_times)

    ttft_ms = (first_token_at - started) * 1000 if first_token_at else None
    # Токены decode — по usage движка, а не по числу SSE-чанков: при
    # спекулятивном декодировании (MTP/DFlash/EAGLE) один чанк несёт сразу
    # несколько принятых токенов, и счёт по чанкам занижал decode в 3–5 раз.
    # Первый чанк (первый токен) в окно decode не входит, как и раньше.
    if usage.get("completion_tokens") and usage["completion_tokens"] >= len(token_times):
        decode_tokens = max(0, usage["completion_tokens"] - 1)
    else:
        decode_tokens = max(0, len(token_times) - 1)
    decode_window = (last_token_at - first_token_at) if (first_token_at and last_token_at and decode_tokens) else 0
    bytes_out = sum(len(part) for part in text_parts)
    reasoning_chars = sum(len(part) for part in reasoning_parts)

    # Префилл: если движок сам сообщил время обработки промпта (llama.cpp),
    # берём его — это чистая скорость префилла без сети, шаблона и токенизации.
    # vLLM своих таймингов не отдаёт, поэтому там остаётся TTFT.
    engine_prompt_ms = None
    if engine_timings.get("prompt_ms") and engine_timings.get("prompt_n"):
        engine_prompt_ms = float(engine_timings["prompt_ms"])
    prefill_window_ms = engine_prompt_ms or ttft_ms
    prefill_tok_s = round(prompt_tokens / (prefill_window_ms / 1000), 1) if prefill_window_ms else None

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "prompt_ms_engine": round(engine_prompt_ms, 1) if engine_prompt_ms else None,
        "prefill_tok_s": prefill_tok_s,
        "prefill_tok_s_by_ttft": round(prompt_tokens / (ttft_ms / 1000), 1) if ttft_ms else None,
        "decode_tok_s": round(decode_tokens / decode_window, 1) if decode_window else None,
        "decode_window_ms": round(decode_window * 1000, 1),
        "stream_chunks": len(token_times),
        "e2e_ms": round((finished - started) * 1000, 1),
        "answer_chars": bytes_out,
        "reasoning_chars": reasoning_chars,
        "reasoning_share": round(reasoning_chars / (reasoning_chars + bytes_out), 3)
        if (reasoning_chars + bytes_out) else None,
        "finish_reason": finish_reason,
        "engine_timings": engine_timings or None,
    }


def run_concurrent(base_url: str, model: str, prompt: str, max_tokens: int, count: int) -> dict:
    results: list[dict | None] = [None] * count
    errors: list[str] = []

    def worker(slot: int) -> None:
        try:
            results[slot] = stream_request(base_url, model, prompt, max_tokens)
        except Exception as error:  # noqa: BLE001 — ошибка слота не должна ронять замер
            errors.append(f"slot{slot}: {error}")

    threads = [threading.Thread(target=worker, args=(slot,)) for slot in range(count)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall_ms = (time.perf_counter() - started) * 1000

    per_request = [item for item in results if item]
    decode_speeds = [item["decode_tok_s"] for item in per_request if item.get("decode_tok_s")]
    ttfts = [item["ttft_ms"] for item in per_request if item.get("ttft_ms") is not None]
    total_completion = sum(item["completion_tokens"] for item in per_request)

    return {
        "concurrency": count,
        "ok": len(per_request),
        "errors": errors,
        "wall_ms": round(wall_ms, 1),
        "decode_tok_s_per_request_median": round(statistics.median(decode_speeds), 1) if decode_speeds else None,
        "aggregate_decode_tok_s": round(total_completion / (wall_ms / 1000), 1) if wall_ms else None,
        "ttft_ms_median": round(statistics.median(ttfts), 1) if ttfts else None,
        "per_request": per_request,
    }


def unit_alive(unit: str | None) -> bool:
    """Юнит считается живым, пока systemd держит его в состоянии active."""
    if not unit:
        return True
    result = subprocess.run(
        ["systemctl", "--user", "is-active", f"{unit}.service"],
        capture_output=True, text=True,
    )
    return result.stdout.strip() == "active"


def wait_health(base_url: str, timeout_s: int, unit: str | None = None) -> float:
    """Ждёт /health; возвращает секунды до готовности.

    Формат ответа разный у движков, поэтому принимаем оба:
      * llama.cpp — 200 и тело `{"status":"ok"}`;
      * vLLM — 200 и **пустое** тело (uvicorn отдаёт content-length: 0).
    Раньше здесь требовалось `"ok"` в теле, и vLLM-тесты всегда уходили в
    таймаут при живом движке.

    Если юнит движка умер (ошибка загрузки), не ждём весь таймаут, а
    бросаем исключение сразу.
    """
    started = time.perf_counter()
    while time.perf_counter() - started < timeout_s:
        if not unit_alive(unit):
            raise RuntimeError(f"движок завершился на загрузке/запуске (юнит {unit} не active)")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as response:
                body = response.read().decode("utf-8", "replace").strip()
            if response.status == 200 and (not body or '"ok"' in body or '"status"' in body):
                return round(time.perf_counter() - started, 2)
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"движок не ответил на /health за {timeout_s} с")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--prompt-tokens", default="512,4096,16384")
    parser.add_argument("--prompt-file", action="append", default=None,
                        help="файл промпта (можно указать несколько): вместо "
                             "синтетических промптов --prompt-tokens гоняется его "
                             "содержимое (корпус testdata/); warmup остаётся синтетическим")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--concurrency-prompt-tokens", type=int, default=4096)
    parser.add_argument("--concurrency-max-tokens", type=int, default=64)
    parser.add_argument("--health-timeout", type=int, default=900)
    parser.add_argument("--unit", help="имя юнита systemd для замера RAM процесса движка")
    parser.add_argument("--gpus", help="индексы карт профиля через запятую: VRAM считается только по ним")
    parser.add_argument("--cold-start", action="store_true", help="замерить первый (холодный) запрос отдельно")
    args = parser.parse_args()

    run: dict = {"label": args.label, "base_url": args.base_url, "model": args.model}
    gpus = {int(part) for part in args.gpus.split(",") if part.strip()} if args.gpus else None
    sampler = VramSampler(unit=args.unit, gpus=gpus)
    sampler.start()
    salt = "".join(random.choices(string.ascii_lowercase, k=24))
    try:
        run["load_to_health_s"] = wait_health(args.base_url, args.health_timeout, args.unit)

        if args.cold_start:
            cold = stream_request(args.base_url, args.model, build_prompt(512, salt + "-cold"), 32)
            run["cold_first_request"] = cold

        warmup = stream_request(args.base_url, args.model, build_prompt(512, salt + "-warm"), 16)
        run["warmup"] = {key: warmup[key] for key in ("prompt_tokens", "ttft_ms", "prefill_tok_s", "decode_tok_s")}

        prefill_runs = []
        if args.prompt_file:
            for path in args.prompt_file:
                content = Path(path).read_text(encoding="utf-8")
                measured = stream_request(args.base_url, args.model, content, args.max_tokens)
                measured["prompt_file"] = str(path)
                prefill_runs.append(measured)
        else:
            for length in (int(part) for part in args.prompt_tokens.split(",") if part.strip()):
                measured = stream_request(args.base_url, args.model, build_prompt(length, f"{salt}-{length}"), args.max_tokens)
                measured["target_prompt_tokens"] = length
                prefill_runs.append(measured)
        run["prefill_runs"] = prefill_runs

        if args.concurrency > 1:
            run["concurrency_run"] = run_concurrent(
                args.base_url, args.model,
                build_prompt(args.concurrency_prompt_tokens, f"{salt}-conc"),
                args.concurrency_max_tokens, args.concurrency,
            )
    finally:
        time.sleep(0.5)
        sampler.stop()
        sampler.join(timeout=2)
        run["peak_vram_mib_total"] = sampler.peak_mib
        run["peak_vram_mib_per_gpu"] = sampler.per_gpu_peak
        run["peak_ram_mib_process"] = sampler.peak_ram_mib or None

    print(json.dumps(run, ensure_ascii=False))


if __name__ == "__main__":
    main()
