#!/usr/bin/env python3
"""Раннер бенчмарка: читает bench.config.json, гоняет тесты по одному.

Отличия от bench.py:
  * конфигурация тестов — во внешнем файле bench.config.json, а не в коде;
  * карты под тест берутся по политике: сначала быстрые x16 (GPU1, GPU2),
    медленные x1 (GPU0, GPU3) — только когда быстрых не хватает. Проверка
    «одна линия PCIe против шестнадцати» закреплена pin_gpus;
  * результат каждого теста — отдельный файл results/<label>.json (пишется
    и при успехе, и при провале: видно, что тест отработал и почему упал);
  * упавший тест не останавливает прогон: помечается в results/skipped.json
    и очередь идёт дальше;
  * vLLM поднимается с env VLLM_USE_FLASHINFER_SAMPLER=0 и PATH с bin venv —
    без этого JIT-сборка flashinfer падает на системном nvcc 12.4;
  * каждый тест ограничен таймаутом (не висит вечно на не поднявшемся движке).

Запуск:
    python3 scripts/run_bench.py                 # все неизмеренные тесты
    python3 scripts/run_bench.py --all           # все тесты заново (--force)
    python3 scripts/run_bench.py --only a,b      # выбранные метки
    python3 scripts/run_bench.py --dry-run       # показать очередь и раскладку карт
    python3 scripts/run_bench.py --status        # только пересобрать отчёты
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = ROOT / "bench.config.json"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
LOCK = ROOT / ".bench.lock"
SKIPPED = RESULTS / "skipped.json"


def log(message: str) -> None:
    """Единый журнал прогона: консоль + logs/bench.log (дописывается)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with (LOGS / "bench.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def allocate_gpus(test: dict, hardware: dict) -> list[int]:
    """Карты под тест: pin_gpus перебивает политику, иначе x16-first.

    gpu_order задан в конфиге как [1, 2, 0, 3] — сначала быстрые x16, потом
    медленные x1. Сколько карт нужно тесту, столько и берём из этого порядка.
    Vulkan-тесты получают authored-набор: --device VulkanN привязан к
    физическим индексам, поэтому их нельзя переставлять.
    """
    pinned = test.get("pin_gpus")
    if pinned is not None:
        return list(pinned)
    count = int(test.get("gpu_count") or 0)
    if count == 0:
        return []
    if test.get("engine") == "llamacpp-vulkan" or test.get("backend") == "vulkan":
        authored = list(test.get("gpu_ids_authored") or [])
        if authored:
            return authored
    return list(hardware["gpu_order"])[:count]


def engine_argv(test: dict, gpus: list[int], port: int, config: dict) -> list[str]:
    """Полный argv движка: бинарь + аргументы профиля + host/port."""
    engine = test.get("engine", "llamacpp")
    program = config["engines"][engine]
    if engine == "vllm":
        # --served-model-name = label: vLLM иначе регистрирует модель под полным
        # путём (served_model_name=/data/.../Qwen3-4B), а замер обращается к ней
        # по метке профиля — без этого 404 "The model <label> does not exist".
        # Лаунчер стенда делает так же (plugins/vllm/.../command.py).
        argv = [
            program, "serve", "--model", test["model"],
            "--served-model-name", test["label"],
            "--host", "127.0.0.1", "--port", str(port),
        ]
        for flag, value in (test.get("vllm_args") or {}).items():
            if value is False or value is None:
                continue
            argv.append(str(flag))
            if value is not True:
                argv.append(str(value))
        return argv
    argv = [program, "-m", test["model"], "--host", "127.0.0.1", "--port", str(port)]
    for flag, value in test.get("llama_args") or []:
        argv.append(str(flag))
        if value is not True:
            argv.append(str(value))
    return argv


def unit_name(label: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in label)
    return f"bench-{safe}"


def stop_stale_units() -> None:
    """Гасит bench-* юниты предыдущего прогона: они держат VRAM."""
    listing = subprocess.run(
        ["systemctl", "--user", "list-units", "bench-*", "--all", "--plain", "--no-legend"],
        capture_output=True, text=True,
    ).stdout
    units = [line.split()[0] for line in listing.splitlines() if line.strip()]
    for unit in units:
        log(f"гашу оставшийся юнит {unit}")
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    if units:
        time.sleep(3)


def gpu_used_mib() -> dict[int, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout
    used: dict[int, int] = {}
    for line in out.strip().splitlines():
        index, value = (part.strip() for part in line.split(","))
        used[int(index)] = int(value)
    return used


def wait_gpus_free(gpus: list[int], timeout_s: int) -> bool:
    """Ждёт освобождения карт (чужой inference / хвост прошлого теста)."""
    deadline = time.time() + timeout_s
    while True:
        used = gpu_used_mib()
        busy = {index: used.get(index, 0) for index in gpus if used.get(index, 0) > 1024}
        if not busy:
            return True
        if time.time() >= deadline:
            log(f"карты всё ещё заняты: {busy} — продолжаю, но замер может быть искажён")
            return False
        time.sleep(5)


def measured_ok(test: dict, config: dict) -> bool:
    """Готов ли тест: файл результата есть, статус 0 и совпадают параметры."""
    path = RESULTS / f"{test['label']}.json"
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not (data.get("prefill_runs") and data.get("measure_status") == 0):
        return False
    stored = data.get("params") or {}
    return (
        stored.get("llama_args") == test.get("llama_args")
        and stored.get("vllm_args") == test.get("vllm_args")
        and list(stored.get("gpu_ids") or []) == allocate_gpus(test, config["hardware"])
    )


def record_skip(label: str, reason: str) -> None:
    """Дописывает провал в results/skipped.json (история переживает прогоны)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if SKIPPED.exists() and SKIPPED.stat().st_size:
        try:
            existing = json.loads(SKIPPED.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    existing.append({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": label, "reason": reason})
    SKIPPED.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")


def context_tokens(test: dict) -> int | None:
    """Контекст профиля: у llama.cpp — `-c`, у vLLM — `--max-model-len`, у TabbyAPI — `--max-seq-len`."""
    for flag, value in test.get("llama_args") or []:
        if flag == "-c":
            return int(value)
    return ((test.get("vllm_args") or {}).get("--max-model-len")
            or (test.get("tabby_args") or {}).get("--max-seq-len")
            or test.get("context"))


def prompt_lengths(test: dict, config: dict) -> str:
    """Длины промптов с учётом контекста профиля.

    Часть профилей держит контекст заведомо меньшим стандартных длин (CPU —
    8k/32k, MoE — 32k), иначе KV не влезает. Промпт длиннее контекста движок
    отвергает («exceeds the available context size»), тест падал бы не по делу.
    Поэтому из стандартного набора выбрасываем те длины, что не влезают с
    запасом на генерацию.
    """
    ctx = context_tokens(test)
    if not ctx:
        return str(config["runtime"]["prompt_tokens"])
    headroom = int(config["runtime"].get("generation_headroom_tokens", 1024))
    allowed = [int(part) for part in str(config["runtime"]["prompt_tokens"]).split(",") if part.strip()]
    fitted = [length for length in allowed if length + headroom <= ctx]
    return ",".join(str(length) for length in (fitted or [min(allowed)]))


def measure_argv(test: dict, label: str, port: int, unit: str, config: dict) -> list[str]:
    runtime = config["runtime"]
    return [
        sys.executable, str(ROOT / "scripts/measure.py"),
        "--base-url", f"http://127.0.0.1:{port}",
        "--model", label, "--label", label, "--unit", unit,
        "--prompt-tokens", prompt_lengths(test, config),
        "--max-tokens", str(runtime["max_tokens"]),
        "--concurrency", str(runtime["concurrency"]),
        "--concurrency-prompt-tokens", str(runtime["concurrency_prompt_tokens"]),
        "--concurrency-max-tokens", str(runtime["concurrency_max_tokens"]),
        "--health-timeout", str(runtime["health_timeout_s"]),
    ]


def unit_active(unit: str) -> bool:
    """Жив ли ещё юнит движка (systemd-run)."""
    result = subprocess.run(
        ["systemctl", "--user", "is-active", f"{unit}.service"],
        capture_output=True, text=True,
    )
    state = result.stdout.strip()
    # "activating" тоже считаем живым: Type=simple сразу становится active,
    # но защищаемся от краткого окна, чтобы не сработал ложный watchdog.
    return state in ("active", "activating", "reloading")


def run_measure_watched(test: dict, label: str, port: int, unit: str, config: dict, measure_log) -> tuple:
    """Запускает measure.py и следит за юнитом движка.

    Если движок умер, не дожидаясь здоровья, measure.py ждал бы весь
    health-timeout (900 с) впустую — падение vLLM на загрузке весов тому
    пример. Здесь мы ждём не больше grace-периода после смерти юнита и
    прекращаем замер сразу.

    Возвращает (returncode|None, stdout, timed_out, engine_died).
    """
    grace_s = float(config["runtime"].get("engine_dead_grace_s", 20))
    deadline = time.time() + int(config["runtime"]["test_timeout_s"])
    process = subprocess.Popen(
        measure_argv(test, label, port, unit, config),
        stdout=subprocess.PIPE, stderr=measure_log, text=True,
    )
    died_at: float | None = None
    try:
        while True:
            if process.poll() is not None:
                break
            if time.time() > deadline:
                process.kill()
                process.wait(timeout=10)
                return None, "", True, False
            if not unit_active(unit):
                # Движок завершился сам (ошибка загрузки/краш). Даём measure.py
                # короткий шанс дописать уже собранное, но не ждём health-timeout.
                if died_at is None:
                    died_at = time.time()
                elif time.time() - died_at > grace_s:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    return process.returncode, "", False, True
            time.sleep(2.0)
        output = process.stdout.read() if process.stdout else ""
        return process.returncode, output, False, False
    finally:
        if process.stdout:
            process.stdout.close()


def run_one(test: dict, config: dict) -> dict:
    """Один тест: поднять движок, замерить, погасить, записать файл результата.

    Возвращает запись результата. Никогда не бросает: любой сбой — это
    запись с measure_status != 0, чтобы прогон шёл дальше.
    """
    label = test["label"]
    runtime = config["runtime"]
    port = int(runtime["port"])
    unit = unit_name(label)
    engine = test.get("engine", "llamacpp")
    gpus = allocate_gpus(test, config["hardware"])
    engine_log = LOGS / f"{label}.log"
    measure_log = LOGS / f"{label}.measure.log"
    result_path = RESULTS / f"{label}.json"

    argv = engine_argv(test, gpus, port, config)
    env = {"CUDA_VISIBLE_DEVICES": ",".join(str(index) for index in gpus)}
    if engine == "vllm":
        env.update(config["vllm_env"])

    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)

    log(f"запуск {label}: {engine}, GPU {gpus or 'CPU'}, порт {port}")
    with engine_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}: {' '.join(argv)}\n")

    command = [
        "systemd-run", "--user", "--unit", unit, "--collect",
        *(f"--setenv={key}={value}" for key, value in env.items()),
        f"--property=StandardOutput=append:{engine_log}",
        f"--property=StandardError=append:{engine_log}",
        *argv,
    ]
    started = subprocess.run(command, capture_output=True, text=True)
    if started.returncode != 0:
        reason = f"systemd-run не сработал: {started.stderr.strip()[:200]}"
        log(f"{label}: {reason}")
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
        record = {
            "label": label, "engine": engine, "model_path": test["model"],
            "params": {**test, "gpu_ids": gpus}, "measure_status": 3,
            "status": "launch_failed", "error": reason,
            "log": str(engine_log), "measure_log": str(measure_log),
        }
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        record_skip(label, reason)
        return record

    measure = None
    measure_stdout = ""
    status = 0
    error = None
    timed_out = False
    engine_died = False
    try:
        with measure_log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}\n")
            returncode, measure_stdout, timed_out, engine_died = run_measure_watched(
                test, label, port, unit, config, handle,
            )
        measure = subprocess.CompletedProcess([], returncode if returncode is not None else 1, measure_stdout)
    except Exception as exc:  # noqa: BLE001 — сбой теста не должен ронять прогон
        status = 5
        error = f"{exc!r}"
        log(f"{label}: исключение {error}")

    if timed_out:
        status = 124
        error = f"тест превысил таймаут {runtime['test_timeout_s']} с"
        log(f"{label}: {error}")
    elif engine_died:
        status = 7
        error = f"движок завершился на загрузке/запуске, замер прерван (см. {engine_log})"
        log(f"{label}: {error}")

    # Гасим юнит при любом исходе: иначе он держит VRAM для следующего теста.
    subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    time.sleep(float(runtime["settle_s"]))

    record: dict = {
        "label": label, "engine": engine, "model_path": test["model"],
        "params": {**test, "gpu_ids": gpus},
        "log": str(engine_log), "measure_log": str(measure_log),
    }
    if measure is not None and measure.returncode == 0 and measure.stdout.strip():
        try:
            data = json.loads(measure.stdout)
        except json.JSONDecodeError as exc:
            data = {}
            status = 6
            error = f"ответ замера не JSON: {exc}"
        ok = bool(data.get("prefill_runs"))
        record.update(data)
        record["measure_status"] = 0 if ok else 1
        record["status"] = "ok" if ok else "measure_failed"
        if not ok and error is None:
            error = "замер не вернул prefill_runs"
    else:
        code = measure.returncode if measure is not None else status
        record["measure_status"] = status or code or 1
        record["status"] = "timeout" if status == 124 else ("engine_died" if status == 7 else "measure_failed")
        if error is None:
            error = f"measure.py вышел с кодом {code}, см. {measure_log}"
    if error:
        record["error"] = error
        record_skip(label, error)

    record.setdefault("measure_status", 1)
    result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    with (RESULTS / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "label": label, "engine": engine, "gpu_ids": gpus,
            "measure_status": record.get("measure_status"),
            "load_to_health_s": record.get("load_to_health_s"),
            "prefill_runs": record.get("prefill_runs"),
            "concurrency_run": record.get("concurrency_run"),
            "peak_vram_mib_total": record.get("peak_vram_mib_total"),
            "peak_ram_mib_process": record.get("peak_ram_mib_process"),
        }, ensure_ascii=False) + "\n")

    if record.get("measure_status") == 0:
        runs = record.get("prefill_runs") or []
        log(f"{label}: ok, decode {max((r.get('decode_tok_s') or 0) for r in runs):.1f} tok/s, "
            f"префилл {max((r.get('prefill_tok_s') or 0) for r in runs):.1f} tok/s, "
            f"загрузка {record.get('load_to_health_s')} с")
    else:
        log(f"{label}: ПРОПУЩЕН ({record.get('status')}): {error}")
    return record


def rebuild_reports() -> None:
    """Пересобирает bench.md и task.md по накопленным results/."""
    for script in ("report.py", "task_report.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=False)


def order_queue(tests: list[dict]) -> list[dict]:
    """Порядок очереди: цензурированные по этапам, затем нецензурированные.

    Внутри — по stage (дешёвое и показательное раньше рискованного), затем по
    метке. Исторические профили (32k) идут последними: они служат базой
    сравнения цены длинного контекста и перезамеряются только вместе со всеми
    (при чистке results/), а не в обычном до-прогоне.
    """
    return sorted(
        tests,
        key=lambda t: (
            bool(t.get("historical")),
            bool(t.get("uncensored")),
            t.get("stage", 99),
            t["label"],
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Раннер бенчмарка локальных LLM")
    parser.add_argument("--only", help="метки тестов через запятую")
    parser.add_argument("--all", action="store_true", help="перезапустить все тесты (игнорировать готовые)")
    parser.add_argument("--dry-run", action="store_true", help="показать очередь и раскладку карт, не запускать")
    parser.add_argument("--status", action="store_true", help="только пересобрать отчёты")
    parser.add_argument("--list", action="store_true", help="список тестов с состоянием")
    args = parser.parse_args()

    config = load_config()
    tests = config["tests"]

    if args.status:
        rebuild_reports()
        log("состояние: отчёты пересобраны, замеры не запускались")
        return 0

    if args.list:
        for test in tests:
            state = "готов" if measured_ok(test, config) else "нет"
            gpus = allocate_gpus(test, config["hardware"])
            note = " [историч.]" if test.get("historical") else ""
            print(f"{state:5s} {test['label']:34s} GPU {str(gpus):12s} {test.get('engine'):16s}{note}")
        return 0

    LOCK.touch()
    with LOCK.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("другой прогон уже идёт — выходим")
            return 1

        queue = order_queue(tests)
        if args.only:
            wanted = {part.strip() for part in args.only.split(",") if part.strip()}
            known = {test["label"] for test in tests}
            missing = wanted - known
            if missing:
                log(f"нет таких тестов: {', '.join(sorted(missing))}")
                return 2
            queue = [test for test in queue if test["label"] in wanted]
        if not args.all:
            queue = [test for test in queue if not measured_ok(test, config)]

        if args.dry_run:
            log(f"в очереди: {len(queue)} тестов (dry-run)")
            for test in queue:
                gpus = allocate_gpus(test, config["hardware"])
                link = "CPU" if not gpus else " × ".join("x1" if i in config["hardware"]["slow_gpus"] else "x16" for i in gpus)
                print(f"  {test['label']:34s} GPU {str(gpus):12s} {link:14s} {test.get('engine')}")
            return 0

        stop_stale_units()
        log(f"тестов в очереди: {len(queue)}")
        for index, test in enumerate(queue, start=1):
            gpus = allocate_gpus(test, config["hardware"])
            log(f"[{index}/{len(queue)}] {test['label']} (GPU {gpus or 'CPU'})")
            if gpus:
                wait_gpus_free(gpus, int(config["runtime"]["gpu_free_wait_s"]))
            try:
                run_one(test, config)
            except Exception as exc:  # noqa: BLE001 — один тест не должен ронять очередь
                log(f"{test['label']}: непойманное исключение {exc!r}")
                record_skip(test["label"], f"непойманное исключение: {exc!r}")
            rebuild_reports()

        rebuild_reports()
        if SKIPPED.exists() and SKIPPED.stat().st_size:
            try:
                skipped = json.loads(SKIPPED.read_text(encoding="utf-8"))
                log(f"прогон завершён; пропущено тестов: {len(skipped)} (см. results/skipped.json)")
            except json.JSONDecodeError:
                log("прогон завершён")
        else:
            log("прогон завершён")
    return 0


if __name__ == "__main__":
    sys.exit(main())
