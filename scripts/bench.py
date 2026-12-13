#!/usr/bin/env python3
"""Единая точка входа бенчмарка: логи, замеры, отчёты — всё пишут скрипты.

    python3 scripts/bench.py                 # прогнать всё, что ещё не измерено
    python3 scripts/bench.py --only a,b      # только перечисленные профили
    python3 scripts/bench.py --force a       # перезапустить профиль заново
    python3 scripts/bench.py --status        # ничего не запускать, только отчёты и состояние

Что делается само, без ручных шагов:
  * собирается манифест профилей (scripts/manifest.py);
  * снимаются «осиротевшие» юниты моделей от прерванного прогона (держат VRAM);
  * каждый профиль поднимается в своём транзиентном юните systemd, замеряется,
    гасится; сырые метрики кладутся в results/<label>.json;
  * логи пишутся файлами: logs/bench.log (ход прогона), logs/<label>.log
    (вывод движка), logs/<label>.measure.log (вывод замера);
  * после каждого профиля пересобираются bench.md и task.md.

Состояние прогона — только на диске (results/*.json). Поэтому прогон можно
прервать в любой момент (в том числе выключением питания) и продолжить той же
командой: неполный результат не считается готовым и будет перезамерен.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
LOCK = ROOT / ".bench.lock"


def log(message: str) -> None:
    """Единый журнал прогона: и в консоль, и в файл (дописывается)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (LOGS / "bench.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_manifest() -> list[dict]:
    subprocess.run([sys.executable, str(ROOT / "scripts/manifest.py")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    data = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    return data["profiles"] if isinstance(data, dict) else data


def measured(label: str) -> bool:
    """Профиль считается измеренным, только если в результате есть замеры запросов.

    Пустой или оборванный файл готовым не считается — такой профиль будет
    перезамерен при следующем запуске.
    """
    path = RESULTS / f"{label}.json"
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not (data.get("prefill_runs") and data.get("measure_status") == 0):
        return False
    # профиль могли перепараметризовать (контекст, карты, аргументы): старый замер
    # тогда недействителен, и профиль должен попасть в очередь заново.
    config = next((item for item in load_manifest() if item["label"] == label), None)
    if config is None:
        return False
    stored = data.get("params") or {}
    for key in ("llama_args", "vllm_args", "tabby_args", "gpu_ids", "launcher_cli_options"):
        if stored.get(key) != config.get(key):
            return False
    return True


def stop_stale_units() -> None:
    """Гасит юниты bench-* от прерванного прогона: они держат VRAM."""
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


def engine_binary(config: dict) -> str:
    return {
        "cuda": "/opt/eva/llm-engine/llama.cpp/cuda/llama-server",
        "vulkan": "/opt/eva/llm-engine/llama.cpp/vulkan/llama-server",
        "cpu": "/opt/eva/llm-engine/llama.cpp/cpu/llama-server",
    }.get(config.get("backend", "cuda"), "/opt/eva/llm-engine/llama.cpp/cuda/llama-server")


VLLM_VENV = "/opt/eva/llm-engine/vllm/venv"
EXL3_VLLM_VENV = "/opt/eva/llm-engine/exl3-vllm/venv"
TABBYAPI_VENV = "/opt/eva/llm-engine/tabbyapi/venv"
TABBYAPI_SERVER = "/opt/eva/llm-engine/tabbyapi/server"

# Движки семейства vLLM: у каждого свой venv, но аргументы командной строки
# и переменные окружения совпадают (разница только в версии стека).
VLLM_ENGINES = ("vllm", "vllm-exl3")

# Шим для загрузки больших (> свободной RAM) shard'ов safetensors: ядро с
# vm.overcommit_memory=0 отказывает safetensors в его приватно-записываемом
# mmap. См. scripts/fix_rw_mmap.c. Подключается ко всем vLLM-движкам.
RW_MMAP_FIX = ROOT / "scripts" / "fix_rw_mmap.so"


def vllm_env(venv: str) -> dict[str, str]:
    """Окружение для vLLM: PATH на venv, отключённый flashinfer-сэмплер,
    библиотеки libnvrtc из пакета nvidia/cu13 (без них JIT FP8-ядер на sm_86
    падает: failed to open libnvrtc-builtins.so.13.0). CUDA_HOME и nvcc — из
    того же пакета: без eager-режима flashinfer собирает ядра JIT'ом и иначе
    берёт системный nvcc 12.4, несовместимый с torch на cu13."""
    cuda_home = f"{venv}/lib/python3.14/site-packages/nvidia/cu13"
    return {
        "PATH": f"{cuda_home}/bin:{venv}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "CUDA_HOME": cuda_home,
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "LD_LIBRARY_PATH": f"{venv}/lib/python3.14/site-packages/nvidia/cu13/lib",
        # Аллокатор с расширяемыми сегментами: пик памяти ниже, вычисления не
        # меняются (так же запускает vLLM сам лаунчер стенда).
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def tabbyapi_env(venv: str) -> dict[str, str]:
    """Окружение TabbyAPI: PATH на venv (сервер зовёт bare `ninja` при JIT и
    tensor-parallel через дочерние процессы), токен-файлы не нужны
    (--disable-auth)."""
    return {
        "PATH": f"{venv}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def engine_args(config: dict, port: int) -> list[str]:
    """Аргументы движка из профиля. Порт и host задаются здесь, а не в манифесте."""
    engine = config.get("engine")
    if engine in VLLM_ENGINES:
        # GGUF: vLLM не читает config.json из файла .gguf, поэтому путь идёт
        # позиционным аргументом (vllm serve <file.gguf>), а не через --model.
        if config["model"].endswith(".gguf"):
            args = ["serve", config["model"], "--host", "127.0.0.1", "--port", str(port)]
        else:
            args = ["serve", "--model", config["model"], "--host", "127.0.0.1", "--port", str(port)]
        # vLLM регистрирует модель под served-model-name; замер шлёт label,
        # поэтому имя должно совпадать с ним (иначе 404 на /v1/chat/completions).
        args += ["--served-model-name", config["label"]]
        for flag, value in (config.get("vllm_args") or {}).items():
            if value is False or value is None:
                continue
            args.append(str(flag))
            if value is not True:
                args.append(str(value))
        return args
    if engine == "tabbyapi":
        # TabbyAPI запускается как каталог (main.py), а не как console_script.
        args = [
            os.path.join(TABBYAPI_SERVER, "main.py"),
            "--host", "127.0.0.1", "--port", str(port),
            "--model-name", config["model"],
            # Роутер лаунчера ходит без Authorization, а TabbyAPI по умолчанию
            # требует ключ на /v1/* — без этого флага запросы не проходят.
            "--disable-auth", "true",
        ]
        if len(config.get("gpu_ids") or []) > 1:
            args += ["--tensor-parallel", "true"]
        for flag, value in (config.get("tabby_args") or {}).items():
            if value is False or value is None:
                continue
            args.append(str(flag))
            if value is not True:
                args.append(str(value))
        return args
    args = ["-m", config["model"], "--host", "127.0.0.1", "--port", str(port)]
    for flag, value in config.get("llama_args") or []:
        args.append(str(flag))
        if value is not True:
            args.append(str(value))
    return args


LAUNCHER_SOCKET = "/run/user/1000/llm-launcher.sock"


def launcher_api(method: str, path: str) -> dict:
    """Запрос к API оркестратора llm-launcher через его unix-сокет."""
    import http.client
    import socket

    class UnixConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.connect(LAUNCHER_SOCKET)

    connection = UnixConnection("localhost", timeout=60)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        body = response.read().decode("utf-8") or "{}"
        if response.status >= 400:
            raise RuntimeError(f"{method} {path}: HTTP {response.status} {body[:300]}")
        return json.loads(body)
    finally:
        connection.close()


def launcher_wait(inference_id: str, wanted: str, timeout_s: int) -> str:
    """Ждёт статуса inference (running/stopped); возвращает последний статус."""
    deadline = time.monotonic() + timeout_s
    status = ""
    while time.monotonic() < deadline:
        status = launcher_api("GET", f"/inferences/{inference_id}/status").get("status", "")
        if status == wanted or status in ("failed", "error"):
            return status
        time.sleep(3)
    return status


def run_launcher_profile(config: dict, extra_measure_args: list[str]) -> int:
    """Профиль — готовый inference лаунчера: его запускает и гасит оркестратор.

    Так меряется ровно та конфигурация, что работает в лаунчере (движок,
    плагин, CLI профиля), а не её пересказ в аргументах бенча. Методика
    замера та же: measure.py по порту inference.
    """
    label = config["label"]
    engine = config.get("engine", "launcher")
    inference_id = config["launcher_inference_id"]
    inference = launcher_api("GET", f"/inferences/{inference_id}")
    port = inference["port"]
    gpu_ids = ",".join(str(index) for index in inference.get("gpu_ids") or [])
    engine_log = LOGS / f"{label}.log"
    measure_log = LOGS / f"{label}.measure.log"
    result_path = RESULTS / f"{label}.json"
    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)

    status = launcher_api("GET", f"/inferences/{inference_id}/status").get("status")
    if status != "stopped":
        log(f"{label}: inference {inference['slug']} в статусе {status!r}, а не stopped — не трогаю")
        return 3

    log(f"запуск {label}: inference лаунчера {inference['slug']}, GPU {gpu_ids}, порт {port}")
    started_at = time.monotonic()
    unit = launcher_api("POST", f"/inferences/{inference_id}/start").get("unit")
    command = ""
    measure = subprocess.CompletedProcess(args=[], returncode=5, stdout="")
    loaded_s = None
    try:
        status = launcher_wait(inference_id, "running", 1800)
        loaded_s = round(time.monotonic() - started_at, 1)
        if unit:
            exec_start = subprocess.run(
                ["systemctl", "--user", "show", f"{unit}.service", "-p", "ExecStart", "--value"],
                capture_output=True, text=True,
            ).stdout
            command = exec_start.split("argv[]=", 1)[-1].split(" ;", 1)[0].strip()
        with engine_log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}: {command}\n")
            for line in (launcher_api("GET", f"/inferences/{inference_id}/logs").get("lines") or [])[-400:]:
                handle.write(f"{line}\n")
        if status != "running":
            log(f"{label}: inference не поднялся (статус {status!r}), лог {engine_log}")
        else:
            base_url = f"http://127.0.0.1:{port}"
            # Имя модели у движков лаунчера своё (плагин задаёт served name) —
            # берём то, что движок сам отдаёт в /v1/models.
            import urllib.request
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=30) as response:
                model_name = json.loads(response.read())["data"][0]["id"]
            with measure_log.open("a", encoding="utf-8") as handle:
                handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label} (model {model_name})\n")
                measure = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/measure.py"),
                     "--base-url", base_url,
                     "--model", model_name, "--label", label,
                     *(["--unit", unit] if unit else []),
                     "--prompt-tokens", "512,4096,16384",
                     "--max-tokens", "128",
                     "--concurrency", "4",
                     "--health-timeout", "600",
                     *([f"--gpus={gpu_ids}"] if gpu_ids else []),
                     *extra_measure_args],
                    stdout=subprocess.PIPE, stderr=handle, text=True,
                )
    finally:
        launcher_api("POST", f"/inferences/{inference_id}/stop")
        launcher_wait(inference_id, "stopped", 300)
        time.sleep(3)

    extra_record = {"launcher_inference": inference["slug"], "launcher_command": command}
    if loaded_s is not None:
        # measure.py меряет загрузку от своего старта, а inference к этому
        # моменту уже running — загрузка здесь от команды start до running.
        extra_record["load_to_health_s"] = loaded_s
    return save_result(config, engine, measure, engine_log, measure_log, result_path, extra_record)


def save_result(config: dict, engine: str, measure: subprocess.CompletedProcess,
                engine_log: pathlib.Path, measure_log: pathlib.Path, result_path: pathlib.Path,
                extra_record: dict | None = None) -> int:
    """Записывает results/<label>.json и строку в metrics.jsonl по итогам замера."""
    label = config["label"]
    measured_ok = False
    if measure.returncode == 0 and measure.stdout.strip():
        data = json.loads(measure.stdout)
        measured_ok = bool(data.get("prefill_runs"))
        record = {
            "label": label,
            "engine": engine,
            "model_path": config["model"],
            "params": config,
            "measure_status": 0 if measured_ok else 1,
            "log": str(engine_log),
            "measure_log": str(measure_log),
            **data,
            # поля профиля лаунчера перекрывают замер (load_to_health_s — от start до running)
            **(extra_record or {}),
        }
    else:
        record = {
            "label": label, "engine": engine, "model_path": config["model"],
            "params": config, "measure_status": measure.returncode or 1,
            "log": str(engine_log), "measure_log": str(measure_log),
        }
    result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    # Строка метрик на профиль — дописывается в журнал, поэтому история
    # повторных прогонов не теряется (results/<label>.json хранит последний).
    with (RESULTS / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "label": label, "engine": engine, "params": config,
            "measure_status": record["measure_status"],
            "load_to_health_s": record.get("load_to_health_s"),
            "prefill_runs": record.get("prefill_runs"),
            "concurrency_run": record.get("concurrency_run"),
            "peak_vram_mib_total": record.get("peak_vram_mib_total"),
            "peak_ram_mib_process": record.get("peak_ram_mib_process"),
        }, ensure_ascii=False) + "\n")

    if measured_ok:
        runs = record["prefill_runs"]
        log(f"{label}: ok, decode {max((r.get('decode_tok_s') or 0) for r in runs):.1f} tok/s, "
            f"префилл {max((r.get('prefill_tok_s') or 0) for r in runs):.1f} tok/s, "
            f"загрузка {record.get('load_to_health_s')} с")
    else:
        log(f"{label}: замер не удался (код {record['measure_status']}), лог {measure_log}")
    return 0 if measured_ok else 4


def run_profile(config: dict, port: int, extra_measure_args: list[str]) -> int:
    if config.get("launcher_inference_id"):
        return run_launcher_profile(config, extra_measure_args)
    label = config["label"]
    unit = "bench-" + "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in label)
    engine = config.get("engine", "llamacpp")
    if engine == "vllm":
        program = f"{VLLM_VENV}/bin/vllm"
    elif engine == "vllm-exl3":
        program = f"{EXL3_VLLM_VENV}/bin/vllm"
    elif engine == "tabbyapi":
        program = f"{TABBYAPI_VENV}/bin/python3"
    else:
        program = engine_binary(config)
    gpu_ids = ",".join(str(index) for index in (config.get("gpu_ids") or []))
    engine_log = LOGS / f"{label}.log"
    measure_log = LOGS / f"{label}.measure.log"
    result_path = RESULTS / f"{label}.json"
    args = engine_args(config, port)

    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)  # обрыв на прошлом прогоне не должен выглядеть готовым

    log(f"запуск {label}: {engine}, GPU {gpu_ids or 'CPU'}, порт {port}")
    with engine_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}: {program} {' '.join(args)}\n")
    env = {"CUDA_VISIBLE_DEVICES": gpu_ids}
    if engine == "vllm":
        env.update(vllm_env(VLLM_VENV))
    elif engine == "vllm-exl3":
        env.update(vllm_env(EXL3_VLLM_VENV))
    elif engine == "tabbyapi":
        env.update(tabbyapi_env(TABBYAPI_VENV))
    if engine in VLLM_ENGINES and RW_MMAP_FIX.exists():
        env["LD_PRELOAD"] = str(RW_MMAP_FIX)
    # TabbyAPI ищет config.yml, шаблоны и sampler-оверрайды относительно cwd.
    workdir = [f"--working-directory={TABBYAPI_SERVER}"] if engine == "tabbyapi" else []
    command = [
        "systemd-run", "--user", "--unit", unit, "--collect", *workdir,
        *(f"--setenv={key}={value}" for key, value in env.items()),
        f"--property=StandardOutput=append:{engine_log}",
        f"--property=StandardError=append:{engine_log}",
        program, *args,
    ]
    started = subprocess.run(command, capture_output=True, text=True)
    if started.returncode != 0:
        log(f"{label}: systemd-run не сработал: {started.stderr.strip()[:200]}")
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
        return 3

    with measure_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}\n")
        measure = subprocess.run(
            [sys.executable, str(ROOT / "scripts/measure.py"),
             "--base-url", f"http://127.0.0.1:{port}",
             "--model", label, "--label", label,
             "--unit", unit,
             "--prompt-tokens", "512,4096,16384",
             "--max-tokens", "128",
             "--concurrency", "4",
             "--health-timeout", "1800",
             *([f"--gpus={gpu_ids}"] if gpu_ids else []),
             *extra_measure_args],
            stdout=subprocess.PIPE, stderr=handle, text=True,
        )

    subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    time.sleep(3)

    return save_result(config, engine, measure, engine_log, measure_log, result_path)


def rebuild_reports() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts/report.py")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/task_report.py")], cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="список label через запятую")
    parser.add_argument("--force", help="перезапустить указанный label")
    parser.add_argument("--status", action="store_true", help="только пересобрать отчёты")
    parser.add_argument("--port", type=int, default=None,
                        help="порт движка; по умолчанию берётся из bench.config.json (runtime.port)")
    parser.add_argument("--cold-start", action="store_true", help="замерять отдельно первый холодный запрос")
    args = parser.parse_args()

    LOCK.touch()
    with LOCK.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("другой прогон уже идёт — выходим")
            return 1

        configs = load_manifest()
        if args.port is None:
            args.port = int(json.loads((ROOT / "bench.config.json").read_text(encoding="utf-8"))["runtime"]["port"])

        # --status: ничего не запускать, только пересобрать отчёты по тому, что
        # уже лежит в results/. Иначе проверка состояния невольно запускала бы
        # весь прогон.
        if args.status:
            rebuild_reports()
            log("состояние: отчёты пересобраны, замеры не запускались")
            return 0

        if args.only:
            wanted = {part.strip() for part in args.only.split(",") if part.strip()}
            configs = [config for config in configs if config["label"] in wanted]
            missing = wanted - {config["label"] for config in configs}
            if missing:
                log(f"нет таких профилей: {', '.join(sorted(missing))}")
                return 2

        stop_stale_units()

        # Исторические профили (замеры до перехода на максимальный контекст) не
        # перезамеряются: они служат базой сравнения и остаются как есть.
        runnable = [config for config in configs if not config.get("historical")]
        queue = [config for config in runnable
                 if config["label"] == args.force or not measured(config["label"])]
        log(f"профилей в очереди: {len(queue)} из {len(runnable)}"
            + (f" (пропущено измеренных: {len(runnable) - len(queue)})" if len(queue) != len(runnable) else ""))

        extra = ["--cold-start"] if args.cold_start else []
        for index, config in enumerate(queue, start=1):
            log(f"[{index}/{len(queue)}] {config['label']}")
            try:
                run_profile(config, args.port, extra)
            except Exception as error:  # noqa: BLE001 — один профиль не должен ронять прогон
                log(f"{config['label']}: исключение {error!r}")
            log("пересобираю отчёты")
            rebuild_reports()

        rebuild_reports()
        log("прогон завершён")
    return 0


if __name__ == "__main__":
    sys.exit(main())
