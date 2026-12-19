#!/usr/bin/env python3
"""Единая точка входа бенчмарка: логи, замеры, отчёты — всё пишут скрипты.

    python3 scripts/bench.py                 # прогнать всё, что ещё не измерено
    python3 scripts/bench.py --only a,b      # только перечисленные профили
    python3 scripts/bench.py --force a       # перезапустить профиль заново
    python3 scripts/bench.py --status        # ничего не запускать, только отчёты

Что делается само, без ручных шагов:
  * собирается манифест профилей (scripts/manifest.py);
  * снимаются «осиротевшие» юниты моделей от прерванного прогона (держат VRAM);
  * каждый профиль поднимается в своём транзиентном юните systemd, замеряется,
    гасится; сырые метрики кладутся в results/<label>.json;
  * логи пишутся файлами: logs/bench.log (ход прогона), logs/<label>.log
    (вывод движка), logs/<label>.measure.log (вывод замера);
  * после каждого профиля пересобираются bench.md и task.md.

Пути к движкам и параметры замера берутся из bench.config.json. Профиль с полем
base_url замеряет уже запущенный OpenAI-совместимый сервер без перезапуска.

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
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
LOCK = ROOT / ".bench.lock"

# Движки семейства vLLM: у каждого свой venv, но аргументы командной строки
# и переменные окружения совпадают (разница только в версии стека).
VLLM_ENGINES = ("vllm", "vllm-exl3")

# Шим для загрузки больших (> свободной RAM) shard'ов safetensors: ядро с
# vm.overcommit_memory=0 отказывает safetensors в его приватно-записываемом
# mmap. См. scripts/fix_rw_mmap.c. Подключается ко всем vLLM-движкам.
RW_MMAP_FIX = ROOT / "scripts" / "fix_rw_mmap.so"


def log(message: str) -> None:
    """Единый журнал прогона: и в консоль, и в файл (дописывается)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (LOGS / "bench.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_bench_config() -> dict:
    return json.loads((ROOT / "bench.config.json").read_text(encoding="utf-8"))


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
    for key in ("llama_args", "vllm_args", "tabby_args", "gpu_ids", "base_url"):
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


def resolve_binary(raw: str) -> str:
    if not raw:
        raise ValueError("не задан путь к движку в bench.config.json (секция engines)")
    if os.path.isabs(raw):
        if not os.path.isfile(raw):
            raise FileNotFoundError(f"бинарник движка не найден: {raw}")
        return raw
    found = shutil.which(raw)
    if not found:
        raise FileNotFoundError(f"бинарник {raw!r} не найден в PATH")
    return found


def engine_binary(bench_cfg: dict, profile: dict) -> str:
    engines = bench_cfg.get("engines") or {}
    backend = profile.get("backend", "cuda")
    raw = engines.get(f"llamacpp-{backend}") or engines.get("llamacpp")
    return resolve_binary(raw)


def venv_of(binary: str) -> pathlib.Path | None:
    path = pathlib.Path(binary).resolve()
    return path.parent.parent if path.parent.name == "bin" else None


def vllm_env(venv: pathlib.Path | None) -> dict[str, str]:
    """Окружение для vLLM: PATH на venv, отключённый flashinfer-сэмплер,
    библиотеки libnvrtc и nvcc из пакета nvidia/cu* внутри venv (иначе JIT
    flashinfer и FP8-ядер может взять несовместимый системный nvcc)."""
    base_path = os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    env = {
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if venv is None:
        return env
    path_parts = [str(venv / "bin")]
    lib_parts: list[str] = []
    site_packages = next(venv.glob("lib/python*/site-packages"), None)
    if site_packages:
        for cuda_home in sorted(site_packages.glob("nvidia/cu*")):
            if (cuda_home / "bin").is_dir():
                path_parts.insert(0, str(cuda_home / "bin"))
                env.setdefault("CUDA_HOME", str(cuda_home))
            lib_parts.extend(str(lib) for lib in sorted(cuda_home.glob("*/lib")) if lib.is_dir())
    if lib_parts:
        existing = os.environ.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = ":".join([*lib_parts, *([existing] if existing else [])])
    env["PATH"] = ":".join([*path_parts, base_path])
    return env


def tabbyapi_env(venv: pathlib.Path | None) -> dict[str, str]:
    """Окружение TabbyAPI: PATH на venv (сервер зовёт bare `ninja` при JIT и
    tensor-parallel через дочерние процессы), токен-файлы не нужны
    (--disable-auth)."""
    base_path = os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    return {
        "PATH": f"{venv}/bin:{base_path}" if venv else base_path,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def engine_args(config: dict, port: int, bench_cfg: dict | None = None) -> list[str]:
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
        server_dir = pathlib.Path((bench_cfg or load_bench_config())["engines"]["tabbyapi"]).resolve().parent
        args = [
            str(server_dir / "main.py"),
            "--host", "127.0.0.1", "--port", str(port),
            "--model-name", config["model"],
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


def measure_command(base_url: str, model: str, label: str, gpu_ids: str,
                    runtime: dict, unit: str | None, extra_measure_args: list[str]) -> list[str]:
    return [
        sys.executable, str(ROOT / "scripts/measure.py"),
        "--base-url", base_url,
        "--model", model, "--label", label,
        *(["--unit", unit] if unit else []),
        "--prompt-tokens", str(runtime["prompt_tokens"]),
        "--max-tokens", str(runtime["max_tokens"]),
        "--concurrency", str(runtime["concurrency"]),
        "--concurrency-prompt-tokens", str(runtime.get("concurrency_prompt_tokens", 4096)),
        "--concurrency-max-tokens", str(runtime.get("concurrency_max_tokens", 64)),
        "--health-timeout", str(runtime.get("health_timeout_s", 1800)),
        *(["--gpus", gpu_ids] if gpu_ids else []),
        *extra_measure_args,
    ]


def run_external_profile(config: dict, extra_measure_args: list[str]) -> int:
    """Профиль с base_url: замеряет уже запущенный OpenAI-совместимый сервер,
    не запуская и не останавливая его."""
    import urllib.request

    label = config["label"]
    engine = config.get("engine", "external")
    base_url = config["base_url"].rstrip("/")
    gpu_ids = ",".join(str(index) for index in (config.get("gpu_ids") or []))
    engine_log = LOGS / f"{label}.log"
    measure_log = LOGS / f"{label}.measure.log"
    result_path = RESULTS / f"{label}.json"
    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)

    model_name = config.get("model_name")
    if not model_name:
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=30) as response:
            model_name = json.loads(response.read())["data"][0]["id"]

    log(f"замер {label}: внешний сервер {base_url} (модель {model_name})")
    with measure_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}\n")
        measure = subprocess.run(
            measure_command(base_url, model_name, label, gpu_ids,
                            load_bench_config()["runtime"], None, extra_measure_args),
            stdout=subprocess.PIPE, stderr=handle, text=True,
        )
    return save_result(config, engine, measure, engine_log, measure_log, result_path)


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
            "model_path": config.get("model") or config.get("base_url"),
            "params": config,
            "measure_status": 0 if measured_ok else 1,
            "log": str(engine_log),
            "measure_log": str(measure_log),
            **data,
            **(extra_record or {}),
        }
    else:
        record = {
            "label": label, "engine": engine, "model_path": config.get("model") or config.get("base_url"),
            "params": config, "measure_status": measure.returncode or 1,
            "log": str(engine_log), "measure_log": str(measure_log),
        }
    result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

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
    if config.get("base_url"):
        return run_external_profile(config, extra_measure_args)
    bench_cfg = load_bench_config()
    label = config["label"]
    unit = "bench-" + "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in label)
    engine = config.get("engine", "llamacpp")
    venv: pathlib.Path | None = None
    if engine in VLLM_ENGINES:
        program = resolve_binary((bench_cfg.get("engines") or {}).get(engine)
                                 or (bench_cfg.get("engines") or {}).get("vllm"))
        venv = venv_of(program)
    elif engine == "tabbyapi":
        server = pathlib.Path(resolve_binary(bench_cfg["engines"]["tabbyapi"]))
        venv = venv_of(str(server.parent / "venv" / "bin" / "python3"))
        program = str(venv / "bin" / "python3") if venv else sys.executable
    else:
        program = engine_binary(bench_cfg, config)
    gpu_ids = ",".join(str(index) for index in (config.get("gpu_ids") or []))
    engine_log = LOGS / f"{label}.log"
    measure_log = LOGS / f"{label}.measure.log"
    result_path = RESULTS / f"{label}.json"
    args = engine_args(config, port, bench_cfg)

    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path.unlink(missing_ok=True)

    log(f"запуск {label}: {engine}, GPU {gpu_ids or 'CPU'}, порт {port}")
    with engine_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {label}: {program} {' '.join(args)}\n")
    env = {"CUDA_VISIBLE_DEVICES": gpu_ids}
    if engine in VLLM_ENGINES:
        env.update(vllm_env(venv))
    elif engine == "tabbyapi":
        env.update(tabbyapi_env(venv))
    if engine in VLLM_ENGINES and RW_MMAP_FIX.exists():
        env["LD_PRELOAD"] = str(RW_MMAP_FIX)
    workdir = [f"--working-directory={pathlib.Path(bench_cfg['engines']['tabbyapi']).resolve().parent}"] \
        if engine == "tabbyapi" else []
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
            measure_command(f"http://127.0.0.1:{port}", label, label, gpu_ids,
                            bench_cfg["runtime"], unit, extra_measure_args),
            stdout=subprocess.PIPE, stderr=handle, text=True,
        )

    subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    time.sleep(float(bench_cfg["runtime"].get("settle_s", 3)))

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
            args.port = int(load_bench_config()["runtime"]["port"])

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
