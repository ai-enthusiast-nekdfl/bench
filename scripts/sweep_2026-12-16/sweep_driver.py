#!/usr/bin/env python3
"""Драйвер свип-теста «окно контекста × глубина промпта».

Восстановление утраченного оригинального драйвера (winsweep_driver3.py):
поведение реконструировано по артефактам эталонного прогона 2026-12-16
(driver.log, results.jsonl, engine-логи) и задокументировано в
model-context-sweep-test.md §3–4. Канон правил — runbook, этот скрипт —
исполнение.

Один прогон = одна глубина одного окна. На каждое окно:
  свежий запуск движка → /health ready → warmup-гейт (2 подряд разминки
  ≥ порога) → последовательные запросы глубин → остановка движка.
Опционально (--verify) — верификационный перезапуск окна и повтор p2k
(отдельный файл results_verify.jsonl и w<tag>.verify.engine.log).

Артефакты в --out-dir:
  results.jsonl        схема — runbook §4.1 (24 поля, gpu<N>_* — динамические
                       по --monitor-gpus)
  results_verify.jsonl те же поля, прогоны --verify
  driver.log           ход прогона, формат — runbook §4.2
  w<tag>.engine.log    stdout/stderr движка (окно)
  w<tag>.verify.engine.log  то же для верификационного перезапуска
  environment.json     автосборка окружения: ОС, ядро, драйвер NVIDIA, CUDA,
                       Python, версия движка, путь к модели, RAM хоста —
                       в отчёт по правилу runbook §5 (окружение и патчи)

Пример (эталонная конфигурация):
  python3 scripts/sweep_2026-12-16/sweep_driver.py \
    --engine-bin /path/to/ninfer-serve \
    --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090 \
    --gpu 2 --out-dir reports/my-sweep-<date> --verify \
    --windows "200k:204800:20013,400k:409600:20034,600k:614400:20035,800k:819200:20036,1m:1048576:20037" \
    --monitor-gpus 0,3

Замечания для переноса на другой движок/модель (runbook §7):
  * меняются --engine-bin, --model, --gpu, --extra-flags, --window-flags и
    пороги; методика, корпус (testdata/) и состав прогонов — постоянные;
  * ключи серверных timings (prompt_ms, predicted_per_second, draft_n,
    draft_accepted, cache_n) маппятся с фолбэками — на первом прогоне сверь
    их с ответом своего движка (строка debug печатает ключи timings);
  * движок обязан отдать OpenAI /v1/chat/completions (stream + usage) и
    /health; серверные timings — в chunks SSE (поле timings) или не
    возвращаются (тогда prefill/decode берутся клиентски, с пометкой).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from measure import stream_request  # noqa: E402  (SSE-замер, temperature 0)

DEFAULT_WINDOWS = "200k:204800,400k:409600,600k:614400,800k:819200,1m:1048576"
DEFAULT_DEPTH_FILES = "p2k:1950,p200k:199304,p400k:399937,p600k:599869,p800k:799825,p996k:996436"
DEFAULT_EXTRA_FLAGS = (
    "--kv-dtype int8 --spec mtp --draft-tokens 3 --ngram-ram-mib auto "
    "--partial-ram-residency --prefill-cpu-share 0.4 --host-context-mib 2560 "
    "--max-concurrency 1 --prefill-chunk 4096 --mtp-joint-acceptance "
    "--gdn-async-commit --shared-expert-stream --gdn-head-map"
)
DEFAULT_WINDOW_FLAGS = "--max-context {tokens} --kv-capacity {tokens}"

_current_proc: subprocess.Popen | None = None


def log(driver_log: Path, text: str) -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')} {text}"
    with open(driver_log, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1024 / 1024, 1)
    return -1.0


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def collect_environment(engine_bin: str, model: str) -> dict:
    env: dict = {"collected_at": now_iso()}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                env["os"] = line.split("=", 1)[1].strip('"')
    except OSError:
        env["os"] = None
    env["kernel"] = platform.release()
    env["python"] = platform.python_version()
    try:
        memtotal = [int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()
                    if l.startswith("MemTotal:")][0]
        env["host_ram_gib"] = round(memtotal / 1024 / 1024, 1)
    except (OSError, IndexError):
        env["host_ram_gib"] = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout
        env["gpus"] = [dict(zip(("index", "name", "driver_version", "memory_total_mib"),
                                (p.strip() for p in line.split(","))))
                       for line in out.strip().splitlines() if line]
        header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15).stdout
        match = re.search(r"CUDA Version:\s*([\d.]+)", header)
        env["cuda_version"] = match.group(1) if match else None
    except (OSError, subprocess.SubprocessError):
        env["gpus"] = None
        env["cuda_version"] = None
    try:
        env["engine_version"] = subprocess.run([engine_bin, "--version"],
                                               capture_output=True, text=True, timeout=60
                                               ).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        env["engine_version"] = None
    env["engine_bin"] = str(engine_bin)
    env["model"] = str(model)
    return env


class GpuSampler(threading.Thread):
    """Пик memory.used и максимум utilization.gpu по картам за окно замера."""

    def __init__(self, gpus: set[int], interval: float = 0.5):
        super().__init__(daemon=True)
        self.gpus = gpus
        self.interval = interval
        self._stop_event = threading.Event()
        self.peak_used: dict[int, int] = {}
        self.max_util: dict[int, int] = {}

    def run(self):
        while not self._stop_event.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 3:
                        continue
                    idx, used, util = int(parts[0]), int(parts[1]), int(parts[2])
                    if idx in self.gpus:
                        self.peak_used[idx] = max(self.peak_used.get(idx, 0), used)
                        self.max_util[idx] = max(self.max_util.get(idx, 0), util)
            except Exception:
                pass
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=3)


def first(timings: dict, *keys):
    for key in keys:
        value = timings.get(key)
        if value is not None:
            return value
    return None


def build_row(m: dict, timings: dict, sampler: GpuSampler, gpu: int,
              monitor_gpus: list[int], tag: str, window: int, depth: str,
              prompt_file: str, load_s: float) -> dict:
    prompt_tokens = m["prompt_tokens"]
    prompt_ms = first(timings, "prompt_ms")
    prefill_server = None
    if prompt_ms and prompt_tokens:
        prefill_server = round(prompt_tokens / (float(prompt_ms) / 1000), 6)
    elif m.get("prefill_tok_s") is not None:
        prefill_server = m["prefill_tok_s"]
    decode_server = first(timings, "predicted_per_second", "decode_per_second",
                          "generation_per_second")
    row = {
        "ts": now_iso(),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": m.get("cached_tokens"),
        "completion_tokens": m["completion_tokens"],
        "ttft_client_s": round(m["ttft_ms"] / 1000, 3) if m.get("ttft_ms") is not None else None,
        "wall_s": round(m["e2e_ms"] / 1000, 2) if m.get("e2e_ms") is not None else None,
        "decode_tps_method": m.get("decode_tok_s"),
        "gpu_peak_mib": sampler.peak_used.get(gpu),
        "ram_avail_gib": mem_available_gib(),
        "loadavg1": round(os.getloadavg()[0], 2),
        "prompt_ms": round(float(prompt_ms), 6) if prompt_ms else None,
        "prefill_tps_server": prefill_server,
        "decode_tps_server": round(float(decode_server), 6) if decode_server else m.get("decode_tok_s"),
        "draft_n": first(timings, "draft_n", "drafted_tokens", "draft_tokens"),
        "draft_accepted": first(timings, "draft_accepted", "accepted_tokens", "accepted_draft_tokens"),
        "cache_n": first(timings, "cache_n", "cached_n"),
        "window_tag": f"w{tag}",
        "window": window,
        "depth": depth,
        "prompt_file": str(prompt_file),
        "load_s": load_s,
    }
    for g in monitor_gpus:
        if g in sampler.peak_used:
            row[f"gpu{g}_used_mib"] = sampler.peak_used[g]
        if g in sampler.max_util:
            row[f"gpu{g}_util_max_pct"] = sampler.max_util[g]
    return row


def engine_cmd(args, port: int, model_id: str, tokens: int) -> list[str]:
    window_flags = args.window_flags.format(tokens=tokens).split()
    extra_flags = args.extra_flags.split()
    return ([args.engine_bin, args.model, "--host", "0.0.0.0", "--port", str(port),
              "--model-id", model_id] + window_flags + extra_flags)


def start_engine(args, port: int, model_id: str, tokens: int, log_path: Path,
                 driver_log: Path, tag: str):
    global _current_proc
    if not port_free(port):
        log(driver_log, f"{tag}: start failed — порт {port} занят посторонним процессом")
        return None
    cmd = engine_cmd(args, port, model_id, tokens)
    log(driver_log, f"=== w{tag} (window {tokens}, port {port}) start ===")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True, cwd=str(args.out_dir))
    _current_proc = proc
    return proc


def wait_ready(args, port: int, proc: subprocess.Popen, log_path: Path,
               driver_log: Path, tag: str) -> float | None:
    started = time.perf_counter()
    base = f"http://127.0.0.1:{port}"
    while time.perf_counter() - started < args.load_timeout:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace").splitlines()[-5:]
            log(driver_log, f"w{tag}: движок завершился на загрузке (rc={proc.returncode}): "
                            + " | ".join(t[:160] for t in tail))
            return None
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=3) as resp:
                if resp.status == 200:
                    return round(time.perf_counter() - started, 1)
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(2.0)
    log(driver_log, f"w{tag}: движок не ответил на /health за {args.load_timeout} с")
    return None


def stop_engine(proc: subprocess.Popen | None, driver_log: Path, tag: str,
                log_path: Path) -> float:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            for _ in range(60):
                if proc.poll() is not None:
                    break
                time.sleep(1.0)
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=30)
        except (ProcessLookupError, OSError):
            pass
    lines = sum(1 for _ in open(log_path, errors="replace")) if log_path.exists() else 0
    ram = mem_available_gib()
    log(driver_log, f"=== w{tag} stopped, {lines} engine log lines, ram_avail {ram} GiB ===")
    return ram


def warmup_gate(args, port: int, model_id: str, warmup_prompt: str,
                driver_log: Path, tag: str) -> bool:
    ok_streak = 0
    attempt = 0
    while attempt < args.warmup_attempts and ok_streak < 2:
        attempt += 1
        try:
            m = stream_request(f"http://127.0.0.1:{port}", model_id, warmup_prompt,
                               args.warmup_tokens)
        except Exception as error:  # noqa: BLE001
            log(driver_log, f"w{tag}: warmup #{attempt} ошибка: {error}")
            ok_streak = 0
            time.sleep(args.warmup_sleep)
            continue
        decode = m.get("decode_tok_s")
        passed = decode is not None and decode >= args.warmup_threshold
        log(driver_log, f"w{tag}: warmup #{attempt} decode {decode} tok/s "
                        f"(порог {args.warmup_threshold:g}) {'✓' if passed else '✗'}")
        ok_streak = ok_streak + 1 if passed else 0
        if not passed:
            time.sleep(args.warmup_sleep)
    if ok_streak < 2:
        log(driver_log, f"w{tag}: warmup-гейт не пройден — окно пропущено")
        return False
    return True


def run_request(args, port: int, model_id: str, prompt: str, max_tokens: int,
                gpu: int, monitor_gpus: list[int], tag: str, window: int,
                depth: str, prompt_file: Path, load_s: float,
                results_file: Path, driver_log: Path) -> dict | None:
    last_error = ""
    for attempt in range(args.retries + 1):
        sampler = GpuSampler({gpu, *monitor_gpus})
        sampler.start()
        try:
            m = stream_request(f"http://127.0.0.1:{port}", model_id, prompt, max_tokens)
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {error}"
            sampler.stop()
            log(driver_log, f"w{tag}/{depth}: попытка {attempt + 1} — ошибка {last_error}")
            time.sleep(args.retry_sleep)
            continue
        finally:
            pass
        sampler.stop()
        if sampler.peak_used.get(gpu) is None:
            last_error = "sampler не снял пик VRAM (nvidia-smi недоступен?)"
            log(driver_log, f"w{tag}/{depth}: {last_error}")
            continue
        timings = m.get("engine_timings") or {}
        if attempt == 0:
            print(f"[debug] w{tag}/{depth} engine timings keys: {sorted(timings)}",
                  file=sys.stderr)
        row = build_row(m, timings, sampler, gpu, monitor_gpus, tag, window, depth,
                        prompt_file, load_s)
        with open(results_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(driver_log,
            f"w{tag}/{depth}: pt={row['prompt_tokens']} ct={row['completion_tokens']} "
            f"ttft={row['ttft_client_s']} prefill={row['prefill_tps_server']} "
            f"decode_srv={row['decode_tps_server']} decode_m={row['decode_tps_method']} "
            f"wall={row['wall_s']} ram={row['ram_avail_gib']} err=")
        if row.get("cached_tokens"):
            log(driver_log, f"w{tag}/{depth}: ВНИМАНИЕ cached_tokens="
                            f"{row['cached_tokens']} ≠ 0 — прогон с кэш-хитом, аномалия")
        return row
    log(driver_log, f"w{tag}/{depth}: прогон не выполнен — {last_error}")
    return None


def parse_windows(spec: str, port_base: int) -> list[tuple[str, int, int]]:
    windows = []
    for i, part in enumerate(p for p in spec.split(",") if p.strip()):
        fields = part.strip().split(":")
        if len(fields) < 2:
            raise SystemExit(f"--windows: неверный формат '{part}' (ожидается tag:tokens[:port])")
        tag, tokens = fields[0], int(fields[1])
        port = int(fields[2]) if len(fields) > 2 else port_base + i
        windows.append((tag, tokens, port))
    return windows


def parse_depths(spec: str) -> list[tuple[str, int]]:
    depths = []
    for part in spec.split(","):
        if not part.strip():
            continue
        tag, tokens = part.strip().split(":")
        depths.append((tag, int(tokens)))
    return depths


def select_depths(windows, depths):
    """Набор глубин окна: {p2k, своя глубина} (runbook §3); если своей нет —
    все помещающиеся (эталон: у окна 1M нет p1m, поэтому он гонял весь набор)."""
    plan = []
    for tag, tokens, port in windows:
        own = [d for d in depths if d[0][1:] == tag and d[1] <= tokens]
        if own:
            picked = [d for d in depths if d[0] == "p2k" and d[1] <= tokens] + own
        else:
            picked = [d for d in depths if d[1] <= tokens]
        if not picked:
            raise SystemExit(f"окно w{tag}: не выбрана ни одна глубина")
        plan.append((tag, tokens, port, picked))
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description="Драйвер свипа окно×глубина (runbook §3–4)")
    parser.add_argument("--engine-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", type=int, required=True, help="индекс тестируемой GPU")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--windows", default=DEFAULT_WINDOWS)
    parser.add_argument("--port-base", type=int, default=20013)
    parser.add_argument("--window-flags", default=DEFAULT_WINDOW_FLAGS)
    parser.add_argument("--extra-flags", default=DEFAULT_EXTRA_FLAGS)
    parser.add_argument("--testdata-dir", type=Path,
                        default=SCRIPTS.parent / "testdata")
    parser.add_argument("--depth-files", default=DEFAULT_DEPTH_FILES,
                        help="tag:токены через запятую; файл = <testdata>/<tag>.txt")
    parser.add_argument("--model-id-prefix", default="eva-ninfer-sweep")
    parser.add_argument("--monitor-gpus", default="",
                        help="индексы смежных GPU через запятую (поле gpu<N>_*)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--warmup-threshold", type=float, default=150.0)
    parser.add_argument("--warmup-file", default="p2k.txt")
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument("--warmup-attempts", type=int, default=8)
    parser.add_argument("--warmup-sleep", type=int, default=60)
    parser.add_argument("--load-timeout", type=int, default=1800)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--retry-sleep", type=int, default=30)
    parser.add_argument("--verify", action="store_true",
                        help="верификационный перезапуск каждого окна с повтором p2k")
    parser.add_argument("--verify-depth", default="p2k")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    driver_log = args.out_dir / "driver.log"
    results_file = args.out_dir / "results.jsonl"
    results_verify_file = args.out_dir / "results_verify.jsonl"
    windows = parse_windows(args.windows, args.port_base)
    depths = parse_depths(args.depth_files)
    monitor_gpus = [int(p) for p in args.monitor_gpus.split(",") if p.strip()]

    missing = [t for t, _ in depths if not (args.testdata_dir / f"{t}.txt").exists()]
    if missing:
        raise SystemExit(f"нет файлов промптов в {args.testdata_dir}: {missing}")

    env = collect_environment(args.engine_bin, args.model)
    (args.out_dir / "environment.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")

    plan = select_depths(windows, depths)
    for tag, tokens, port, picked in plan:
        print(f"окно w{tag}: {tokens} токенов, порт {port}, глубины: "
              + ", ".join(f"{d[0]}({d[1]})" for d in picked))
    if args.verify:
        print("верификация: перезапуск каждого окна + повтор", args.verify_depth)
    if args.dry_run:
        return 0

    warmup_prompt = (args.testdata_dir / args.warmup_file).read_text(encoding="utf-8")
    model_id_base = f"{args.model_id_prefix}-w{{tag}}-gpu{args.gpu}"
    failures = 0

    def on_sigint(signum, frame):  # noqa: ARG001
        log(driver_log, "получен SIGINT — останавливаю движок")
        if _current_proc is not None and _current_proc.poll() is None:
            os.killpg(os.getpgid(_current_proc.pid), signal.SIGTERM)
        raise SystemExit(130)

    signal.signal(signal.SIGINT, on_sigint)

    for tag, tokens, port, picked in plan:
        model_id = model_id_base.format(tag=tag)
        proc = start_engine(args, port, model_id, tokens,
                            args.out_dir / f"w{tag}.engine.log", driver_log, tag)
        if proc is None:
            failures += 1
            continue
        load_s = wait_ready(args, port, proc, args.out_dir / f"w{tag}.engine.log",
                            driver_log, tag)
        if load_s is None:
            stop_engine(proc, driver_log, tag, args.out_dir / f"w{tag}.engine.log")
            failures += 1
            continue
        ram = mem_available_gib()
        log(driver_log, f"w{tag}: ready in {load_s}s, model {model_id}, ram_avail {ram} GiB")
        if not warmup_gate(args, port, model_id, warmup_prompt, driver_log, tag):
            stop_engine(proc, driver_log, tag, args.out_dir / f"w{tag}.engine.log")
            failures += 1
            continue
        for depth, depth_tokens in picked:
            prompt_file = args.testdata_dir / f"{depth}.txt"
            run_request(args, port, model_id, prompt_file.read_text(encoding="utf-8"),
                        args.max_tokens, args.gpu, monitor_gpus, tag, tokens, depth,
                        prompt_file, load_s, results_file, driver_log)
        stop_engine(proc, driver_log, tag, args.out_dir / f"w{tag}.engine.log")

        if args.verify:
            vlog = args.out_dir / f"w{tag}.verify.engine.log"
            proc = start_engine(args, port, model_id, tokens, vlog, driver_log,
                                f"{tag}.verify")
            if proc is None:
                failures += 1
                continue
            load_s = wait_ready(args, port, proc, vlog, driver_log, f"{tag}.verify")
            if load_s is None:
                stop_engine(proc, driver_log, f"{tag}.verify", vlog)
                failures += 1
                continue
            depth, depth_tokens = next((d for d in depths if d[0] == args.verify_depth),
                                       (args.verify_depth, 0))
            prompt_file = args.testdata_dir / f"{depth}.txt"
            run_request(args, port, model_id, prompt_file.read_text(encoding="utf-8"),
                        args.max_tokens, args.gpu, monitor_gpus, tag, tokens, depth,
                        prompt_file, load_s, results_verify_file, driver_log)
            stop_engine(proc, driver_log, f"{tag}.verify", vlog)

    log(driver_log, f"=== свип завершён: окна {len(plan)}, неуспехов {failures} ===")
    print(f"готово: {args.out_dir} (неуспехов окон: {failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
