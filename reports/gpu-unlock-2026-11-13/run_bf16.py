#!/usr/bin/env python3
"""Замер профиля vllm-qwen38-27b-3gpu для отчёта gpu-unlock, без записи в results/.

Движок запускается так же, как в bench.py (тот же юнит, venv, окружение и
аргументы из манифеста). Модели лаунчера на этих картах на время замера
останавливаются через оркестратор и потом запускаются обратно.

  run_bf16.py start          остановить inference лаунчера, поднять vLLM, дождаться готовности
  run_bf16.py measure <tag>  2 прогона measure.py -> raw-bf16/<tag>-runN.json (+ power.csv)
  run_bf16.py stop           погасить vLLM, вернуть inference лаунчера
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

LABEL = "vllm-qwen38-27b-3gpu"
PORT = 25200
UNIT = "bench-" + LABEL
OUT = pathlib.Path(__file__).resolve().parent / "raw-bf16"
STATE = OUT / "launcher-stopped.json"
LAUNCHER = {
    "aa79d2e9-dee8-4639-afa9-1e6b88d492ff": "qwen38-vllm-ultrafast",
    "b05ea6dc-32a4-441e-9e85-5f548ad5df4d": "qwen38-ninfer",
}


def profile() -> dict:
    return next(p for p in bench.load_manifest() if p["label"] == LABEL)


def start() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stopped = []
    for inference_id, name in LAUNCHER.items():
        status = bench.launcher_api("GET", f"/inferences/{inference_id}/status").get("status")
        if status != "stopped":
            print(f"останавливаю {name} ({status})", flush=True)
            bench.launcher_api("POST", f"/inferences/{inference_id}/stop")
            print(f"  -> {bench.launcher_wait(inference_id, 'stopped', 300)}", flush=True)
            stopped.append(inference_id)
    if not STATE.exists():
        STATE.write_text(json.dumps(stopped))
    time.sleep(3)

    config = profile()
    gpu_ids = ",".join(str(i) for i in config["gpu_ids"])
    env = {"CUDA_VISIBLE_DEVICES": gpu_ids, **bench.vllm_env(bench.VLLM_VENV)}
    if bench.RW_MMAP_FIX.exists():
        env["LD_PRELOAD"] = str(bench.RW_MMAP_FIX)
    engine_log = OUT / "engine.log"
    args = bench.engine_args(config, PORT)
    with engine_log.open("a") as handle:
        handle.write(f"\n===== {time.strftime('%F %T')} {bench.VLLM_VENV}/bin/vllm {' '.join(args)}\n")
    subprocess.run(
        ["systemd-run", "--user", "--unit", UNIT, "--collect",
         *(f"--setenv={k}={v}" for k, v in env.items()),
         f"--property=StandardOutput=append:{engine_log}",
         f"--property=StandardError=append:{engine_log}",
         f"{bench.VLLM_VENV}/bin/vllm", *args],
        check=True,
    )
    started = time.monotonic()
    while time.monotonic() - started < 1800:
        active = subprocess.run(["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True).stdout.strip()
        if active not in ("active", "activating"):
            sys.exit(f"юнит {UNIT} упал ({active}), см. {engine_log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as response:
                if response.status == 200:
                    print(f"готов за {time.monotonic() - started:.0f} с", flush=True)
                    return
        except Exception:
            pass
        time.sleep(5)
    sys.exit("не дождался готовности")


def measure(tag: str) -> None:
    config = profile()
    gpu_ids = ",".join(str(i) for i in config["gpu_ids"])
    sampler = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,index,power.draw,clocks.sm,power.limit",
         "--format=csv,noheader", "-lms", "500"],
        stdout=(OUT / f"{tag}-power.csv").open("w"),
    )
    try:
        for run in (1, 2):
            with (OUT / f"{tag}-run{run}.err").open("w") as err:
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/measure.py"),
                     "--base-url", f"http://127.0.0.1:{PORT}", "--model", LABEL, "--label", LABEL,
                     "--unit", UNIT, "--gpus", gpu_ids],
                    stdout=subprocess.PIPE, stderr=err, text=True,
                )
            (OUT / f"{tag}-run{run}.json").write_text(result.stdout)
            print(f"{tag} run{run}: exit {result.returncode}", flush=True)
    finally:
        sampler.terminate()


def stop() -> None:
    subprocess.run(["systemctl", "--user", "stop", UNIT])
    subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True)
    time.sleep(3)
    for inference_id in json.loads(STATE.read_text()) if STATE.exists() else []:
        print(f"запускаю {LAUNCHER[inference_id]}", flush=True)
        bench.launcher_api("POST", f"/inferences/{inference_id}/start")
    STATE.unlink(missing_ok=True)


if __name__ == "__main__":
    {"start": lambda: start(), "measure": lambda: measure(sys.argv[2]), "stop": lambda: stop()}[sys.argv[1]]()
