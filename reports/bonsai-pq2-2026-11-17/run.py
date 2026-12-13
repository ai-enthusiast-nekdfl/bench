#!/usr/bin/env python3
"""Замеры Ternary-Bonsai-2-27B PQ2_0 и Ornith-1.5-35B-A3B для отчёта, без записи в results/.

Bonsai (GGML-тип 142) читают только tinycoder и форк PrismML llama.cpp, поэтому
профили живут здесь, а не в bench.config.json: движок форка не установлен в
/opt/eva/llm-engine, а у tinycoder health на /healthz.

Методика — scripts/measure.py без изменений, плюс реалистичный тест (эссе и
код, по 512 токенов) для профилей со спекулятивным декодированием.

  run.py                 прогнать все профили, у которых нет raw/<label>.json
  run.py <label> ...     только эти профили (перезаписывает)
  run.py --list          список профилей
"""
import json
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path("/home/nek/projects/bench")
sys.path.insert(0, str(ROOT / "scripts"))
import bench  # noqa: E402
import measure  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"
PORT = 25210

BONSAI = "/data/eva-brain/llm-launcher/models/huggingface/prism-ml/Ternary-Bonsai-2-27B-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf"
ORNITH = "/data/eva-brain/llm-launcher/models/huggingface/ornith-ai/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-Q4_K_M.gguf"
DRAFT_4B = "/data/eva-brain/llm-launcher/models/huggingface/jica98/qwen3.5-4B-super-coder/qwen3.5-4B-super-coder.Q4_0.gguf"
PRISM_BIN = HERE.parent.parent / "tinycode/build/prism-llama.cpp/build/bin"
MAIN_BIN = pathlib.Path("/opt/eva/llm-engine/llama.cpp/cuda")
EXL3_160 = "/data/eva-brain/llm-launcher/models/huggingface/turboderp/Qwen3.8-27B-exl3-SC_1.60bpw_H3"
TABBY_VENV = "/opt/eva/llm-engine/tabbyapi/venv"
TABBY_SERVER = "/opt/eva/llm-engine/tabbyapi/server"

STD = "512,4096,16384"
LONG_512K = "512,4096,16384,131072"
LONG_1M = "512,4096,16384,131072,393216"
TC = "512,1024,1536"  # tinycoder держит максимум 2048 токенов контекста

YARN = lambda scale: ["--rope-scaling", "yarn", "--rope-scale", str(scale), "--yarn-orig-ctx", "262144",
                      "--override-kv", f"qwen35.context_length=int:{262144 * scale}"]
Q8KV = ["-ctk", "q8_0", "-ctv", "q8_0"]
BASE = ["-ngl", "99", "-fa", "on", "--jinja"]

PROFILES = [
    # tinycoder — готовые inference лаунчера, запускаются через оркестратор
    dict(label="tc-bonsai-gpu2", engine="launcher", inference_id="e1456f14-60a9-458a-8ba6-b5b3a0302ac1",
         gpus="2", prompts=TC, conc_prompt=512),
    dict(label="tc-ornith-q4-gpu1", engine="launcher", inference_id="c9baac72-1b36-4570-ae11-6f96ee729910",
         gpus="1", prompts=TC, conc_prompt=512),
    # Bonsai на форке PrismML
    dict(label="prism-bonsai-256k-2gpu", engine="prism", gpus="1,2",
         args=["-m", BONSAI, "-c", "262144", "-np", "4", "-kvu"] + BASE),
    dict(label="prism-bonsai-256k-q8-1gpu", engine="prism", gpus="1",
         args=["-m", BONSAI, "-c", "262144", "-np", "4", "-kvu"] + Q8KV + BASE),
    dict(label="prism-bonsai-512k-q8-2gpu", engine="prism", gpus="1,2", prompts=LONG_512K,
         args=["-m", BONSAI, "-c", "524288", "-np", "4", "-kvu"] + Q8KV + YARN(2) + BASE),
    dict(label="prism-bonsai-1m-q8-4gpu", engine="prism", gpus="1,2,0,3", prompts=LONG_1M,
         args=["-m", BONSAI, "-c", "1048576", "-np", "1"] + Q8KV + YARN(4) + BASE),
    dict(label="prism-bonsai-256k-2gpu-draft4b", engine="prism", gpus="1,2", real=True,
         args=["-m", BONSAI, "-c", "262144", "-np", "4", "-kvu", "-md", DRAFT_4B, "-ngld", "99",
               "--spec-type", "draft-simple", "--spec-draft-n-max", "8"] + BASE),
    dict(label="prism-bonsai-256k-2gpu-draft4b-n3", engine="prism", gpus="1,2", real=True,
         args=["-m", BONSAI, "-c", "262144", "-np", "4", "-kvu", "-md", DRAFT_4B, "-ngld", "99",
               "--spec-type", "draft-simple", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.7"] + BASE),
    dict(label="prism-bonsai-256k-2gpu-ngram", engine="prism", gpus="1,2", real=True,
         args=["-m", BONSAI, "-c", "262144", "-np", "4", "-kvu", "--spec-type", "ngram-mod"] + BASE),
    # Ornith на штатном llama.cpp лаунчера
    dict(label="ll-ornith-q4-256k-2gpu", engine="main", gpus="1,2", real=True,
         args=["-m", ORNITH, "-c", "262144", "-np", "4", "-kvu"] + BASE),
    dict(label="ll-ornith-q4-256k-2gpu-mtp", engine="main", gpus="1,2", real=True,
         args=["-m", ORNITH, "-c", "262144", "-np", "4", "-kvu", "--spec-type", "draft-mtp",
               "--spec-draft-n-max", "3"] + BASE),
    dict(label="ll-ornith-q4-256k-q8-1gpu", engine="main", gpus="1", real=True,
         args=["-m", ORNITH, "-c", "262144", "-np", "4", "-kvu"] + Q8KV + BASE),
    # MTP на одной карте с 256k не влезает даже с -np 1 (rs-кеш MTP-головы ~1 ГиБ), поэтому 128k
    dict(label="ll-ornith-q4-128k-q8-1gpu-mtp", engine="main", gpus="1", real=True,
         args=["-m", ORNITH, "-c", "131072", "-np", "4", "-kvu", "-ub", "256", "--spec-type", "draft-mtp",
               "--spec-draft-n-max", "3"] + Q8KV + BASE),
    # Qwen3.8 EXL3 1.60bpw (та же модель, что в сверке с таблицей tinycoder) на TabbyAPI.
    # KV FP16 на 256k ~16 ГиБ + 9 ГиБ весов — на одну карту только с Q8-кешем.
    dict(label="tabby-qwen38-160-256k-q8-1gpu", engine="tabby", gpus="1", prompts=LONG_512K, real=True,
         args=["--max-seq-len", "262144", "--cache-mode", "Q8"]),
    dict(label="tabby-qwen38-160-256k-2gpu", engine="tabby", gpus="1,2", prompts=LONG_512K, real=True,
         args=["--max-seq-len", "262144", "--cache-mode", "FP16", "--tensor-parallel", "true"]),
    # чистая скорость движка, одна карта x16
    dict(label="llb-prism-bonsai-gpu1", engine="llama-bench", bin=PRISM_BIN, gpus="1", model=BONSAI),
    dict(label="llb-main-ornith-q4-gpu1", engine="llama-bench", bin=MAIN_BIN, gpus="1", model=ORNITH),
]

REAL_PROMPTS = {
    "essay": "Напиши эссе на русском языке (около 400 слов) о том, как изменились города "
             "за последние сто лет: транспорт, жильё, общественные пространства.",
    "code": "Напиши на Python модуль с классом LRU-кеша с TTL для каждого ключа: методы get, "
            "set, delete, очистка просроченных, потокобезопасность. Добавь docstring и "
            "несколько тестов на pytest.",
}


def sh(*cmd: str, check: bool = True) -> str:
    return subprocess.run(cmd, check=check, capture_output=True, text=True).stdout


def gpus_free(gpus: str) -> bool:
    out = sh("nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
    used = {int(i): int(m) for i, m in (line.split(",") for line in out.strip().splitlines())}
    return all(used[int(g)] < 200 for g in gpus.split(","))


class PowerLog(threading.Thread):
    def __init__(self, path: pathlib.Path):
        super().__init__(daemon=True)
        self.path, self.stop_flag = path, threading.Event()

    def run(self) -> None:
        with self.path.open("w") as f:
            f.write("ts,gpu,power_w,sm_pct,mem_mib\n")
            while not self.stop_flag.is_set():
                out = sh("nvidia-smi", "--query-gpu=index,power.draw,utilization.gpu,memory.used",
                         "--format=csv,noheader,nounits", check=False)
                ts = round(time.time(), 1)
                for line in out.strip().splitlines():
                    f.write(f"{ts},{line.replace(' ', '')}\n")
                f.flush()
                self.stop_flag.wait(1)


def wait_ok(url: str, unit: str | None, timeout: int) -> float:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if unit and not measure.unit_alive(unit):
            raise RuntimeError(f"юнит {unit} умер на загрузке")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return round(time.monotonic() - started, 1)
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(url)


def run_measure(p: dict, base: str, model: str, unit: str | None) -> dict:
    argv = ["measure.py", "--base-url", base, "--model", model, "--label", p["label"],
            "--prompt-tokens", p.get("prompts", STD), "--gpus", p["gpus"], "--health-timeout", "60",
            "--concurrency-prompt-tokens", str(p.get("conc_prompt", 4096))]
    if unit:
        argv += ["--unit", unit]
    out = RAW / f"{p['label']}.json"
    # measure.py печатает JSON в stdout; tinycoder отвечает на /healthz, а не /health
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r}); import measure\n"
            f"measure.wait_health = lambda *a, **k: 0.0\n"
            f"sys.argv = {argv!r}; measure.main()\n")
    with out.open("w") as f, (RAW / f"{p['label']}.err").open("w") as err:
        rc = subprocess.run([sys.executable, "-I", "-c", code], stdout=f, stderr=err).returncode
    if rc:
        raise RuntimeError(f"measure.py rc={rc}, см. raw/{p['label']}.err")
    return json.loads(out.read_text())


def run_real(p: dict, base: str, model: str) -> None:
    result = {}
    for name, prompt in REAL_PROMPTS.items():
        result[name] = measure.stream_request(base, model, prompt, 512)
    (RAW / f"{p['label']}.real.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


def server_profile(p: dict) -> None:
    label, unit = p["label"], "bench-" + p["label"]
    base = f"http://127.0.0.1:{PORT}"
    if p["engine"] == "launcher":
        iid = p["inference_id"]
        info = bench.launcher_api("GET", f"/inferences/{iid}")
        base = f"http://127.0.0.1:{info['port']}"
        bench.launcher_api("POST", f"/inferences/{iid}/start")
        if bench.launcher_wait(iid, "running", 900) != "running":
            raise RuntimeError("inference не запустился")
        load_s = wait_ok(base + "/healthz", None, 900)
        unit = next((line.split()[0] for line in sh("systemctl", "--user", "list-units", "--no-legend",
                     "--plain", check=False).splitlines() if iid in line), None)
        model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
    elif p["engine"] == "tabby":
        # как engine_args() в scripts/bench.py: main.py из каталога сервера, без авторизации
        cmd = ["systemd-run", "--user", "--unit", unit, "--collect", f"--working-directory={TABBY_SERVER}",
               "-E", f"CUDA_VISIBLE_DEVICES={p['gpus']}",
               "-E", f"PATH={TABBY_VENV}/bin:/usr/local/bin:/usr/bin:/bin",
               "-E", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
               "-p", f"StandardOutput=file:{RAW / (label + '.log')}", "-p", "StandardError=inherit",
               f"{TABBY_VENV}/bin/python3", f"{TABBY_SERVER}/main.py", "--host", "127.0.0.1",
               "--port", str(PORT), "--model-name", EXL3_160, "--disable-auth", "true", *p["args"]]
        (RAW / f"{label}.cmd").write_text(" ".join(cmd[cmd.index(f"{TABBY_VENV}/bin/python3"):]) + "\n")
        subprocess.run(cmd, check=True, capture_output=True)
        load_s = wait_ok(base + "/health", unit, 900)
        model = label
    else:
        bin_dir = PRISM_BIN if p["engine"] == "prism" else MAIN_BIN
        cmd = ["systemd-run", "--user", "--unit", unit, "--collect",
               "-E", f"CUDA_VISIBLE_DEVICES={p['gpus']}", "-E", f"LD_LIBRARY_PATH={bin_dir}",
               "-p", f"StandardOutput=file:{RAW / (label + '.log')}", "-p", "StandardError=inherit",
               str(bin_dir / "llama-server"), *p["args"], "-a", label,
               "--host", "127.0.0.1", "--port", str(PORT)]
        (RAW / f"{label}.cmd").write_text(" ".join(cmd[cmd.index(str(bin_dir / 'llama-server')):]) + "\n")
        subprocess.run(cmd, check=True, capture_output=True)
        load_s = wait_ok(base + "/health", unit, 900)
        model = label
    try:
        run = run_measure(p, base, model, unit)
        run["load_s"] = load_s
        (RAW / f"{label}.json").write_text(json.dumps(run, ensure_ascii=False))
        if p.get("real"):
            run_real(p, base, model)
    finally:
        if p["engine"] == "launcher":
            bench.launcher_api("POST", f"/inferences/{p['inference_id']}/stop")
            bench.launcher_wait(p["inference_id"], "stopped", 300)
        else:
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
        time.sleep(3)


def llama_bench_profile(p: dict) -> None:
    b = p["bin"]
    cmd = ["systemd-run", "--user", "--unit", "bench-" + p["label"], "--collect", "--wait", "--pipe",
           "-E", f"CUDA_VISIBLE_DEVICES={p['gpus']}", "-E", f"LD_LIBRARY_PATH={b}",
           str(b / "llama-bench"), "-m", p["model"], "-ngl", "99", "-fa", "1",
           "-p", "512", "-n", "128", "-d", "0,4096,16384,65536", "-r", "2", "-o", "json"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    (RAW / f"{p['label']}.json").write_text(res.stdout)
    (RAW / f"{p['label']}.err").write_text(res.stderr)
    if res.returncode:
        raise RuntimeError(f"llama-bench rc={res.returncode}")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    if args == ["--list"]:
        print("\n".join(p["label"] for p in PROFILES))
        return 0
    todo = [p for p in PROFILES if p["label"] in args] if args else \
        [p for p in PROFILES if not (RAW / f"{p['label']}.json").exists()
         or not (RAW / f"{p['label']}.json").read_text().strip()]
    failed = []
    for p in todo:
        label = p["label"]
        print(f"== {label}", flush=True)
        deadline = time.monotonic() + 120
        while not gpus_free(p["gpus"]) and time.monotonic() < deadline:
            time.sleep(3)
        if not gpus_free(p["gpus"]):
            print("   карты заняты, пропуск", flush=True)
            failed.append(label)
            continue
        power = PowerLog(RAW / f"{label}.power.csv")
        power.start()
        t = time.monotonic()
        try:
            (llama_bench_profile if p["engine"] == "llama-bench" else server_profile)(p)
            print(f"   ok, {time.monotonic() - t:.0f} с", flush=True)
        except Exception as e:  # noqa: BLE001 — профиль упал, идём дальше
            print(f"   FAIL: {e}", flush=True)
            (RAW / f"{label}.json").write_text("")
            failed.append(label)
        finally:
            power.stop_flag.set()
            power.join()
    print("failed:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
