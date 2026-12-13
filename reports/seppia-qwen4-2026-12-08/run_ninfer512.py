#!/usr/bin/env python3
"""Замер NInfer-3090 v0.25.0 с Qwen4-35B-A3B UD-IQ4_XS, окно 512k — 08.12.2026.

Вторая попытка окна 512k после seppia: та же модель (unsloth/Qwen4-35B-A3B-GGUF
UD-IQ4_XS, но в NInfer-контейнере WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090
с обновлённым MTP-драфтером от 07.12.2026), движок — NInfer-3090 v0.25.0.

Inference лаунчера `ninfer-qwen4-512k` (плагин NInfer-3090, GPU1, флаги по
карточке NInfer для Qwen4-35B-A3B UD-IQ4_XS: MTP 2 draft, INT8 KV,
--partial-ram-residency; контекст 524288 вместо измеренных 32768).
--allow-unlocked-host-memory — необходимость окружения: юниты лаунчера
наследуют RLIMIT_MEMLOCK 8 МиБ, а стенд (драйвер 595) всё равно пинует
память; флаг снимает preflight-отказ v0.25.0. Прогрев,
затем measure.py без изменений: промпты 512 / 4k / 16k / 64k / 519999,
генерация 128, temperature 0, стриминг; 4 параллельных запроса (4k, ген. 64);
эссе и код по 512 токенов; needle-512k (своё имя, со стандартными тестами не
сравнивается).

Сырьё — raw/: measure JSON, протокол, лог движка, power.csv, эссе/код, needle.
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

bench.LAUNCHER_SOCKET = "/opt/eva/llm-launcher/var/run/llm-launcher.sock"

TC_SCRIPTS = ROOT / "tinycode" / "scripts"
sys.path.insert(0, str(TC_SCRIPTS))
import protocol  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"

LABEL = "ninfer-qwen4-512k"
GPU = "1"
CTX = 524288
PROMPTS = "512,4096,16384,65536,519999"
CONC_PROMPT = 4096
CONC_MAX = 64
MAX_TOKENS = 128
NEEDLE_MAX_TOKENS = 300

NINFER_DIR = "/data/eva-brain/llm-launcher/models/huggingface/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090"
NGRAM = f"{NINFER_DIR}/qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer.ngram"
CLI_OPTIONS = (
    f"--ngram-volume {NGRAM} --partial-ram-residency"
    f" --max-concurrency 1 --max-context {CTX} --kv-capacity {CTX} --kv-dtype int8"
    " --prefill-chunk 1024 --spec mtp --draft-tokens 2 --mtp-joint-acceptance"
    " --gdn-async-commit --shared-expert-stream --gdn-head-map --prefill-cpu-share 0.4"
    " --allow-unlocked-host-memory"
)

REAL_PROMPTS = {
    "essay": "Напиши эссе на русском языке (около 400 слов) о том, как изменились города "
              "за последние сто лет: транспорт, жильё, общественные пространства.",
    "code": "Напиши на Python модуль с классом LRU-кеша с TTL для каждого ключа: методы get, "
            "set, delete, очистка просроченных, потокобезопасность. Добавь docstring и "
            "несколько тестов на pytest.",
}

WARMUP = [
    ("warmup-ready", "Какая столица Франции? Ответь одним словом.", 64),
    ("warmup-decode", "Напиши три коротких предложения о том, зачем нужен прогрев двигателя.", 128),
]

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


def sh(*cmd: str, check: bool = True) -> str:
    return subprocess.run(cmd, check=check, capture_output=True, text=True).stdout


def gpus_free(gpus: str) -> bool:
    out = sh("nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
    used = {int(i): int(m) for i, m in (line.split(",") for line in out.strip().splitlines())}
    return all(used[int(g)] < 200 for g in gpus.split(","))


def gpus_topology() -> str:
    return sh("nvidia-smi", "--query-gpu=index,pcie.link.gen.current,pcie.link.width.current,"
              "power.limit --format=csv", check=False).strip()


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


def _unit_processes(unit: str | None) -> list[dict]:
    if not unit:
        return []
    out = []
    pids = sh("systemctl", "--user", "show", unit, "-p", "ControlGroup", "--value", check=False).strip()
    procs = pathlib.Path("/sys/fs/cgroup") / pids.lstrip("/") / "cgroup.procs" if pids else None
    for pid in (procs.read_text().split() if procs and procs.exists() else []):
        try:
            argv = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            env = pathlib.Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            continue
        keep = [e.decode() for e in env if e.split(b"=")[0] in (b"CUDA_VISIBLE_DEVICES", b"PATH",
                                                                 b"LD_LIBRARY_PATH")]
        out.append({"pid": int(pid), "argv": [a.decode() for a in argv if a], "env": keep})
    return out


def _launch_preview(info: dict) -> object:
    body = {k: info.get(k) for k in ("plugin_id", "model_id", "port", "gpu_ids", "structural_fields",
                                     "cli_options", "extensions", "env")}
    body["inference_name"] = info.get("name")
    return api("POST", "/launch-command/preview", body)


def _first_event_at(path: pathlib.Path, kind: str) -> str:
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == kind:
            return r["at"]
    raise KeyError(kind)


def wait_health(base: str, timeout: int) -> float:
    """Ждёт /health NInfer (200 `{"status":"ok",...}`; до готовности — 503)."""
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


def ensure_inference() -> dict:
    """Модель + профиль (синхронизируется) + inference; существующий не пересоздаётся."""
    models = api("GET", "/models")
    m = next((m for m in models if m["ref"] == "WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090"), None)
    if m is None:
        m = api("POST", "/models", {
            "provider_id": 1,
            "ref": "WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090",
            "file_path": f"{NINFER_DIR}/qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer",
        })
        print(f"зарегистрирована модель {m['id']} ({m.get('metadata')})", flush=True)
    plugin = next(p for p in api("GET", "/plugins") if p["name"] == "NInfer-3090")
    existing = next((p for p in api("GET", "/profiles") if p["name"] == LABEL), None)
    if existing:
        prof = api("PATCH", f"/profiles/{existing['id']}",
                   {"model_id": m["id"], "plugin_id": plugin["id"],
                    "plugin_version": plugin["plugin_version"], "gpu_ids": [int(GPU)],
                    "cli_options": CLI_OPTIONS})
    else:
        prof = api("POST", "/profiles", {"name": LABEL, "model_id": m["id"], "plugin_id": plugin["id"],
                                         "plugin_version": plugin["plugin_version"],
                                         "gpu_ids": [int(GPU)], "cli_options": CLI_OPTIONS})
    found = [i for i in api("GET", "/inferences") if i["name"] == LABEL]
    if found:
        info = found[0]
        if info.get("cli_options") != CLI_OPTIONS:
            api("DELETE", f"/inferences/{info['id']}")
            info = api("POST", "/inferences", {"name": LABEL, "profile_id": prof["id"]})
            print(f"пересоздан inference {info['id']} (port {info['port']})", flush=True)
    else:
        info = api("POST", "/inferences", {"name": LABEL, "profile_id": prof["id"]})
        print(f"создан inference {info['id']} (port {info['port']})", flush=True)
    if info.get("status") not in (None, "stopped"):
        api("POST", f"/inferences/{info['id']}/stop")
        bench.launcher_wait(info["id"], "stopped", 300)
    return info


def run_measure(base: str, model: str, unit: str | None) -> dict:
    argv = ["measure.py", "--base-url", base, "--model", model, "--label", LABEL,
            "--prompt-tokens", PROMPTS, "--max-tokens", str(MAX_TOKENS),
            "--gpus", GPU, "--health-timeout", "60",
            "--concurrency", "4", "--concurrency-prompt-tokens", str(CONC_PROMPT),
            "--concurrency-max-tokens", str(CONC_MAX)]
    if unit:
        argv += ["--unit", unit]
    out = RAW / f"{LABEL}.json"
    meta = {"gpus": GPU, "ctx": CTX, "prompts": PROMPTS, "engine": "NInfer-3090 v0.25.0-rtx3090",
            "model": "WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090 (UD-IQ4_XS + MTP 07.12)"}
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r}); import measure\n"
            f"sys.path.insert(0, {str(TC_SCRIPTS)!r}); import protocol\n"
            f"protocol.install(measure, {str(RAW / (LABEL + '.protocol.jsonl'))!r}, "
            f"label={LABEL!r}, meta={meta!r})\n"
            f"measure.wait_health = lambda *a, **k: 0.0\n"
            f"sys.argv = {argv!r}; measure.main()\n")
    with out.open("w") as f, (RAW / f"{LABEL}.err").open("w") as err:
        rc = subprocess.run([sys.executable, "-I", "-c", code], stdout=f, stderr=err).returncode
    if rc:
        raise RuntimeError(f"measure.py rc={rc}, см. raw/{LABEL}.err")
    return json.loads(out.read_text())


def warm_up(base: str, model: str) -> None:
    for name, prompt, max_tokens in WARMUP:
        with protocol.phase(name):
            r = measure.stream_request(base, model, prompt, max_tokens)
        if not r.get("answer_chars") and not r.get("reasoning_chars"):
            raise RuntimeError(f"прогрев {name}: модель не дала ответа (finish={r.get('finish_reason')})")
    protocol.event("warm", phases=[w[0] for w in WARMUP])


def run_real(base: str, model: str) -> None:
    protocol.install(measure, RAW / f"{LABEL}.protocol.jsonl", label=LABEL,
                     meta={"gpus": GPU, "ctx": CTX})
    result = {}
    for name, prompt in REAL_PROMPTS.items():
        with protocol.phase(f"real-{name}"):
            result[name] = measure.stream_request(base, model, prompt, 512)
    (RAW / f"{LABEL}.real.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


def build_needle_text() -> str:
    parts = []
    for _ in range(NEEDLE_REP):
        for p in NEEDLE_PARAS:
            parts.append(p)
    text = " ".join(parts)
    half = len(text) // 2
    return text[:half] + " " + NEEDLE + " " + text[half:]


def needle_test(base: str, model: str) -> dict:
    text = build_needle_text()
    with protocol.phase("needle-512k"):
        r = measure.stream_request(base, model, "Текст:\n\n" + text + "\n\n"
                                   "В тексте есть предложение, начинающееся со слова «ВАЖНО». "
                                   "Ответь только кодом из него.", NEEDLE_MAX_TOKENS)
    content = None
    for line in (RAW / f"{LABEL}.protocol.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("phase") == "needle-512k":
            content = rec.get("content")
    code = NEEDLE.split("— ")[1]
    r["content"] = content
    r["needle_found"] = code in (content or "")
    (RAW / "needle-512k-ninfer.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    return r


def server_profile() -> None:
    info = ensure_inference()
    iid = info["id"]
    base = f"http://127.0.0.1:{info['port']}"
    proto = RAW / f"{LABEL}.protocol.jsonl"
    protocol.install(measure, proto, label=LABEL, meta={"gpus": GPU, "ctx": CTX})
    plugin = next(p for p in api("GET", "/plugins") if p["id"] == info["plugin_id"])
    model_rec = api("GET", f"/models/{info['model_id']}")
    t_start = time.monotonic()
    protocol.event("launch", inference_id=iid, inference=info["name"], cli_options=info["cli_options"],
                   gpu_ids=info["gpu_ids"], port=info["port"], model_path=model_rec.get("file_path"),
                   model_metadata=model_rec.get("metadata"),
                   plugin=plugin.get("name"), engine_version=plugin.get("engine_version"),
                   install_fields=plugin.get("install_fields"),
                   gpu_topology=gpus_topology(),
                   driver=sh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader",
                             check=False).splitlines()[0].strip(),
                   cpu=sh("lscpu", check=False).split("Model name")[1].split("\n")[0].strip(),
                   ram_gb=sh("free", "-g", check=False).splitlines()[1].split()[1])
    protocol.event("start_requested")
    api("POST", f"/inferences/{iid}/start")
    try:
        status = bench.launcher_wait(iid, "running", 1800)
        if status != "running":
            raise RuntimeError(f"inference не запустился (статус {status})")
        running_s = round(time.monotonic() - t_start, 2)
        protocol.event("running", start_to_running_s=running_s)
        load_s = wait_health(base, 1800)
    except BaseException as e:
        protocol.event("launch_failed", after_s=round(time.monotonic() - t_start, 2), error=str(e))
        api("POST", f"/inferences/{iid}/stop")
        bench.launcher_wait(iid, "stopped", 300)
        protocol.event("stop", inference_id=iid, reason="launch_failed")
        raise
    unit = next((line.split()[0] for line in sh("systemctl", "--user", "list-units", "--no-legend",
                 "--plain", check=False).splitlines() if iid in line), None)
    model = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
    ctx_actual = None
    try:
        md = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]
        ctx_actual = md.get("max_model_len")
    except Exception:
        pass
    protocol.event("ready", unit=unit, model_id_api=model, context_reported=ctx_actual,
                   start_to_running_s=running_s, start_to_ready_s=round(time.monotonic() - t_start, 2),
                   load_to_health_s=load_s,
                   processes=_unit_processes(unit), launch_preview=_launch_preview(info))
    try:
        if ctx_actual is not None and ctx_actual < 519999:
            protocol.event("context_lowered", requested=CTX, reported=ctx_actual,
                           note="NInfer ужал контекст под VRAM; длинные тесты могут не пройти")
        protocol.event("warmup_start")
        warm_up(base, model)
        protocol.event("measure_start", prompts=PROMPTS, conc_prompt=CONC_PROMPT)
        run = run_measure(base, model, unit)
        protocol.event("measure_end")
        fr = protocol.first_response(proto)
        import datetime
        start_first = (round((datetime.datetime.fromisoformat(fr["first_token_at"])
                             - datetime.datetime.fromisoformat(_first_event_at(proto, "launch"))
                             ).total_seconds(), 2) if fr else None)
        protocol.event("launch_summary", start_to_ready_s=round(running_s + load_s, 2),
                       first_response=fr, start_to_first_response_s=start_first)
        run["load_s"] = load_s
        (RAW / f"{LABEL}.json").write_text(json.dumps(run, ensure_ascii=False))
        protocol.event("real_start", prompts=list(REAL_PROMPTS))
        run_real(base, model)
        protocol.event("real_end")
        protocol.event("extra_start", test="needle-512k", prompt_chars=len(build_needle_text()))
        n = needle_test(base, model)
        protocol.event("extra_end", test="needle-512k", prompt_tokens=n["prompt_tokens"],
                       found=n["needle_found"], decode_tok_s=n.get("decode_tok_s"))
    except BaseException as e:
        protocol.event("error", error=f"{type(e).__name__}: {e}")
        raise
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
            protocol.event("engine_log_saved", file=f"{LABEL}.log", lines=len(lines))
        except Exception as e:  # noqa: BLE001
            (RAW / f"{LABEL}.log").write_text(f"лог не получен: {e}\n")
        api("POST", f"/inferences/{iid}/stop")
        bench.launcher_wait(iid, "stopped", 300)
        protocol.event("stop", inference_id=iid)
        time.sleep(3)


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    if not gpus_free(GPU):
        print(f"GPU{GPU} занята — замер не начат", flush=True)
        return 2
    power = PowerLog(RAW / f"{LABEL}.power.csv")
    power.start()
    t = time.monotonic()
    try:
        server_profile()
        print(f"ok, {time.monotonic() - t:.0f} с", flush=True)
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: {e}", flush=True)
        return 1
    finally:
        power.stop_flag.set()
        power.join()


if __name__ == "__main__":
    sys.exit(main())
