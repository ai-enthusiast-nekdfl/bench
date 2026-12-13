#!/usr/bin/env python3
"""Замер seppia v0.6.3 (cu134) + DFlash2 + kv=seal2 на окне 1M — 09.12.2026.

Продолжение seppia-qwen4-tuning-2026-12-09: после 512k-прогона (run_seppia512_df2.py
+ retry_deep_df2.py) — окно 1 048 576 (нативный максимум Qwen4-35B-A3B; README
seppia: 1M ctx + DFlash2 на одной 24 ГиБ карте, seal2 ~1.95 ГиБ на 1M токенов,
needle 2/2 на ~1 009 499 токенов).

Inference `seppia-qwen4-1m-df2` (плагин `seppia cu134` 0.6.3, модель 119, GPU1):
  --drafter dflash2 --drafter-path <RadixArk> --quant kv=seal2 --ctx 1048576

Тесты (компактные, фокус на глубине; 4 потока и эссе/код уже охарактеризованы
на 512k — не повторяются): прогрев; одиночные 512 / 4k / 16k / 64k / 519999 /
1044480 (окно − 4096, факт ~947k); needle-1m (~1 009k, NEEDLE_REP 3085 —
глубина как в README). Генерация 128 (needle — 300), temperature 0, стриминг.

Сырьё — raw/: seppia-qwen4-1m-df2.{json,protocol.jsonl,log,power.csv}.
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

LABEL = "seppia-qwen4-1m-df2"
GPU = "1"
CTX = 1048576
SINGLES = [512, 4096, 16384, 65536, 519999, 1044480]
MAX_TOKENS = 128
NEEDLE_REP = 3085
NEEDLE_MAX_TOKENS = 300

REF = "unsloth/Qwen4-35B-A3B-GGUF"
GGUF = ("/data/eva-brain/llm-launcher/models/huggingface/unsloth/"
        "Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DF2 = "/data/eva-brain/llm-launcher/models/huggingface/RadixArk/Qwen4-35B-A3B-Dflash2"
PLUGIN_NAME = "seppia cu134"
CLI_OPTIONS = (
    f"--drafter dflash2 --drafter-path {DF2}"
    " --quant kv=seal2 --ctx 1048576"
)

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


def ensure_inference() -> dict:
    models = api("GET", "/models")
    m = next((m for m in models if m["ref"] == REF), None)
    if m is None:
        m = api("POST", "/models", {"provider_id": 1, "ref": REF, "file_path": GGUF})
    plugin = next(p for p in api("GET", "/plugins") if p["name"] == PLUGIN_NAME)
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
    else:
        info = api("POST", "/inferences", {"name": LABEL, "profile_id": prof["id"]})
    print(f"inference {info['id']} (port {info['port']})", flush=True)
    if info.get("status") not in (None, "stopped"):
        api("POST", f"/inferences/{info['id']}/stop")
        bench.launcher_wait(info["id"], "stopped", 300)
    return info


def build_needle_text() -> str:
    parts = []
    for _ in range(NEEDLE_REP):
        for p in NEEDLE_PARAS:
            parts.append(p)
    text = " ".join(parts)
    half = len(text) // 2
    return text[:half] + " " + NEEDLE + " " + text[half:]


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    if not gpus_free(GPU):
        print(f"GPU{GPU} занята — замер не начат", flush=True)
        return 2
    info = ensure_inference()
    iid = info["id"]
    base = f"http://127.0.0.1:{info['port']}"
    proto = RAW / f"{LABEL}.protocol.jsonl"
    protocol.install(measure, proto, label=LABEL,
                     meta={"gpus": GPU, "ctx": CTX,
                           "engine": "seppia v0.6.3 (cu134) + DFlash2 (RadixArk) + kv=seal2"})
    power = PowerLog(RAW / f"{LABEL}.power.csv")
    power.start()
    out = {"label": LABEL, "base_url": base, "gpu": GPU, "ctx_requested": CTX,
           "cli_options": CLI_OPTIONS}
    t_start = time.monotonic()
    api("POST", f"/inferences/{iid}/start")
    try:
        status = bench.launcher_wait(iid, "running", 1800)
        if status != "running":
            raise RuntimeError(f"inference не запустился (статус {status})")
        out["start_to_running_s"] = round(time.monotonic() - t_start, 2)
        load_s = wait_health(base, 1800)
        md = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]
        model = md["id"]
        out["context_reported"] = md.get("max_model_len")
        out["start_to_ready_s"] = round(time.monotonic() - t_start, 2)
        out["load_to_health_s"] = load_s
        protocol.event("ready", model_id_api=model, context_reported=out["context_reported"],
                       start_to_ready_s=out["start_to_ready_s"])
        for name, prompt, mx in WARMUP:
            with protocol.phase(name):
                measure.stream_request(base, model, prompt, mx)
        out["singles"] = []
        for target in SINGLES:
            prompt = measure.build_prompt(target, f"1m-{target}")
            with protocol.phase(f"single-{target}"):
                r = measure.stream_request(base, model, prompt, MAX_TOKENS)
            row = {k: r.get(k) for k in ("prompt_tokens", "completion_tokens", "ttft_ms",
                                         "decode_tok_s", "e2e_ms", "prefill_tok_s_by_ttft",
                                         "finish_reason", "reasoning_share")}
            row["target"] = target
            out["singles"].append(row)
            print(f"single {target}: fact {row['prompt_tokens']} ttft {row['ttft_ms']} "
                  f"dec {row['decode_tok_s']}", flush=True)
        text = build_needle_text()
        with protocol.phase("needle-1m"):
            n = measure.stream_request(base, model, "Текст:\n\n" + text + "\n\n"
                                       "В тексте есть предложение, начинающееся со слова «ВАЖНО». "
                                       "Ответь только кодом из него.", NEEDLE_MAX_TOKENS)
        content = None
        for line in proto.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("phase") == "needle-1m":
                content = rec.get("content")
        code = NEEDLE.split("— ")[1]
        out["needle-1m"] = {k: n.get(k) for k in ("prompt_tokens", "completion_tokens", "ttft_ms",
                                                  "decode_tok_s", "e2e_ms")}
        out["needle_content"] = (content or "")[:200]
        out["needle_found_loose"] = "SEPPIA-2026-DELTA-42" in (content or "")
        print(f"needle-1m: fact {n.get('prompt_tokens')} ttft {n.get('ttft_ms')} "
              f"dec {n.get('decode_tok_s')} found {out['needle_found_loose']}", flush=True)
        (RAW / f"{LABEL}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"ok, {time.monotonic() - t_start:.0f} с", flush=True)
        return 0
    except BaseException as e:
        out["error"] = f"{type(e).__name__}: {e}"
        (RAW / f"{LABEL}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        protocol.event("error", error=out["error"])
        print(f"FAIL: {e}", flush=True)
        return 1
    finally:
        power.stop_flag.set()
        power.join()
        try:
            lines, off = [], 0
            while True:
                page = api("GET", f"/inferences/{iid}/logs?offset={off}&limit=600")
                lines += page.get("lines", [])
                off += len(page.get("lines", []))
                if not page.get("lines") or off >= page.get("total", 0):
                    break
            (RAW / f"{LABEL}.log").write_text("\n".join(lines) + "\n")
        except Exception:  # noqa: BLE001
            pass
        api("POST", f"/inferences/{iid}/stop")
        bench.launcher_wait(iid, "stopped", 300)
        protocol.event("stop", inference_id=iid)
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main())
