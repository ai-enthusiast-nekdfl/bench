#!/usr/bin/env python3
"""Экспорт всех данных прогона в один JSON для генерации отчёта (report_full.py).

Собирает из bench.config.json и results/*.json:
  * окружение (железо, версии движков, ОС);
  * методику (runtime-параметры замера);
  * по каждому измеренному профилю: метрики, память, параметры и полную
    командную строку запуска движка (та же функция engine_args(), что и в
    bench.py, поэтому команда в отчёте не может разойтись с фактическим запуском).

Пишет report_data.json рядом с отчётом. Скрипт производный: ничего не меняет в
результатах, только читает.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from bench import engine_args  # noqa: E402

CONFIG = ROOT / "bench.config.json"
RESULTS = ROOT / "results"


def sh(command: list[str]) -> str:
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip()
    except Exception:
        return ""


def engine_version(binary: str, engine: str) -> str:
    if engine in ("vllm", "vllm-exl3", "vllm-club3090"):
        # `import vllm` требует живого NVML и падает, если хоть одна карта
        # выведена из строя (см. agents.md). Версия берётся из метаданных пакета,
        # а имя семейства (vllm/exllamav3) — из venv рядом с бинарём.
        venv = binary.rsplit("/bin/", 1)[0]
        py = f"{venv}/bin/python3"
        vllm_version = re.search(
            r"Version:\s*([^\s]+)", sh([py, "-m", "pip", "show", "vllm"]),
        )
        exl = re.search(
            r"Version:\s*([^\s]+)", sh([py, "-m", "pip", "show", "exllamav3"]),
        )
        parts = [f"vLLM {vllm_version.group(1)}" if vllm_version else "vLLM ?"]
        if exl:
            parts.append(f"+ exllamav3 {exl.group(1).split('+')[0]}")
        return " ".join(parts)
    if engine == "sglang":
        sgl = re.search(r"Version:\s*([^\s]+)", sh([binary, "-m", "pip", "show", "sglang"]))
        return f"SGLang {sgl.group(1)}" if sgl else "SGLang"
    if engine == "hyperqwen":
        version = pathlib.Path(binary, "HYPERQWEN_BUNDLE_VERSION")
        return "HyperQwen " + (version.read_text(encoding="utf-8").strip().splitlines()[0] if version.exists() else "?")
    if engine == "tabbyapi":
        venv = binary.rsplit("/server/", 1)[0] + "/venv"
        exl = re.search(
            r"Version:\s*([^\s]+)", sh([f"{venv}/bin/python3", "-m", "pip", "show", "exllamav3"]),
        )
        return f"TabbyAPI (exllamav3 {exl.group(1).split('+')[0]})" if exl else "TabbyAPI"
    first = sh([binary, "--version"]).splitlines()
    return first[0] if first else "—"


def environment(cfg: dict) -> dict:
    engines = cfg["engines"]
    gpu_total = int(cfg["hardware"].get("gpu_total") or 4)
    gpu_name = sh(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).splitlines()
    gpu_name = gpu_name[0] if gpu_name else "NVIDIA GeForce RTX 3090"
    gpu_mem = sh(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"]).splitlines()
    gpu_mem = gpu_mem[0] if gpu_mem else "24576 MiB"
    return {
        "os": sh(["bash", "-c", ". /etc/os-release 2>/dev/null; echo $PRETTY_NAME"]) or "—",
        "kernel": sh(["uname", "-r"]),
        "cpu": sh(["bash", "-c", "lscpu | grep -m1 'Model name' | cut -d: -f2- | xargs"]) or "—",
        "cpu_threads": sh(["bash", "-c", "nproc"]),
        "ram_gb": sh(["bash", "-c", "free -g | awk 'NR==2{print $2}'"]),
        # Число карт берём из конфига стенда, а не из nvidia-smi: во время
        # генерации отчёта часть карт может быть выведена из строя (см.
        # agents.md про Xid 79), но описание стенда от этого не меняется.
        "gpus": f"{gpu_total} × {gpu_name} ({gpu_mem})",
        "gpu_total": gpu_total,
        "driver": (sh(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines() or ["—"])[0],
        "cuda": (re.search(r"CUDA Version: ([0-9.]+)", sh(["nvidia-smi"])) or [None, "—"])[1],
        "topology": cfg["hardware"].get("note", ""),
        "engines": {
            name: {"path": path, "version": engine_version(path, name)}
            for name, path in engines.items()
        },
    }


def collect_rows(cfg: dict) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(RESULTS.glob("*.json")):
        if path.name == "skipped.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not (data.get("prefill_runs") and data.get("measure_status") == 0):
            continue
        params = data.get("params") or {}
        runs = data["prefill_runs"]
        long_run = max(runs, key=lambda r: r.get("prompt_tokens") or 0)
        concurrency = data.get("concurrency_run") or {}
        engine = data.get("engine", "llamacpp")

        # Полная командная строка — через тот же engine_args(), что и в bench.py.
        engine_path = cfg["engines"].get(engine, "")
        if params.get("launcher_inference_id"):
            # Профиль — inference лаунчера: команда та, что фактически запустил
            # оркестратор (ExecStart его юнита), а не собранная бенчем.
            command = data.get("launcher_command") or "—"
        else:
            command = f"{engine_path} " + " ".join(engine_args(params, cfg["runtime"]["port"]))
        env_prefix = "CUDA_VISIBLE_DEVICES=" + ",".join(str(i) for i in (params.get("gpu_ids") or []))
        if engine == "vllm":
            env_prefix += " LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so"

        def at(target: int, field: str):
            for run in runs:
                if run.get("target_prompt_tokens") == target:
                    return run.get(field)
            return None

        rows.append({
            "label": data["label"],
            "family": params.get("family"),
            "family_name": params.get("family_name") or params.get("family"),
            "engine": engine,
            "backend": params.get("backend"),
            "quant": params.get("quant"),
            "size_gb": params.get("size_gb"),
            "kind": params.get("kind"),
            "params_b": params.get("params_b"),
            "group": params.get("group"),
            "gpu_ids": params.get("gpu_ids") or [],
            "multi_gpu": params.get("multi_gpu"),
            "uncensored": bool(params.get("uncensored")),
            "note": params.get("note"),
            "context": ((params.get("vllm_args") or {}).get("--max-model-len")
                        or (params.get("tabby_args") or {}).get("--max-seq-len")
                        or next((v for k, v in (params.get("llama_args") or []) if k == "-c"), None)
                        or params.get("context")),
            "command": command,
            "env_prefix": env_prefix,
            # длинный промпт (~16k)
            "prompt_tokens_long": long_run.get("prompt_tokens"),
            "decode_long": long_run.get("decode_tok_s"),
            "prefill_long": long_run.get("prefill_tok_s"),
            "prefill_long_by_ttft": long_run.get("prefill_tok_s_by_ttft"),
            "ttft_long_ms": long_run.get("ttft_ms"),
            # максимум decode по всем длинам — по нему строится рейтинг (как в bench.md)
            "decode_max": max((r.get("decode_tok_s") or 0) for r in runs) or None,
            "prefill_max": max((r.get("prefill_tok_s") or 0) for r in runs) or None,
            "prefill_512": at(512, "prefill_tok_s"),
            "prefill_4096": at(4096, "prefill_tok_s"),
            "prefill_16384": at(16384, "prefill_tok_s"),
            "load_s": data.get("load_to_health_s"),
            "vram_mib": data.get("peak_vram_mib_total"),
            "vram_per_gpu": data.get("peak_vram_mib_per_gpu"),
            "ram_mib": data.get("peak_ram_mib_process"),
            "cold_ttft_ms": (data.get("cold_first_request") or {}).get("ttft_ms"),
            "conc_ok": concurrency.get("ok"),
            "conc_per_req": concurrency.get("decode_tok_s_per_request_median"),
            "conc_agg": concurrency.get("aggregate_decode_tok_s"),
            "conc_ttft_ms": concurrency.get("ttft_ms_median"),
        })
    return rows


def main() -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    rows = collect_rows(cfg)
    rows.sort(key=lambda r: r["decode_max"] or 0, reverse=True)
    payload = {
        "generated_at": sh(["date", "+%Y-%m-%d %H:%M:%S"]),
        "environment": environment(cfg),
        "methodology": {
            "runtime": cfg["runtime"],
            "llama_args_common": cfg.get("llama_args_common"),
            "vllm_env": cfg.get("vllm_env"),
            "measure_script": "scripts/measure.py",
            "runner": "scripts/bench.py",
        },
        "groups": {t["group"]: 0 for t in cfg["tests"]},
        "not_supported": cfg["not_supported"],
        "planned": len(cfg["tests"]),
        "measured": len(rows),
        "rows": rows,
    }
    out = ROOT / "report_data.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"написано: {out} ({len(rows)} профилей)")


if __name__ == "__main__":
    main()
