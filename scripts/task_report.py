#!/usr/bin/env python3
"""Сборка task.md — карточки профилей: что тестируется и зачем.

task.md — это план и паспорт прогона (что запускаем, с какими параметрами,
что этим проверяем и что уже измерено); bench.md — только результат.
Оба файла собираются из одного источника: manifest.json.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from bench_config import link_label, load_config  # noqa: E402

OUT = ROOT / "task.md"

RUN_GOAL = {
    "Квант": "Как квант меняет скорость генерации, префилл, память и загрузку",
    "Карта и шина": "Влияние железа: ширина PCIe и сплит модели по нескольким картам",
    "Параметры запуска": "Влияние опций движка: Flash Attention, тип KV-кеша, размер батча, число слотов",
    "Модели": "Разные модели, размеры и архитектуры (dense против MoE) на одном железе",
    "Движки": "Одна модель на разных движках и бэкендах",
    "Кросс-движок": "Один и тот же файл модели на другом движке — цена самого движка",
    "Примеры": "Примеры описания профилей в bench.config.json",
}


def manifest_data() -> dict:
    path = ROOT / "manifest.json"
    if not path.exists():
        subprocess.run(["python3", str(ROOT / "scripts/manifest.py")], check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL)
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {"profiles": data, "not_supported": []}


def manifest() -> list[dict]:
    return manifest_data()["profiles"]


def params_fingerprint(config: dict) -> dict:
    """Параметры, при изменении которых старый замер перестаёт быть действительным."""
    return {
        "ctx": next((value for flag, value in config.get("llama_args") or [] if flag == "-c"), None)
        or (config.get("vllm_args") or {}).get("--max-model-len")
        or (config.get("tabby_args") or {}).get("--max-seq-len"),
        "gpu_ids": list(config.get("gpu_ids") or []),
        "llama_args": config.get("llama_args"),
        "vllm_args": config.get("vllm_args"),
        "tabby_args": config.get("tabby_args"),
        "base_url": config.get("base_url"),
    }


def result_matches_config(result: dict, config: dict) -> bool:
    return params_fingerprint(result.get("params") or {}) == params_fingerprint(config)


def results() -> dict[str, dict]:
    found = {}
    for path in sorted((ROOT / "results").glob("*.json")):
        if path.name == "skipped.json" or path.stat().st_size == 0:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            found[path.stem] = data
    return found


def context_tokens(config: dict) -> int | None:
    """Контекст профиля: у llama.cpp — флаг -c, у vLLM — max-model-len, у TabbyAPI — max-seq-len."""
    for flag, value in config.get("llama_args") or []:
        if flag == "-c":
            return value
    return ((config.get("vllm_args") or {}).get("--max-model-len")
            or (config.get("tabby_args") or {}).get("--max-seq-len")
            or config.get("context"))


def engine_args(config: dict) -> str:
    if config.get("base_url"):
        return f"`внешний сервер {config['base_url']}`"
    if config.get("engine") == "vllm":
        pairs = [f"{key}" + ("" if value is True else f"={value}")
                 for key, value in (config.get("vllm_args") or {}).items()]
        return "`vllm serve " + " ".join(pairs) + "`"
    args = " ".join(
        f"{flag}" + ("" if value is True else f" {value}")
        for flag, value in (config.get("llama_args") or [])
    )
    engines = load_config().get("engines") or {}
    binary = (engines.get(f"llamacpp-{config.get('backend', 'cuda')}")
              or engines.get("llamacpp") or "llama-server")
    port = load_config()["runtime"]["port"]
    return f"`{binary} -m <модель> --host 127.0.0.1 --port {port} {args}`"


def fmt_context(config: dict) -> str:
    tokens = context_tokens(config)
    return f"{tokens / 1024:.0f}k" if tokens else "—"


def status_line(config: dict, data: dict | None) -> str:
    if not data:
        return "**не запускался**"
    if data.get("measure_status") not in (0, None):
        return f"**ошибка запуска** (код {data['measure_status']}, лог `logs/{config['label']}.log`)"
    runs = data.get("prefill_runs") or []
    if not runs:
        return "**запускался, метрик нет**"
    decode = max((run.get("decode_tok_s") or 0) for run in runs)
    prefill = max((run.get("prefill_tok_s") or 0) for run in runs)
    return (f"измерен: decode **{decode:,.1f}** tok/s, префилл {prefill:,.1f} tok/s, "
            f"загрузка {data.get('load_to_health_s')} с, "
            f"пик VRAM {data.get('peak_vram_mib_total')} MiB").replace(",", " ")


def main() -> None:
    cfg = load_config()
    hardware = cfg.get("hardware") or {}
    configs = manifest()
    measured = results()
    groups: dict[str, list[dict]] = {}
    for config in configs:
        groups.setdefault(config.get("group", "Прочее"), []).append(config)

    lines: list[str] = []
    lines.append("# Профили бенчмарка: что и зачем тестируется")
    lines.append("")
    lines.append("Паспорт прогона: каждый профиль — отдельный запуск движка со своим набором ")
    lines.append("параметров. Результаты — в [bench.md](bench.md), собираются из тех же данных ")
    lines.append("(`bench.config.json` → `scripts/manifest.py` → `manifest.json` → `bench.md` и эта страница).")
    lines.append("")
    lines.append("Запуск и продолжение прогона — одна команда, она же пишет логи и оба отчёта:")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 scripts/bench.py            # прогнать всё, что ещё не измерено")
    lines.append("python3 scripts/bench.py --only a,b # выбранные профили")
    lines.append("python3 scripts/bench.py --force a  # перезапустить профиль")
    lines.append("python3 scripts/bench.py --status   # ничего не запускать, только отчёты")
    lines.append("```")
    lines.append("")
    total = len(configs)
    done = sum(1 for config in configs
               if (measured.get(config["label"]) or {}).get("prefill_runs")
               and result_matches_config(measured[config["label"]], config))
    lines.append(f"Всего профилей: **{total}**, измерено: **{done}**, ожидает: **{total - done}**.")
    lines.append("")

    lines.append("## Сводка по группам")
    lines.append("")
    lines.append("| Группа | Профилей | Измерено | Что проверяет |")
    lines.append("|---|---|---|---|")
    for group, items in groups.items():
        ready = sum(1 for config in items
                    if (measured.get(config["label"]) or {}).get("prefill_runs")
                    and result_matches_config(measured[config["label"]], config))
        lines.append(f"| {group} | {len(items)} | {ready} | {RUN_GOAL.get(group, '—')} |")
    lines.append("")

    stages: dict[int, str] = {}
    for config in configs:
        if config.get("stage") is not None and config.get("group"):
            stages.setdefault(int(config["stage"]), config["group"])
    if stages:
        lines.append("## План прогона по этапам")
        lines.append("")
        lines.append("Этапы задаются полем `stage` в профиле: сначала дешёвые и показательные, "
                     "в конце — рискованные, чтобы провал позднего запуска не задерживал остальные замеры. "
                     "Внутри этапа профили идут в порядке манифеста.")
        lines.append("")
        lines.append("| Этап | Группа | Профилей | Готово |")
        lines.append("|---|---|---|---|")
        for number, group in sorted(stages.items()):
            items = [config for config in configs if config.get("group") == group]
            ready = sum(1 for config in items
                        if (measured.get(config["label"]) or {}).get("prefill_runs")
                        and result_matches_config(measured[config["label"]], config))
            lines.append(f"| {number} | {group} | {len(items)} | {ready} |")
        lines.append("")

    lines.append("## Чеклист прогона")
    lines.append("")
    lines.append("Состояние прогона живёт в `results/<label>.json`: готовым считается профиль, "
                 "у которого есть замеренные запросы и `measure_status == 0`. Продолжить после "
                 "обрыва — `python3 scripts/bench.py`.")
    lines.append("")
    for group, items in groups.items():
        lines.append(f"**{group}**")
        lines.append("")
        for config in items:
            candidate = measured.get(config["label"]) or {}
            data = candidate if candidate and result_matches_config(candidate, config) else {}
            runs = data.get("prefill_runs") or []
            if runs:
                decode = max((run.get("decode_tok_s") or 0) for run in runs)
                mark = f"**измерен** — decode {decode:,.1f} tok/s".replace(",", " ")
            elif data:
                mark = f"**ошибка запуска** (код {data.get('measure_status')}, лог `logs/{config['label']}.log`)"
            else:
                mark = "запланирован"
            marks = []
            if config.get("historical"):
                marks.append("историческая точка, не перезамеряется")
            if config.get("uncensored"):
                marks.append("uncensored, в конце очереди")
            histogram = (" (" + ", ".join(marks) + ")") if marks else ""
            lines.append(f"- [{'x' if runs else ' '}] `{config['label']}` — "
                         f"{config.get('quant') or '—'}, {config.get('family_name') or config.get('family') or '—'}, "
                         f"{config.get('engine', 'llamacpp')}, карты {config.get('gpu_ids') or 'CPU'}, "
                         f"контекст {fmt_context(config)} — {mark}{histogram}")
        lines.append("")

    unsupported = manifest_data().get("not_supported") or []
    if unsupported:
        lines.append("## Неподдерживаемые конфигурации")
        lines.append("")
        for item in unsupported:
            lines.append(f"- `{item['ref']}` ({item['size']}) — {item['reason']} "
                         f"**Что можно сделать:** {item['what']}.")
        lines.append("")

    for group, items in groups.items():
        lines.append(f"## {group}")
        lines.append("")
        if group in RUN_GOAL:
            lines.append(RUN_GOAL[group])
            lines.append("")
        for config in items:
            candidate = measured.get(config["label"]) or {}
            data = candidate if candidate and result_matches_config(candidate, config) else None
            gpus = config.get("gpu_ids") or []
            link = "внешний endpoint" if config.get("base_url") else link_label(gpus, hardware)
            lines.append(f"### `{config['label']}` — {config.get('family_name') or config.get('family') or '—'}")
            lines.append("")
            lines.append(f"- **Зачем:** {config.get('note') or '—'}")
            lines.append(f"- **Модель:** `{config.get('model') or config.get('base_url')}`")
            lines.append(
                f"- **Данные профиля:** весов на диске {config.get('size_gb') or '—'} ГБ, "
                f"квант {config.get('quant') or '—'}, "
                f"тип {config.get('kind') or '—'}, "
                f"контекст {fmt_context(config)}"
                + (f", вариант: {config['variant']}" if config.get("variant") else ""))
            lines.append(f"- **Движок:** {config.get('engine', 'llamacpp')}, карты: {link}")
            lines.append(f"- **Команда:** {engine_args(config)}")
            lines.append(f"- **Состояние:** {status_line(config, data)}")
            lines.append("")

    lines.append("## Что одинаково у всех профилей")
    lines.append("")
    rt = cfg["runtime"]
    lines.append(f"- Промпты {rt['prompt_tokens']} токенов, генерация {rt['max_tokens']} токенов, `temperature 0`; "
                 "каждый промпт уникален по соли, иначе префиксный кеш завышает префилл.")
    lines.append("- Перед замерами — прогрев; первый (холодный) запрос замеряется отдельно.")
    lines.append(f"- Дополнительно {rt['concurrency']} параллельных запроса — чтобы увидеть, как растёт суммарный "
                 "throughput и падает скорость отдельного запроса.")
    lines.append("- Между профилями юнит движка гасится: железо общее, параллельные прогоны "
                 "исказили бы и скорость, и пики памяти.")
    lines.append("- Пик VRAM снимается с `nvidia-smi`, пик RAM — из cgroup юнита модели.")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"написано: {OUT} ({done}/{total} измерено)")


if __name__ == "__main__":
    main()
