#!/usr/bin/env python3
"""Сборка ~/projects/bench/task.md — карточки профилей: что тестируется и зачем.

task.md — это план и паспорт прогона (что запускаем, с какими параметрами,
что этим проверяем и что уже измерено); bench.md — только результат.
Оба файла собираются из одного источника: scripts/manifest.json.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "task.md"
RUN_GOAL = {
    "Квант": "Сколько стоит качество: как квант меняет скорость генерации, префилл, память и загрузку",
    "Карта и шина": "Влияние железа: одна линия PCIe против шестнадцати, сплит модели по 1/2/4 картам",
    "Параметры запуска": "Влияние опций движка: Flash Attention, тип KV-кеша, размер батча, число слотов",
    "Модели": "Разные модели, размеры и архитектуры (dense против MoE) на одном и том же железе",
    "Движки": "Одна модель на разных бэкендах: llama.cpp CUDA/Vulkan/CPU и vLLM",
    "Кросс-движок": "Один и тот же файл модели на другом движке — сколько стоит сам движок, а не железо",
    "Историческая точка (32k)": "Замеры до перехода на максимальный контекст: база, с которой сравнивается цена длинного контекста",
}


# Порядок прогона по этапам: сначала дешёвое и показательное, в конце — рискованное,
# чтобы обрыв или неподнявшийся движок не задерживали остальные замеры.
STAGES = [
    ("1", "Параметры запуска", "Дешёвые профили (4B): быстро проверяют, работает ли вообще методика и виден ли эффект опций"),
    ("2", "Кросс-движок", "Один файл на другом движке — самое ценное сравнение, и оно не требует новых согласований параметров"),
    ("3", "Квант", "Основная линия: как квант меняет скорость при максимальном контексте"),
    ("4", "Карта и шина", "Тот же файл на разном числе карт: цена PCIe x1 и сплита"),
    ("5", "Модели", "Разные модели и архитектуры при максимальном контексте"),
    ("6", "Движки", "vLLM, в том числе bf16 на четырёх картах и GGUF через vLLM — самые рискованные запуски"),
    ("7", "Историческая точка (32k)", "Уже измерено до перехода на максимальный контекст; служит базой сравнения"),
]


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
        "launcher_cli_options": config.get("launcher_cli_options"),
    }


def result_matches_config(result: dict, config: dict) -> bool:
    return params_fingerprint(result.get("params") or {}) == params_fingerprint(config)


def results() -> dict[str, dict]:
    found = {}
    for path in sorted((ROOT / "results").glob("*.json")):
        # skipped.json — список провалов, а не замер; замеры — только словари.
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
    """Контекст профиля: у llama.cpp — роль -c, у vLLM — max-model-len, у TabbyAPI — max-seq-len."""
    for flag, value in config.get("llama_args") or []:
        if flag == "-c":
            return value
    return ((config.get("vllm_args") or {}).get("--max-model-len")
            or (config.get("tabby_args") or {}).get("--max-seq-len")
            or config.get("context"))


def engine_args(config: dict) -> str:
    if config.get("engine") == "vllm":
        pairs = [f"{key}" + ("" if value is True else f"={value}")
                 for key, value in (config.get("vllm_args") or {}).items()]
        return "`vllm serve " + " ".join(pairs) + "`"
    args = " ".join(
        f"{flag}" + ("" if value is True else f" {value}")
        for flag, value in (config.get("llama_args") or [])
    )
    binary = {
        "cuda": "/opt/eva/llm-engine/llama.cpp/cuda/llama-server",
        "vulkan": "/opt/eva/llm-engine/llama.cpp/vulkan/llama-server",
        "cpu": "/opt/eva/llm-engine/llama.cpp/cpu/llama-server",
    }.get(config.get("backend", "cuda"), "llama-server")
    config_path = ROOT / "bench.config.json"
    port = 25200
    if config_path.exists():
        port = json.loads(config_path.read_text(encoding="utf-8"))["runtime"]["port"]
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
    lines.append("(`scripts/manifest.py` → `manifest.json` → `scripts/report.py` и эта страница).")
    lines.append("")
    lines.append("Запуск и продолжение прогона — одна команда, она же пишет логи и оба отчёта:")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 scripts/bench.py            # прогнать всё, что ещё не измерено")
    lines.append("python3 scripts/bench.py --only q38-jc-q4km-gpu0-x1,q38-jc-q4km-1gpu")
    lines.append("python3 scripts/bench.py --force q38-jc-q4km-1gpu   # перезапустить профиль")
    lines.append("python3 scripts/bench.py --status   # ничего не запускать, только отчёты")
    lines.append("```")
    lines.append("")
    total = len(configs)
    done = sum(1 for config in configs if (measured.get(config["label"]) or {}).get("prefill_runs"))
    lines.append(f"Всего профилей: **{total}**, измерено: **{done}**, ожидает: **{total - done}**.")
    lines.append("")

    lines.append("## Сводка по группам")
    lines.append("")
    lines.append("| Группа | Профилей | Измерено | Что проверяет |")
    lines.append("|---|---|---|---|")
    for group, items in groups.items():
        ready = sum(1 for config in items if (measured.get(config["label"]) or {}).get("prefill_runs"))
        lines.append(f"| {group} | {len(items)} | {ready} | {RUN_GOAL.get(group, '—')} |")
    lines.append("")

    # --- ЧЕКЛИСТ ДЛЯ ПРОДОЛЖЕНИЯ ---
    # Прогон идемпотентен: готовность определяется наличием результата в results/,
    # поэтому после выключения питания достаточно заново запустить bench.py.
    plan_configs = {config["label"]: config for config in configs}
    lines.append("## План прогона по этапам")
    lines.append("")
    lines.append("Этапы идут от дешёвого и показательного к рискованному: провал позднего "
                 "этапа (например vLLM не поднимет bf16-модель) не задерживает остальные замеры. "
                 "Внутри этапа профили идут в порядке манифеста.")
    lines.append("")
    lines.append("Порядок двойной: сначала все цензурированные профили по этапам, затем все "
                 "нецензурированные (uncensored / heretic / abliterated) — тоже по этапам. "
                 "Так рабочая половина отчёта собирается целиком, даже если запуск прервётся "
                 "на второй половине.")
    lines.append("")
    lines.append("Нумерация этапов ниже — внутри каждого прохода, а не по всему списку.")
    lines.append("")
    lines.append("| Этап | Группа | Профилей | Готово | Что даёт |")
    lines.append("|---|---|---|---|---|")
    for number, group, why in STAGES:
        items = [config for config in configs if config.get("group") == group]
        if not items:
            continue
        ready = sum(1 for config in items
                    if (measured.get(config["label"]) or {}).get("prefill_runs")
                    and result_matches_config(measured[config["label"]], config))
        lines.append(f"| {number} | {group} | {len(items)} | {ready} | {why} |")
    lines.append("")
    uncensored_total = sum(1 for config in configs if config.get("uncensored"))  # noqa: E501
    if uncensored_total:
        lines.append(f"**Порядок:** нецензурированные модели (uncensored / heretic / abliterated) "
                     f"вынесены в самый конец очереди — их {uncensored_total} из {len(configs)}. "
                     "Внутри остальных порядок по этапам. Исторические точки уже измерены и не "
                     "перезамеряются.")
        lines.append("")
    lines.append("Ориентация по времени: загрузка модели на карты — от 40 с (малый квант) "
                 "до 2 мин (крупный GGUF и safetensors), замер одного профиля — около "
                 "3–4 мин; vLLM на bf16-моделях заметно дольше. Один профиль целиком — "
                 "примерно 5 минут, весь остаток очереди — ориентировочно 3 часа машинного "
                 "времени без присмотра.")
    lines.append("")
    lines.append("## Чеклист прогона (продолжение после выключения питания)")
    lines.append("")
    lines.append("Состояние прогона живёт в `results/<label>.json`, а не в памяти процесса: "
                 "готовым считается профиль, у которого в файле есть замеренные запросы. "
                 "Оборванный на середине профиль результата не оставляет и просто попадёт в прогон заново.")
    lines.append("")
    lines.append("Продолжить после включения машины:")
    lines.append("")
    lines.append("```bash")
    lines.append("cd ~/projects/bench")
    lines.append("python3 scripts/bench.py      # поднимет только те профили, у которых нет результата")
    lines.append("```")
    lines.append("")
    lines.append("Проверить, что после обрыва ничего не осталось висеть (юниты моделей и занятая VRAM):")
    lines.append("")
    lines.append("```bash")
    lines.append("systemctl --user list-units 'bench-*' --all")
    lines.append("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader")
    lines.append("python3 scripts/bench.py --force <label>   # перезапустить один профиль заново")
    lines.append("```")
    lines.append("")
    for group, items in groups.items():
        lines.append(f"**{group}**")
        lines.append("")
        for config in items:
            candidate = measured.get(config["label"]) or {}
            data = candidate if candidate and result_matches_config(candidate, config) else None or {}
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
                         f"{config.get('quant') or '—'}, {config.get('family_name') or config['family']}, "
                         f"{config['engine']}, карты {config.get('gpu_ids') or 'CPU'}, "
                         f"контекст {fmt_context(config)} — {mark}{histogram}")
        lines.append("")
    unsupported = manifest_data().get("not_supported") or []
    if unsupported:
        lines.append("## Модели лаунчера, которые стенд не может запустить")
        lines.append("")
        lines.append("Это не забытые профили, а зафиксированный факт: запуск невозможен на этом "
                     "железе или этим набором движков. Ценность записи — вопрос не поднимается заново "
                     "без новых обстоятельств (другая карта, другой движок).")
        lines.append("")
        for item in unsupported:
            lines.append(f"- `{item['ref']}` ({item['size']}) — {item['reason']} "
                         f"**Что можно сделать:** {item['what']}.")
        lines.append("")


    for group, items in groups.items():
        lines.append(f"## {group}")
        lines.append("")
        lines.append(RUN_GOAL.get(group, ""))
        lines.append("")
        for config in items:
            candidate = measured.get(config["label"]) or {}
            data = candidate if candidate and result_matches_config(candidate, config) else None
            gpus = config.get("gpu_ids") or []
            link = "CPU-бэкенд" if config.get("backend") == "cpu" else (
                ", ".join(f"GPU{index}" + (" (PCIe x1)" if index in (0, 3) else " (PCIe x16)")
                          for index in gpus) or "—")
            lines.append(f"### `{config['label']}` — {config.get('family_name') or config['family']}")
            lines.append("")
            lines.append(f"- **Зачем:** {config.get('note') or '—'}")
            lines.append(f"- **Модель:** `{config['model']}`")
            lines.append(
                f"- **Данные профиля:** весов на диске {config.get('size_gb')} ГБ, "
                f"квант {config.get('quant') or '—'}, "
                f"тип {config.get('kind') or '—'}, "
                f"контекст {fmt_context(config)}"
                + (f", вариант: {config['variant']}" if config.get("variant") else ""))
            lines.append(f"- **Движок:** {config['engine']}, карты: {link}")
            lines.append(f"- **Команда:** `{engine_args(config)}`")
            lines.append(f"- **Состояние:** {status_line(config, data)}")
            lines.append("")

    lines.append("## Что одинаково у всех профилей")
    lines.append("")
    lines.append("- Промпты ~512, 4096 и 16384 токенов, генерация 128 токенов, `temperature 0`; "
                 "каждый промпт уникален по соли, иначе префиксный кеш завышает префилл.")
    lines.append("- Перед замерами — прогрев; первый (холодный) запрос замеряется отдельно.")
    lines.append("- Дополнительно 4 параллельных запроса — чтобы увидеть, как растёт суммарный "
                 "throughput и падает скорость отдельного запроса.")
    lines.append("- Между профилями юнит движка гасится: железо общее, параллельные прогоны "
                 "исказили бы и скорость, и пики памяти.")
    lines.append("- Пик VRAM снимается с `nvidia-smi`, пик RAM — из cgroup юнита модели.")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"написано: {OUT} ({done}/{total} измерено)")


if __name__ == "__main__":
    main()
