#!/usr/bin/env python3
"""Сборка полного отчёта report.md: среда, методика, команды запуска,
таблицы метрик, графики и итоги.

Читает report_data.json (scripts/export_report_data.py) и PNG из reports/
(scripts/make_charts.py). Запуск целиком:

    python3 scripts/export_report_data.py
    .venv/bin/python scripts/make_charts.py
    python3 scripts/report_full.py

Отчёт производный: не править руками, пересобирать генератором.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "report_data.json"
OUT = ROOT / "report.md"

def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def fmt(value, digits: int = 1, unit: str = "", dash: str = "—") -> str:
    if value is None:
        return dash
    if isinstance(value, str):
        return value
    try:
        text = f"{value:,.{digits}f}".replace(",", "\u00a0")
    except (TypeError, ValueError):
        return str(value)
    return f"{text} {unit}".strip()


def context_label(row: dict) -> str:
    value = row.get("context")
    return f"{int(value) // 1024}k" if value else "—"


def header(data: dict) -> list[str]:
    env = data["environment"]
    engines = "\n".join(
        f"| `{name}` | `{info['path']}` | {info['version']} |"
        for name, info in env["engines"].items()
    )
    return [
        "# Полный отчёт: бенчмарк локальных LLM",
        "",
        f"Собран: **{data['generated_at']}** · измерено профилей: "
        f"**{data['measured']} из {data['planned']}**.",
        "",
        "Это развёрнутый отчёт по прогону бенчмарка: окружение и железо, "
        "методика замера, полные командные строки запуска каждой конфигурации, "
        "метрики и графики, а в конце — итоги и разбор причин. Краткая версия "
        "с рейтингом — [bench.md](bench.md); план и карточки профилей — "
        "[task.md](task.md).",
        "",
        "## 1. Стенд",
        "",
        "| Компонент | Значение |",
        "|---|---|",
        f"| ОС | {env['os']}, ядро {env['kernel']} |",
        f"| CPU | {env['cpu']} ({env['cpu_threads']} потоков) |",
        f"| RAM | {env['ram_gb']} ГБ |",
        f"| GPU | {env['gpus']} |",
        f"| Драйвер NVIDIA / CUDA | {env['driver']} / {env['cuda']} |",
        f"| Топология | {env['topology']} |",
        "",
        "### Движки",
        "",
        "| Движок (engine) | Бинарник | Версия |",
        "|---|---|---|",
        engines,
        "",
    ]


def methodology(data: dict) -> list[str]:
    rt = data["methodology"]["runtime"]
    return [
        "## 2. Методика замера",
        "",
        "Единая точка входа — `scripts/bench.py`: она собирает манифест, "
        "поднимает каждый движок в отдельном транзиентном юните "
        "`systemd --user`, замеряет и гасит его. Замер одного живого движка — "
        "`scripts/measure.py`. Разбор методики:",
        "",
        "**Один профиль = один запуск движка с фиксированным набором "
        "параметров.** Профили описаны в `bench.config.json`; раскладку по "
        "картам считает `bench_config.allocate_gpus()` по приоритету "
        "`hardware.gpu_order` (сначала быстрые карты, затем остальные).",
        "",
        "**Запросы.** После готовности движка идёт один прогревающий запрос "
        "(промпт ~512 токенов, 16 токенов ответа, в метрики не попадает), затем "
        "три измерительных запроса с промптами длиной "
        f"~{rt['prompt_tokens'].replace(',', ' / ')} токенов и генерацией "
        f"{rt['max_tokens']} токенов, плюс отдельный замер "
        f"{rt['concurrency']} параллельных запросов "
        f"(промпт {rt['concurrency_prompt_tokens']} токенов, "
        f"{rt['concurrency_max_tokens']} токенов на ответ). При флаге "
        "`--cold-start` отдельно замеряется первый холодный запрос — сразу "
        "после загрузки модели.",
        "",
        "**Уникальная соль в каждом промпте.** Без неё префиксный кеш "
        "llama.cpp отдаёт большую часть промпта из KV, и замеренный префилл "
        "оказывается завышен в разы. Соль исключает попадание в кеш.",
        "",
        "**Метрики считаются по фактическим токенам из ответа движка** "
        "(SSE-поток, поле `usage`), а не по длине отправленного текста:",
        "",
        "- **TTFT** — время от отправки запроса до первого токена ответа, мс;",
        "- **префилл** — `токены промпта / время обработки`. Для llama.cpp — "
        "по его собственному `prompt_ms`, для vLLM — по TTFT (своих таймингов "
        "vLLM не отдаёт);",
        "- **генерация (decode)** — скорость выдачи токенов после первого;",
        "- **параллельная нагрузка** — 4 одновременных запроса: медиана на "
        "запрос и суммарная пропускная способность;",
        "- **память** — пик VRAM по всем картам (`nvidia-smi`, опрос 4 раза в "
        "секунду) и пик RAM процесса движка (cgroup юнита systemd);",
        "- **загрузка** — время от запуска до готовности отвечать на `/health`.",
        "",
        "**Температура 0, генерация ограничена** — сравнение честное по "
        "скорости, но не по качеству ответов. Промпты синтетические "
        "(повторяющийся текст с солью): они дают сопоставимую длину в токенах, "
        "но не проверяют смысл ответа.",
        "",
        "**Рейтинг** строится по максимуму скорости генерации по всем длинам "
        "промпта (`decode_max`). Префилл и TTFT вынесены отдельно: у них свои "
        "узкие места (шина, батчи), и они не коррелируют с decode.",
        "",
        "**Замеры идут строго последовательно.** Железо общее; параллельные "
        "прогоны исказили бы и скорость, и пики памяти. Одновременно разрешён "
        "только один прогон (блокировка `.bench.lock`).",
        "",
        "**Идемпотентность.** Готовым считается профиль, у которого в "
        "`results/<label>.json` есть замеры запросов и `measure_status == 0`. "
        "Прогон можно прервать в любой момент (в том числе выключением "
        "питания) и продолжить той же командой — оборванный профиль "
        "перезамеряется.",
        "",
        "### Числовые параметры прогона",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Порт движка | {rt['port']} |",
        f"| Длины промптов измерительных запросов | {rt['prompt_tokens']} токенов |",
        f"| Генерация на запрос | {rt['max_tokens']} токенов |",
        f"| Параллельных запросов | {rt['concurrency']} |",
        f"| Промпт/генерация в параллельном тесте | {rt['concurrency_prompt_tokens']} / {rt['concurrency_max_tokens']} токенов |",
        f"| Таймаут ожидания готовности движка | {rt['health_timeout_s']} с |",
        f"| Таймаут одного профиля | {rt.get('test_timeout_s', '—')} |",
        f"| Пауза между профилями | {rt['settle_s']} с |",
        "",
        "### Переменные окружения",
        "",
        "Замер идёт с `CUDA_VISIBLE_DEVICES` равным списку карт профиля. "
        "Для движков семейства vLLM (и `vllm`, и `vllm-exl3`) дополнительно:",
        "",
        "```",
        "VLLM_USE_FLASHINFER_SAMPLER=0      # системный nvcc может не поддерживать флаги JIT flashinfer",
        "CUDA_HOME, PATH, LD_LIBRARY_PATH   # nvcc и libnvrtc-builtins из <vllm-venv>/lib/python*/site-packages/nvidia/cu*",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True    # меньше фрагментация VRAM",
        "LD_PRELOAD=<bench>/scripts/fix_rw_mmap.so    # снимает PROT_WRITE с приватного mmap safetensors "
        "(см. раздел 7)",
        "```",
        "",
        "Для `tabbyapi` — только `PATH` на его venv (сервер зовёт bare `ninja` "
        "при JIT) и `PYTORCH_CUDA_ALLOC_CONF`; авторизация отключена флагом "
        "`--disable-auth true`.",
        "",
    ]


def commands_section(data: dict) -> list[str]:
    lines = [
        "## 3. Команды запуска моделей",
        "",
        "Ниже — полная командная строка, с которой поднимался каждый движок "
        "(генерируется той же функцией `engine_args()` из `scripts/bench.py`, "
        "что и в самом прогоне, поэтому не может разойтись с фактом). "
        "Порт и `--host` проставляет раннер; у vLLM добавлен "
        "`--served-model-name <label>`, чтобы имя модели в API совпадало с "
        "меткой профиля.",
        "",
    ]
    by_engine: dict[str, list[dict]] = {}
    for row in data["rows"]:
        by_engine.setdefault(row["engine"], []).append(row)
    engine_title = {
        "llamacpp": "llama.cpp (CUDA)",
        "llamacpp-vulkan": "llama.cpp (Vulkan)",
        "llamacpp-cpu": "llama.cpp (CPU)",
        "vllm": "vLLM",
        "vllm-exl3": "exl3-vLLM (vLLM + exllamav3)",
        "tabbyapi": "TabbyAPI (ExLlamaV3)",
        "sglang": "SGLang",
        "external": "Внешний сервер",
    }
    slow_gpus = set(data["environment"].get("slow_gpus") or [])
    for engine, rows in by_engine.items():
        lines += [f"### {engine_title.get(engine, engine)}", ""]
        for row in sorted(rows, key=lambda r: r["label"]):
            gpus = row["gpu_ids"]
            prefix = row["env_prefix"] if gpus else "CUDA_VISIBLE_DEVICES=(пусто — CPU)"
            links = " × ".join("x1" if g in slow_gpus else "x16" for g in gpus) if gpus else "—"
            lines += [
                f"**`{row['label']}`** — {row.get('family_name') or ''}, "
                f"{row.get('quant') or ''}, {len(gpus) or '—'} карт [{links}], "
                f"контекст {context_label(row)}",
                "",
                "```",
                f"{prefix} \\",
                row["command"],
                "```",
                "",
            ]
    return lines


def top20_section(data: dict) -> list[str]:
    rows = data["rows"][:20]
    lines = [
        "## 4. Таблица 20 лучших конфигураций",
        "",
        "Отсортировано по максимальной скорости генерации (`decode_max` — максимум "
        "по всем длинам промпта, обычно достигается на коротком промпте). Вторая "
        "колонка decode — генерация на длинном промпте (~16k токенов), том же, "
        "на котором считаются префилл и TTFT; именно она используется для "
        "честного сравнения на длинном контексте.",
        "",
        "| # | Конфигурация | Модель | Квант | Движок | Карт | Контекст | Размер | Decode max, tok/s | Decode 16k, tok/s | Prefill 16k, tok/s | TTFT, с | 4 паралл., tok/s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(rows, start=1):
        conc = row.get("conc_agg")
        lines.append(
            f"| {index} | `{row['label']}` | {row.get('family_name') or '—'} "
            f"| {row.get('quant') or '—'} | {row['engine']} "
            f"| {len(row['gpu_ids']) or '—'} | {context_label(row)} "
            f"| {fmt(row.get('size_gb'))} ГБ "
            f"| **{fmt(row['decode_max'])}** "
            f"| {fmt(row['decode_long'])} "
            f"| {fmt(row['prefill_long'])} "
            f"| {fmt((row['ttft_long_ms'] or 0) / 1000, 1)} "
            f"| {fmt(conc)} |"
        )
    lines += [
        "",
        "![Топ-20 по скорости генерации](reports/01-decode-rating.png)",
        "",
        "![Латентность TTFT](reports/08-ttft.png)",
        "",
    ]
    return lines


def env_metric_to_float(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def memory_section(data: dict) -> list[str]:
    rows = sorted(data["rows"], key=lambda r: r["vram_mib"] or 0, reverse=True)
    lines = [
        "## 5. Параметры запуска, память и время загрузки",
        "",
        "Полные параметры каждой конфигурации: карты и шины, контекст, "
        "загрузка, пики памяти.",
        "",
        "| Конфигурация | Движок | Карты | Шины | Контекст | Загрузка, с | Пик VRAM, МиБ | Пик RAM, МиБ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    slow_gpus = set(data["environment"].get("slow_gpus") or [])
    for row in rows:
        gpus = row["gpu_ids"]
        links = " × ".join("x1" if g in slow_gpus else "x16" for g in gpus) if gpus else "—"
        lines.append(
            f"| `{row['label']}` | {row['engine']} "
            f"| {', '.join(map(str, gpus)) or 'CPU'} "
            f"| {links} | {context_label(row)} "
            f"| {fmt(row.get('load_s'))} "
            f"| {fmt(row.get('vram_mib'), 0)} "
            f"| {fmt(row.get('ram_mib'), 0)} |"
        )
    lines += [
        "",
        "![Память](reports/05-memory.png)",
        "",
        "![Время загрузки](reports/06-load-time.png)",
        "",
    ]
    return lines


def all_metrics_section(data: dict) -> list[str]:
    lines = [
        "## 6. Все метрики по токенам",
        "",
        "`prefill` — токены промпта в секунду; `prefill@K` — при промпте "
        "заданной длины; `decode` — токены ответа в секунду после первого; "
        "`4 паралл.` — 4 одновременных запроса (медиана на запрос / суммарно).",
        "",
        "| Конфигурация | Загрузка, с | TTFT 16k, с | prefill | prefill@512 | prefill@4k | prefill@16k | decode (16k) | decode max | 4 паралл. (запрос / суммарно) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in data["rows"]:
        conc = "—" if row.get("conc_per_req") is None else (
            f"{fmt(row['conc_per_req'])} / {fmt(row.get('conc_agg'))}")
        lines.append(
            f"| `{row['label']}` | {fmt(row.get('load_s'))} "
            f"| {fmt((row['ttft_long_ms'] or 0) / 1000, 1)} "
            f"| {fmt(row.get('prefill_long'))} "
            f"| {fmt(row.get('prefill_512'))} "
            f"| {fmt(row.get('prefill_4096'))} "
            f"| {fmt(row.get('prefill_16384'))} "
            f"| {fmt(row.get('decode_long'))} "
            f"| **{fmt(row.get('decode_max'))}** "
            f"| {conc} |"
        )
    lines += [
        "",
        "![Префилл против генерации](reports/02-prefill-vs-decode.png)",
        "",
        "![Параллельная нагрузка](reports/04-concurrency.png)",
        "",
        "![Цена кванта](reports/03-quant-scaling.png)",
        "",
        "![Цена сплита по картам](reports/07-gpu-count.png)",
        "",
    ]
    return lines


def notes_section(data: dict) -> list[str]:
    return [
        "## 7. Замечания о запуске и обходы проблем",
        "",
        "Типовые проблемы, которые учитывает раннер и которые стоит проверить "
        "при переносе на новый стенд.",
        "",
        "**1. Большие shard'ы safetensors не маппятся в память.** Некоторые "
        "версии `safetensors` маппят файл весов приватным **записываемым** mmap "
        "(`PROT_READ|PROT_WRITE`), а ядро Linux при `vm.overcommit_memory=0` "
        "отказывает, если файл больше свободной RAM и кеша: "
        "`unable to mmap ... Cannot allocate memory (12)`. Без root-прав для "
        "изменения `vm.overcommit_memory` лишний `PROT_WRITE` снимается на лету "
        "LD_PRELOAD-шимом `scripts/fix_rw_mmap.c` (собирается "
        "`scripts/build_fix_rw_mmap.sh`; `bench.py` подключает его для vLLM, "
        "если файл `.so` собран).",
        "",
        "**2. NVRTC не находит builtins.** При JIT-компиляции FP8-ядер "
        "`libnvrtc` из пакета `nvidia/cu*` ищет `libnvrtc-builtins.so` по пути "
        "загрузчика. Раннер добавляет каталоги `nvidia/*/lib` из venv движка "
        "в `LD_LIBRARY_PATH` и выставляет `CUDA_HOME` на `nvidia/cu*`.",
        "",
        "**3. vLLM отвечает 404 на запросы.** Без `--served-model-name` vLLM "
        "регистрирует модель под путём каталога, а замер шлёт метку профиля — "
        "поэтому `bench.py` всегда добавляет `--served-model-name <label>`.",
        "",
        "**4. Сбой одной GPU блокирует запуск остальных.** При аппаратной ошибке "
        "(Xid, потеря карты на шине) инициализация NVML/CUDA может падать даже "
        "для процессов на живых картах. Перед прогоном проверяйте состояние "
        "карт через `nvidia-smi`.",
        "",
    ]


def unsupported_section(data: dict) -> list[str]:
    lines = [
        "## 8. Что не измерено и почему",
        "",
        "Зафиксированные ограничения: запуск невозможен на этом железе или "
        "этим набором движков. Запись нужна, чтобы не возвращаться к невозможной "
        "конфигурации без изменения условий.",
        "",
        "| Что | Размер | Почему не измерено | Что можно сделать |",
        "|---|---|---|---|",
    ]
    if not data["not_supported"]:
        lines.append("| — | — | записей нет | — |")
    for item in data["not_supported"]:
        reason = item["reason"].replace("\n", " ")
        what = item["what"]
        lines.append(f"| `{item['ref']}` | {item['size']} | {reason} | {what} |")
    lines.append("")
    return lines


def totals_section(data: dict) -> list[str]:
    rows = data["rows"]
    if not rows:
        return [
            "## 9. Итоги",
            "",
            "Пока нет ни одного успешного замера. Добавьте профили в "
            "`bench.config.json` и запустите `python3 scripts/bench.py`.",
            "",
        ]
    fastest = rows[0]
    slowest = rows[-1]
    best_conc = max((r for r in rows if r.get("conc_agg")), key=lambda r: r["conc_agg"] or 0, default=None)

    by_family: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("family") and row.get("size_gb"):
            by_family.setdefault(row["family"], []).append(row)
    quant_example = None
    for family_rows in by_family.values():
        by_cards: dict[int, list[dict]] = {}
        for row in family_rows:
            by_cards.setdefault(len(row["gpu_ids"]), []).append(row)
        for same_cards in by_cards.values():
            if len(same_cards) >= 2:
                same_cards.sort(key=lambda r: r["size_gb"])
                quant_example = (same_cards[0], same_cards[-1])
                break
        if quant_example:
            break

    lines = [
        "## 9. Итоги",
        "",
        f"Измерено **{data['measured']} из {data['planned']} конфигураций**.",
        "",
        "### Что показали замеры",
        "",
        f"- **Самая быстрая конфигурация** — `{fastest['label']}` "
        f"({fastest.get('family_name') or fastest.get('family') or '—'}, {fastest.get('quant') or '—'}): "
        f"**{fmt(fastest['decode_max'])} tok/s** генерации, "
        f"{fmt(fastest['prefill_long'])} tok/s префилла, TTFT "
        f"{fmt((fastest['ttft_long_ms'] or 0) / 1000, 1)} с на длинном промпте.",
        f"- **Самая медленная** — `{slowest['label']}`: "
        f"{fmt(slowest['decode_max'])} tok/s (разрыв с лидером — "
        f"{fastest['decode_max'] / slowest['decode_max']:.1f}×)." if slowest.get("decode_max") else "",
    ]
    if quant_example:
        smallest, biggest = quant_example
        lines.append(
            f"- **Цена кванта** ({quant_example[0].get('family_name') or smallest.get('family')}): "
            f"от `{smallest['quant']}` ({smallest['size_gb']:.1f} ГБ, {fmt(smallest['decode_max'])} tok/s) "
            f"до `{biggest['quant']}` ({biggest['size_gb']:.1f} ГБ, {fmt(biggest['decode_max'])} tok/s) "
            "при одинаковом числе карт.")
    if best_conc:
        lines.append(
            f"- **Лучший параллелизм** — `{best_conc['label']}`: "
            f"{fmt(best_conc['conc_agg'])} tok/s суммарно при "
            f"{fmt(best_conc['conc_per_req'])} tok/s на запрос.")
    lines += [
        "",
        "### Как интерпретировать результаты",
        "",
        "**Префилл и генерация ограничены разными ресурсами.** Префилл — "
        "compute-bound обработка промпта; генерация — memory-bound чтение весов "
        "на каждый токен. Поэтому квантование обычно сильнее ускоряет decode, "
        "а ширина PCIe и размер батча сильнее влияют на TTFT.",
        "",
        "**Сплит по картам нужен для ёмкости, а не для линейного ускорения.** "
        "Несколько GPU позволяют разместить веса и KV-кеш большой модели, но "
        "обмен активациями между картами добавляет накладные расходы на каждом шаге.",
        "",
        "**Движок выбирается под нагрузку.** Для одиночного потока важна "
        "эффективность decode и поддержка нужных квантов; для параллельных "
        "запросов — continuous batching и управление KV-кешем. Спекулятивное "
        "декодирование на синтетических промптах даёт завышенную оценку по "
        "сравнению с реальными текстами — сверяйте с эссе/кодом.",
        "",
        "### Как воспроизвести",
        "",
        "```bash",
        "python3 scripts/bench.py                     # до-прогнать неизмеренные профили",
        "python3 scripts/bench.py --status            # только пересобрать краткие отчёты",
        "",
        "# полный отчёт (этот файл):",
        "python3 scripts/export_report_data.py",
        ".venv/bin/python scripts/make_charts.py",
        "python3 scripts/report_full.py",
        "```",
        "",
    ]
    return [line for line in lines if line != ""]


def main() -> None:
    data = load()
    parts: list[str] = []
    parts += header(data)
    parts += methodology(data)
    parts += commands_section(data)
    parts += top20_section(data)
    parts += memory_section(data)
    parts += all_metrics_section(data)
    parts += notes_section(data)
    parts += unsupported_section(data)
    parts += totals_section(data)
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"написано: {OUT} ({len(parts)} строк)")


if __name__ == "__main__":
    main()
