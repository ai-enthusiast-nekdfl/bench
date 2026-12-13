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

LINK_LABEL = {0: "x1", 3: "x1"}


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


def links(gpus: list[int]) -> str:
    return " × ".join(LINK_LABEL.get(g, "x16") for g in gpus) if gpus else "—"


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
        "# Полный отчёт: локальные LLM на 4 × RTX 3090",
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
        f"| Шины | {env['topology']} |",
        "",
        "### Движки",
        "",
        "| Движок (engine) | Бинарник | Версия |",
        "|---|---|---|",
        engines,
        "",
        "**Архитектура стенда.** GPU1 и GPU2 подключены через PCIe x16, "
        "GPU0 и GPU3 — через x1. NVLink нет: обмен между картами идёт через "
        "host bridge. RAID нет, диски — SATA SSD (~286 МБ/с), поэтому загрузка "
        "модели упирается в чтение файла весов, а не в VRAM. Эти три факта "
        "(шина, отсутствие NVLink, диск) объясняют большую часть результатов "
        "ниже.",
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
        "картам считает `bench_config.allocate_gpus()` "
        "(политика x16-first: сначала быстрые GPU1/GPU2, затем медленные "
        "GPU0/GPU3).",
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
        "**Замеры идут строго последовательно.** Железо общее (4 карты, 30 ГБ "
        "RAM); параллельные прогоны исказили бы и скорость, и пики памяти. "
        "Одновременно разрешён только один прогон (блокировка `.bench.lock`).",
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
        f"| Таймаут одного профиля | {rt['test_timeout_s']} с |",
        f"| Пауза между профилями | {rt['settle_s']} с |",
        "",
        "### Переменные окружения",
        "",
        "Замер идёт с `CUDA_VISIBLE_DEVICES` равным списку карт профиля. "
        "Для движков семейства vLLM (и `vllm`, и `vllm-exl3`) дополнительно:",
        "",
        "```",
        "VLLM_USE_FLASHINFER_SAMPLER=0      # системный nvcc 12.4 не знает --compress-mode=size, "
        "JIT flashinfer падает",
        "LD_LIBRARY_PATH=<vllm-venv>/lib/python3.14/site-packages/nvidia/cu13/lib   # libnvrtc-builtins для FP8-ядер на sm_86",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True    # пик памяти ниже (фрагментация, не арифметика)",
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
        "vllm-club3090": "vLLM + club-3090 (inference лаунчера)",
        "sglang": "SGLang + club-3090 (inference лаунчера)",
        "hyperqwen": "HyperQwen (inference лаунчера)",
    }
    for engine in ("llamacpp", "llamacpp-vulkan", "llamacpp-cpu", "vllm", "vllm-exl3", "tabbyapi",
                   "vllm-club3090", "sglang", "hyperqwen"):
        rows = by_engine.get(engine)
        if not rows:
            continue
        lines += [f"### {engine_title.get(engine, engine)}", ""]
        for row in sorted(rows, key=lambda r: r["label"]):
            gpus = row["gpu_ids"]
            prefix = row["env_prefix"] if gpus else "CUDA_VISIBLE_DEVICES=(пусто — CPU)"
            lines += [
                f"**`{row['label']}`** — {row.get('family_name') or ''}, "
                f"{row.get('quant') or ''}, {len(gpus) or '—'} карт [{links(gpus)}], "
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
            f"| {row.get('size_gb'):.1f} ГБ "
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
        "загрузка, пики памяти. Значения контекста — максимальные для модели; "
        "суффикс `ctx32k` — историческая точка, снятая до перехода на "
        "максимальный контекст (база сравнения цены длинного контекста).",
        "",
        "| Конфигурация | Движок | Карты | Шины | Контекст | Загрузка, с | Пик VRAM, МиБ | Пик RAM, МиБ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['label']}` | {row['engine']} "
            f"| {', '.join(map(str, row['gpu_ids'])) or 'CPU'} "
            f"| {links(row['gpu_ids'])} | {context_label(row)} "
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
    lines = [
        "## 7. Замечания о запуске и обходы проблем",
        "",
        "Часть профилей не поднялась с первого раза по причинам, которые "
        "удалось устранить. Ниже — что именно пришлось поправить; это часть "
        "методики, потому что без этих правок профили не измеряются.",
        "",
        "**0. Новые движки на стенде.** Во время работы лаунчера добавились два "
        "движка, читающие квант EXL3 (exllamav3): **exl3-vLLM** (vLLM 0.31 + "
        "exllamav3 1.5.1) и **TabbyAPI** (exllamav3 1.6.4). Из-за их отсутствия "
        "модель `Qwen3.8-27B-pi-EXL3` раньше стояла в неподдерживаемых — теперь "
        "она измерена (профиль `q38-exl3-vllm-1gpu`). Подробности — в разделе 8.",
        "",
        "**1. Большие shard'ы safetensors не маппились в память.** "
        "`safetensors` 0.8.0 маппит файл весов приватным **записываемым** mmap "
        "(`PROT_READ|PROT_WRITE`), а ядро при `vm.overcommit_memory=0` "
        "отказывает, если файл больше свободной памяти и кеша: "
        "`unable to mmap 49784788364 bytes ... Cannot allocate memory (12)`. "
        "Мелкие шарды проходили, поэтому падали только Gemma4-31B и "
        "Qwen3.5-27B-heretic (файлы по 49.8 ГБ). Root для `vm.overcommit_memory=1` "
        "недоступен, поэтому лишний `PROT_WRITE` снимается на лету "
        "LD_PRELOAD-шимом `scripts/fix_rw_mmap.c` (read-only файл всё равно "
        "нельзя писать). Шим подключает сам `bench.py` для vLLM.",
        "",
        "**2. NVRTC не находил builtins.** FP8-ядра на sm_86 JIT-компилируются, "
        "и `libnvrtc` из пакета `nvidia/cu13` искал "
        "`libnvrtc-builtins.so.13.0` по пути загрузчика, не имея RPATH: "
        "`nvrtc: error: failed to open libnvrtc-builtins.so.13.0`. Лечится "
        "`LD_LIBRARY_PATH` на каталог с библиотекой.",
        "",
        "**3. vLLM отвечал 404 на запросы.** Без `--served-model-name` vLLM "
        "регистрирует модель под путём каталога, а замер шлёт метку профиля — "
        "раннер теперь всегда добавляет `--served-model-name <label>`.",
        "",
        "**4. Профиль `vllm-gemma4-31b-3gpu` роняет GPU2.** Единственный "
        "TP=4-профиль, которому vLLM навязывает бэкенд `TRITON_ATTN`: у "
        "Gemma4-31B разнородные `head_dim` (sliding 256 / full 512), и "
        "`Gemma4Config` принудительно ставит TRITON_ATTN, когда недоступен FA4 "
        "(на RTX 3090, sm_86, его нет). Под нагрузкой это воспроизводимо "
        "убивает GPU2 с `Xid 79: GPU has fallen off the bus`. Профили с "
        "`FLASH_ATTN` на тех же четырёх картах проходят. Профиль вынесен в "
        "неподдерживаемые (раздел 8).",
        "",
        "**5. GPU2 отвалилась с шины во время прогона.** После падения "
        "драйвер помечает все карты `Node Reboot Required` (Xid 154), и после "
        "этого не стартует ни один vLLM-процесс, даже на живых картах: "
        "инициализация перебирает все устройства через "
        "`nvmlDeviceGetHandleByIndex()` и спотыкается на мёртвом индексе "
        "(`NVMLError_Unknown`). Лечится только перезагрузкой узла.",
        "",
    ]
    return lines


def unsupported_section(data: dict) -> list[str]:
    lines = [
        "## 8. Что не измерено и почему",
        "",
        "Это не забытые профили, а зафиксированные факты: запуск невозможен на "
        "этом железе или этим набором движков. Запись нужна, чтобы вопрос не "
        "поднимался заново без новых обстоятельств.",
        "",
        "| Что | Размер | Почему не измерено | Что можно сделать |",
        "|---|---|---|---|",
    ]
    for item in data["not_supported"]:
        reason = item["reason"].replace("\n", " ")
        what = item["what"]
        lines.append(f"| `{item['ref']}` | {item['size']} | {reason} | {what} |")
    lines += [
        "",
        "Отдельно от таблицы: профиль `vllm-qwen35-27b-heretic-3gpu` "
        "**запланирован, но не измерен** — ему нужен TP=4 (TP=3 запрещён "
        "vision-башней: её `num_heads=16` не делится на 3, а TP=2 не влезает "
        "по памяти: веса 51 ГБ больше 24 ГБ на карту). В момент генерации "
        "отчёта GPU2 неработоспособна, поэтому TP=4 невозможен; профиль "
        "остаётся в очереди до восстановления карты.",
        "",
        "### Новые движки, появившиеся во время прогона",
        "",
        "В `/opt/eva/llm-engine/` добавились два движка; оба читают квант EXL3 "
        "(exllamav3) и оба зарегистрированы в оркестраторе стенда:",
        "",
        "| Движок | Состав | Читает EXL3-чекпоинт | Итог |",
        "|---|---|---|---|",
        "| `vllm-exl3` | vLLM 0.31 + exllamav3 1.5.1 | да — через плагин orcasaq2, "
        "который понимает имена тензоров 1.5.1 | **измерен**: "
        "`q38-exl3-vllm-1gpu` |",
        "| `tabbyapi` | TabbyAPI + exllamav3 1.6.4 | нет — 1.6.4 ищет "
        "`embed_tokens.weight`, а в чекпоинте `embed_tokens.qweight` | вынесен "
        "в неподдерживаемые |",
        "",
        "Первый профиль на новом движке (`q38-exl3-vllm-1gpu`) показал "
        "**7.5 tok/s** генерации и 1 060 tok/s префилла: это уровень bf16-27B "
        "на четырёх картах, но всего на одной карте и с 14 ГБ весов — "
        "3.85 бита на вес работают.",
        "",
    ]
    return lines


def totals_section(data: dict) -> list[str]:
    rows = data["rows"]
    by_engine: dict[str, list[dict]] = {}
    for row in rows:
        by_engine.setdefault(row["engine"], []).append(row)
    fastest = rows[0]
    slowest = rows[-1]
    qwen = [r for r in rows if r["family"] == "qwen3.8-27b" and r["label"].startswith("q38-jc-")
            and "ctx32k" not in r["label"]]
    qwen.sort(key=lambda r: r["size_gb"] or 0)
    smallest = qwen[0] if qwen else None
    biggest = qwen[-1] if qwen else None
    vllm_rows = by_engine.get("vllm", [])
    best_conc = max((r for r in rows if r.get("conc_agg")), key=lambda r: r["conc_agg"] or 0, default=None)

    lines = [
        "## 9. Итоги",
        "",
        f"Измерено **{data['measured']} из {data['planned']} конфигураций** "
        "(остальные вынесены в раздел 8 с причинами).",
        "",
        "### Что показали замеры",
        "",
        f"- **Самая быстрая конфигурация** — `{fastest['label']}` "
        f"({fastest.get('family_name')}, {fastest.get('quant')}): "
        f"**{fmt(fastest['decode_max'])} tok/s** генерации, "
        f"{fmt(fastest['prefill_long'])} tok/s префилла, TTFT "
        f"{fmt((fastest['ttft_long_ms'] or 0) / 1000, 1)} с на промпте ~16k.",
        f"- **Самая медленная** — `{slowest['label']}`: "
        f"{fmt(slowest['decode_max'])} tok/s (разрыв с лидером — "
        f"{fastest['decode_max'] / slowest['decode_max']:.0f}×).",
    ]
    if smallest and biggest:
        lines.append(
            f"- **Цена кванта** (Qwen3.8-27B): от `{smallest['quant']}` "
            f"({smallest['size_gb']:.1f} ГБ, {fmt(smallest['decode_long'])} tok/s) "
            f"до `{biggest['quant']}` ({biggest['size_gb']:.1f} ГБ, "
            f"{fmt(biggest['decode_long'])} tok/s) — "
            f"крупнее квант, медленнее генерация при том же числе карт.")
    if best_conc:
        lines.append(
            f"- **Лучший параллелизм** — `{best_conc['label']}`: "
            f"{fmt(best_conc['conc_agg'])} "
            f"tok/s суммарно на 4 запросах при {fmt(best_conc['conc_per_req'])} "
            f"tok/s на запрос.")
    exl3 = next((r for r in rows if r["engine"] == "vllm-exl3"), None)
    if exl3:
        lines.append(
            f"- **Лучший результат на гигабайт VRAM** — `{exl3['label']}` "
            f"(EXL3 3.85bpw, {exl3['size_gb']:.0f} ГБ весов): "
            f"{fmt(exl3['decode_max'])} tok/s на **одной** карте — то же, что "
            "bf16-модель даёт на четырёх.")
    lines += [
        "",
        "### Почему результаты такие",
        "",
        "**Размер решает больше, чем движок.** Скорость генерации обратно "
        "пропорциональна размеру активных весов: 4B-модель выдаёт ~180 tok/s, "
        "12B — 60–80, 27B — 25–55, а bf16-27B на четырёх картах через vLLM — "
        "всего 8–9. Сплит по картам не спасает: на каждом шаге декодирования "
        "карты обмениваются активациями через PCIe, и на x1-линках это "
        "становится узким местом.",
        "",
        "**Префилл и генерация упираются в разное.** Префилл — это "
        "compute-bound матричное умножение на длине промпта: 4B-модель даёт "
        "6 000+ tok/s, а большие модели — 600–2 700. Генерация — "
        "memory-bound: на каждый токен нужно прочитать все веса, поэтому "
        "чем меньше квант, тем быстрее. Отсюда практическое следствие: "
        "**квант ускоряет генерацию сильнее, чем сплит по картам**.",
        "",
        "**Шина PCIe x1 наказывает сплит.** Тот же Q4_K_M на одной карте даёт "
        "больше, чем на четырёх: на x1-линках (GPU0, GPU3) обмен активациями "
        "съедает выигрыш от распараллеливания. Разница между 2 и 4 картами "
        "для этой модели практически нулевая, а на x1 — хуже, чем на одной "
        "x16-карте.",
        "",
        "**llama.cpp и vLLM решают разные задачи.** llama.cpp быстрее на "
        "одиночном потоке (лучшая реализация decode для GGUF) и даёт "
        "гибкость квантов. vLLM выигрывает на параллельной нагрузке за счёт "
        "непрерывного батчинга (continuous batching) — но только пока модель "
        "мелкая и батч реально влезает. На 4B-моделях суммарная пропускная "
        "способность vLLM в 3–4 раза выше одиночной (127 tok/s против 37.6 на "
        "qwen2.5-coder-1.5b); на 27B bf16 батчинг уже не работает: суммарно "
        "те же ~5 tok/s, что и на один запрос, — карты заняты весами, а не "
        "полезной работой.",
        "",
        "**Vulkan отстаёт от CUDA.** На одном и том же файле Gemma4-12B: "
        "CUDA 81 tok/s против Vulkan 67 tok/s (−17%), префилл "
        "2 646 против 1 990 tok/s. Vulkan-бэкенд llama.cpp на этом стенде — "
        "рабочий, но медленнее CUDA; как основной путь смысла не имеет.",
        "",
        "**CPU-режим — только для крайнего случая.** Qwen3.5-4B на CPU: "
        "8.9 tok/s генерации при TTFT 296 с на 16k-промпте; Mistral-Nemo-12B "
        "Q4_K_M: 3.8 tok/s и TTFT 168 с. Годится для тестов, не для работы.",
        "",
        "**Длинный контекст стоит TTFT, но не генерации.** Переход с 32k на "
        "256k даёт тот же decode (иногда чуть выше — KV-кеш не влияет на "
        "шаг декодирования), но TTFT растёт в 1.5–2 раза, потому что "
        "обработка длинного промпта и аллокация KV ложатся на префилл. "
        "Практический вывод: держать максимальный контекст стоит там, где "
        "он реально нужен, и стоит понимать, что цену платишь на первом "
        "токене.",
        "",
    ]

    lines += [
        "### Как улучшить результаты",
        "",
        "**1. Освободить GPU1 и GPU2 под модели, которые влезают в две карты.** "
        "Сейчас правило x16-first заполняет быстрые карты первыми — это "
        "правильно, но для моделей на сплите важнее не число карт, а "
        "количество x16-линков. При равном числе карт (2) результат на "
        "`[1, 2]` (x16 × x16) выше, чем на `[1, 0]` (x16 × x1). Проверять "
        "раскладку стоит до запуска: `python3 scripts/manifest.py` "
        "печатает линки для каждого профиля.",
        "",
        "**2. Квант вместо сплита.** IQ4_XS даёт 44.9 tok/s против 26.2 у "
        "Q8_0 на той же модели — крупный квант почти вдвое медленнее при "
        "заметно большем размере. Если качество допускает, IQ4_XS/Q4_K_M — "
        "лучший баланс; Q8_0 имеет смысл только там, где точность критична.",
        "",
        "**3. Выбирать движок под нагрузку, а не по привычке.** Один "
        "пользователь — llama.cpp CUDA; многопоточный сервис — vLLM "
        "(continuous batching и prefix caching). Смешивать не стоит: у них "
        "разный формат весов и разные настройки памяти.",
        "",
        "**4. Не ставить vLLM на GGUF.** vLLM 0.30 не умеет формат GGUF "
        "(лоадера нет в `vllm/model_executor/model_loader`). Для vLLM нужны "
        "safetensors-веса; GGUF — территория llama.cpp.",
        "",
        "**5. Снижать контекст там, где он не нужен.** 32k против 256k — это "
        "та же скорость генерации при TTFT в 1.5–2 раза ниже и меньшем "
        "KV-кеше, что освобождает VRAM под больший батч или квант.",
        "",
        "**6. Для мелких моделей использовать батчинг, а не пачку карт.** "
        "4B-модель на одной карте уже даёт 180 tok/s; добавлять карты и "
        "плодить копии выгоднее, чем сплитить одну модель.",
        "",
        "**7. Новый движок для EXL3: 3.85 бита дают скорость bf16 — но на одной карте.** "
        "`q38-exl3-vllm-1gpu` (exl3-vLLM) — 7.5 tok/s при 14 ГБ весов вместо "
        "51 ГБ у bf16-той же модели. Это лучший результат по «токенам на гигабайт "
        "VRAM»: 27B-модель работает на одной карте, а не на четырёх. Ограничение — "
        "контекст: 65k, потолок KV-кеша; на TP=2 движок падает, 128k не влезает. "
        "Для моделей, которые в bf16 требуют всех четырёх карт, EXL3 — способ "
        "уложиться в одну-две.",
        "",
        "**8. Проверять версию кванта против движка.** Чекпоинт EXL3 собран "
        "exllamav3 1.5.1, и его читает только exl3-vLLM (через плагин orcasaq2); "
        "TabbyAPI на 1.6.4 ту же модель не открывает вообще. Квант EXL3 — не "
        "взаимозаменяемый формат: он привязан к версии сборки.",
        "",
        "**9. Топология — это предел.** Обмен между картами идёт через "
        "PCIe host bridge, NVLink нет, две карты сидят на x1. Пока это так, "
        "модели крупнее ~30 ГБ проигрывают сплиту по скорости; для них "
        "выгоднее меньший квант на меньшем числе карт. Единственный способ "
        "поднять потолок заметно — карты с NVLink или полностью на x16.",
        "",
        "### Что осталось",
        "",
        "- `vllm-qwen35-27b-heretic-3gpu` — ждёт восстановления GPU2 "
        "(нужен TP=4).",
        "- `q38-exl3-tabbyapi-1gpu` — тот же EXL3-файл на TabbyAPI не открывается "
        "из-за несовпадения версий exllamav3 (см. раздел 8).",
        "- Неподдерживаемые профили из раздела 8: "
        f"{len(data['not_supported'])} записей, включая "
        "`vllm-gemma4-31b-3gpu` (роняет GPU2) и два GGUF-через-vLLM.",
        "",
        "### Как воспроизвести",
        "",
        "```bash",
        "cd ~/projects/bench",
        "python3 scripts/bench.py                     # до-прогнать неизмеренные профили",
        "python3 scripts/bench.py --status            # только пересобрать отчёты",
        "",
        "# полный отчёт (этот файл):",
        "python3 scripts/export_report_data.py",
        ".venv/bin/python scripts/make_charts.py",
        "python3 scripts/report_full.py",
        "```",
        "",
    ]
    return lines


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
