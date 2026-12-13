#!/usr/bin/env python3
"""Сборка ~/projects/bench/bench.md из манифеста и results/*.json.

Запускается после каждого прогона (и в конце), поэтому файл всегда содержит
актуальный рейтинг: недоделанные конфигурации помечены как ожидающие.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from bench_config import link_label, load_config  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "bench.md"

# Железо стенда — фиксированные факты, вписываются в отчёт (проверены на машине).
HARDWARE = {
    "gpus": "4 × NVIDIA GeForce RTX 3090, 24576 MiB каждая",
    "gpu_links": {
        0: "PCIe x1 (1 линия) — 2.5 GT/s, эффективно ~0.25 ГБ/с на чтение",
        1: "PCIe x16 — 2.5 GT/s (Gen1 текущий), max Gen3 x16",
        2: "PCIe x16 — 2.5 GT/s (Gen1 текущий), max Gen3 x16",
        3: "PCIe x1 (1 линия) — 2.5 GT/s",
    },
    "nvlink": "нет — все карты связаны через PCIe host bridge (PHB)",
    "cpu": "24 потока",
    "ram": "30 GiB всего",
    "disk": "2 × SATA SSD (~286 МБ/с), модели 1.5 ТБ на /data",
    "engines": "llama.cpp 0.5.0-dev build 11228 (cuda/vulkan/cpu), vLLM 0.30.0",
}


def params_fingerprint(config: dict) -> dict:
    """Параметры, при изменении которых старый замер перестаёт быть действительным.

    Контекст, набор карт, сплит и аргументы движка: если они разошлись с
    манифестом, результат относится к другой конфигурации и не должен попадать
    в отчёт как замер текущего профиля.
    """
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
    stored = params_fingerprint(result.get("params") or {})
    current = params_fingerprint(config)
    return stored == current


def load_results() -> dict[str, dict]:
    results = {}
    for path in sorted(RESULTS.glob("*.json")):
        # skipped.json — это список провалов, а не замер: пропускаем явно,
        # иначе на нём падает .get(label).
        if path.name == "skipped.json" or path.stat().st_size == 0:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        results[data.get("label", path.stem)] = data
    return results


def manifest() -> list[dict]:
    path = ROOT / "manifest.json"
    if not path.exists():
        subprocess.run(["python3", str(ROOT / "scripts/manifest.py")], check=True,
                       stdout=subprocess.DEVNULL, cwd=ROOT)
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["profiles"] if isinstance(data, dict) else data


def metrics(result: dict) -> dict:
    """Сводка по конфигурации: префилл на разных длинах, генерация, параллель."""
    runs = result.get("prefill_runs") or []
    cold = result.get("cold_first_request") or {}
    concurrency = result.get("concurrency_run") or {}
    prefill = [(r.get("prompt_tokens") or 0, r.get("prefill_tok_s"), r.get("prefill_tok_s_by_ttft"),
                r.get("ttft_ms"), r.get("decode_tok_s")) for r in runs]
    long_run = max(prefill, key=lambda item: item[0]) if prefill else None
    return {
        "load_s": result.get("load_to_health_s"),
        "prefill": prefill,
        "prefill_long": long_run[1] if long_run else None,
        "prefill_long_ttft": long_run[2] if long_run else None,
        "prompt_long": long_run[0] if long_run else None,
        "ttft_long_ms": long_run[3] if long_run else None,
        "decode": [item[4] for item in prefill if item[4]],
        "decode_max": max((item[4] for item in prefill if item[4]), default=None),
        "cold_ttft_ms": cold.get("ttft_ms"),
        "vram_mib": result.get("peak_vram_mib_total"),
        "ram_mib": result.get("peak_ram_mib_process"),
        "concurrency": concurrency.get("concurrency"),
        "conc_ok": concurrency.get("ok"),
        "conc_decode_per_request": concurrency.get("decode_tok_s_per_request_median"),
        "conc_decode_aggregate": concurrency.get("aggregate_decode_tok_s"),
        "conc_ttft_ms": concurrency.get("ttft_ms_median"),
        "conc_errors": "; ".join(concurrency.get("errors") or []) or "",
        "status": result.get("measure_status"),
    }


def context_tokens(config: dict) -> int | None:
    """Контекст профиля: у llama.cpp — роль -c, у vLLM — max-model-len, у TabbyAPI — max-seq-len."""
    for flag, value in config.get("llama_args") or []:
        if flag == "-c":
            return value
    return ((config.get("vllm_args") or {}).get("--max-model-len")
            or (config.get("tabby_args") or {}).get("--max-seq-len")
            or config.get("context"))


def fmt_context(config: dict) -> str:
    tokens = context_tokens(config)
    return f"{tokens / 1024:.0f}k" if tokens else "—"


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}".replace(",", " ")
    return str(value)


def fit_verdict(config: dict, data: dict) -> str:
    """Поместилась ли модель в VRAM и что было узким местом."""
    size_gb = config.get("size_gb")
    gpus = config.get("gpu_ids") or []
    vram_total = 24576 * max(1, len(gpus))
    measured = (data or {}).get("peak_vram_mib_total")
    if config.get("backend") == "cpu":
        return "CPU-прогон: веса в RAM хоста, VRAM не используется"
    if not size_gb:
        return "размер не определён"
    if measured:
        headroom = vram_total - measured
        verdict = f"в VRAM занято {measured} MiB из {vram_total} MiB (запас {headroom} MiB)"
        if headroom < 1024:
            verdict += "; впритык — KV-кеш и батчи упираются в потолок"
        return verdict
    needs = size_gb * 1024
    if needs > vram_total:
        return f"веса {size_gb} ГБ не влезают в {vram_total} MiB даже без KV — нужен сплит на больше карт"
    return f"веса {size_gb} ГБ влезают в {vram_total} MiB"


def main() -> None:
    configs = manifest()
    results = load_results()
    rows = []
    for config in configs:
        raw = results.get(config["label"]) or {}
        # замер, снятый с другими параметрами (до правки манифеста), не подставляем
        data = raw if raw and result_matches_config(raw, config) else {}
        stats = metrics(data) if data else {}
        rows.append({"config": config, "data": data, "stats": stats})

    rated = [row for row in rows if row["stats"].get("decode_max")]
    rated.sort(key=lambda row: row["stats"]["decode_max"], reverse=True)
    pending = [row for row in rows if not row["stats"].get("decode_max")]

    lines: list[str] = []
    lines.append("# Бенчмарк локальных LLM: llama.cpp и vLLM на 4 × RTX 3090")
    lines.append("")
    lines.append("Отчёт собирается скриптами из `scripts/`; каждая строка — отдельный ")
    lines.append("запуск движка с замером по фактическим токенам (SSE-поток, ")
    lines.append("`usage` от движка + собственные тайминги llama.cpp).")
    lines.append("")
    lines.append(f"Замеров в отчёте: **{len(rated)}** из {len(configs)}; ожидают прогона: {len(pending)}.")
    lines.append("")

    # --- РЕЙТИНГ ---
    lines.append("## Рейтинг по скорости генерации")
    lines.append("")
    lines.append("Рейтинг — по максимальной скорости генерации (decode, tok/s) на длинном ")
    lines.append("промпте (~16k токенов). Префилл и TTFT вынесены отдельно: у них свои ")
    lines.append("узкие места (шина, батчи), и они не коррелируют с decode.")
    lines.append("")
    lines.append("| # | Конфигурация | Модель | Размер | Квант | Контекст | Движок | Карт | Ссылка | Decode, tok/s | Префилл, tok/s | TTFT, мс |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for position, row in enumerate(rated, start=1):
        config, stats = row["config"], row["stats"]
        gpus = config.get("gpu_ids") or []
        link = link_label(gpus, load_config()["hardware"]) if gpus else "—"
        lines.append("| {} | `{}` | {} | {} ГБ | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            position, config["label"], config.get("family_name") or config["family"],
            fmt(config.get("size_gb")), config.get("quant") or "—", fmt_context(config), config.get("engine"),
            len(gpus) or "—", link,
            fmt(stats["decode_max"]), fmt(stats["prefill_long"]), fmt(stats["ttft_long_ms"]),
        ))
    lines.append("")
    if pending:
        lines.append("Ещё не измерены: " + ", ".join(f"`{row['config']['label']}`" for row in pending) + ".")
        lines.append("")

    # --- ПОЛНЫЕ МЕТРИКИ ---
    lines.append("## Все метрики по токенам")
    lines.append("")
    lines.append("`prefill` — tok/s обработки промпта (для llama.cpp — по собственному времени ")
    lines.append("`prompt_ms`, для vLLM — по TTFT); `TTFT` — время до первого токена; ")
    lines.append("`cold TTFT` — первый запрос сразу после загрузки модели; ")
    lines.append("`prefill@K` — скорость при промпте длиной K токенов; ")
    lines.append("`4 параллельно` — 4 одновременных запроса: медиана на запрос и суммарно.")
    lines.append("")
    lines.append("| Конфигурация | Загрузка | cold TTFT | TTFT (16k) | prefill | prefill@512 | prefill@4k | prefill@16k | decode | 4 параллельно (на запрос / суммарно) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in rated + pending:
        config, stats = row["config"], row["stats"]
        by_len = {item[0]: item for item in stats.get("prefill") or []}
        def at(target: int) -> str:
            candidate = min(by_len, key=lambda length: abs(length - target)) if by_len else None
            return fmt(by_len[candidate][1]) if candidate is not None else "—"
        concurrency = "—"
        if stats.get("conc_ok"):
            concurrency = "{} / {}".format(fmt(stats.get("conc_decode_per_request")),
                                           fmt(stats.get("conc_decode_aggregate")))
        lines.append("| `{}` | {} с | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            config["label"], fmt(stats.get("load_s")), fmt(stats.get("cold_ttft_ms")),
            fmt(stats.get("ttft_long_ms")), fmt(stats.get("prefill_long")),
            at(512), at(4096), at(16384), fmt(stats.get("decode_max")), concurrency,
        ))
    lines.append("")

    # --- ПАМЯТЬ ---
    lines.append("## Память")
    lines.append("")
    lines.append("| Конфигурация | Пик VRAM (все карты) | Пик RAM процесса | Веса на диске | Вместимость |")
    lines.append("|---|---|---|---|---|")
    for row in rated + pending:
        config, stats = row["config"], row["stats"]
        lines.append("| `{}` | {} MiB | {} MiB | {} ГБ | {} |".format(
            config["label"], fmt(stats.get("vram_mib")), fmt(stats.get("ram_mib")),
            fmt(config.get("size_gb")), fit_verdict(config, row["data"]),
        ))
    lines.append("")

    # --- ЖЕЛЕЗО И МЕТОДИКА ---
    lines.append("## Стенд и методика")
    lines.append("")
    lines.append(f"- GPU: {HARDWARE['gpus']}")
    for index, link in HARDWARE["gpu_links"].items():
        lines.append(f"  - GPU{index}: {link}")
    lines.append(f"- NVLink: {HARDWARE['nvlink']}")
    lines.append(f"- CPU: {HARDWARE['cpu']}; RAM: {HARDWARE['ram']}")
    lines.append(f"- Диски: {HARDWARE['disk']}")
    lines.append(f"- Движки: {HARDWARE['engines']}")
    lines.append("")
    lines.append("Каждый запуск: модель поднимается в транзиентном юните systemd с ")
    lines.append("`CUDA_VISIBLE_DEVICES` по манифесту, замер — 3 прогревающих и 3 измерительных ")
    lines.append("запроса с промптами ~512/4096/16384 токенов и генерацией 128 токенов, ")
    lines.append("плюс 4 параллельных запроса. Каждый промпт уникален по соли: без этого ")
    lines.append("префиксный кеш llama.cpp отдаёт большую часть промпта из KV и префилл ")
    lines.append("завышается в разы. Между прогонами юнит гасится и GPU освобождаются.")
    lines.append("")

    # --- ПОЧЕМУ ТАК ---
    lines.append("## Почему так: разбор по каждой конфигурации")
    lines.append("")
    lines.append(analysis(rows))
    lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"написано: {OUT} ({len(rated)}/{len(configs)} замеров)")


def analysis(rows: list[dict]) -> str:
    """Разбор «почему такая скорость»: сначала общие факторы стенда, потом по конфигурациям."""
    text: list[str] = []
    by_label = {row["config"]["label"]: row for row in rows}

    def get(label: str):
        row = by_label.get(label)
        return row["stats"] if row and row["stats"].get("decode_max") else None

    # Сквозные сравнения, которые считаются из фактических данных.
    facts: list[str] = []
    quant_pairs = [("q38-jc-iq2m-1gpu", "q38-jc-q4km-1gpu"), ("q38-jc-q4km-1gpu", "q38-jc-q6k-1gpu"),
                   ("q38-jc-q6k-1gpu", "q38-jc-q8-2gpu")]
    for small, big in quant_pairs:
        a, b = get(small), get(big)
        if a and b and a["decode_max"] and b["decode_max"]:
            facts.append(
                f"`{small}` → `{big}`: квант крупнее, decode {a['decode_max']:.0f} → {b['decode_max']:.0f} tok/s "
                f"({(b['decode_max'] / a['decode_max'] - 1) * 100:+.0f}%), префилл "
                f"{a['prefill_long']:.0f} → {b['prefill_long']:.0f} tok/s "
                f"({(b['prefill_long'] / a['prefill_long'] - 1) * 100:+.0f}%)."
            )
    link_a, link_b = get("q38-jc-q4km-gpu0-x1"), get("q38-jc-q4km-1gpu")
    if link_a and link_b:
        facts.append(
            f"PCIe x1 (`{link_a and 'q38-jc-q4km-gpu0-x1'}`) против x16 (`q38-jc-q4km-1gpu`): decode "
            f"{link_a['decode_max']:.0f} → {link_b['decode_max']:.0f} tok/s, префилл "
            f"{link_a['prefill_long']:.0f} → {link_b['prefill_long']:.0f} tok/s.")
    one, two, four = get("q38-jc-q4km-1gpu"), get("q38-jc-q4km-2gpu"), get("q38-jc-q4km-4gpu")
    if one and two and four:
        facts.append(
            f"Сплит по картам (та же модель): 1 карта {one['decode_max']:.0f} tok/s, 2 карты "
            f"{two['decode_max']:.0f}, 4 карты {four['decode_max']:.0f} tok/s decode; префилл "
            f"{one['prefill_long']:.0f} / {two['prefill_long']:.0f} / {four['prefill_long']:.0f} tok/s.")
    if facts:
        text.append("### Сквозные сравнения (из замеров)")
        text.append("")
        text.extend(f"- {fact}" for fact in facts)
        text.append("")

    ctx_pairs = [(row["stats"], row["config"]) for row in rows
                 if row["stats"].get("decode_max") and context_tokens(row["config"])]
    long_ctx = [row for row in rows if context_tokens(row["config"]) and context_tokens(row["config"]) >= 262144
                and row["stats"].get("decode_max")]
    short_ctx = [row for row in rows if context_tokens(row["config"]) and context_tokens(row["config"]) <= 32768
                 and row["stats"].get("decode_max")]
    if long_ctx and short_ctx:
        by_family: dict[str, list] = {}
        for row in long_ctx + short_ctx:
            by_family.setdefault(row["config"]["family"], []).append(row)
        pairs = [group for group in by_family.values() if len({context_tokens(r["config"]) for r in group}) > 1]
        if pairs:
            text.append("### Цена длинного контекста (тот же профиль на 32k и на максимуме)")
            text.append("")
            for group in pairs:
                group.sort(key=lambda row: context_tokens(row["config"]))
                short, long = group[0], group[-1]
                text.append(
                    f"- {short['config'].get('family_name') or short['config']['family']} "
                    f"({short['config'].get('quant')}): decode "
                    f"{short['stats']['decode_max']:.0f} → {long['stats']['decode_max']:.0f} tok/s, "
                    f"префилл {short['stats']['prefill_long']:.0f} → {long['stats']['prefill_long']:.0f} tok/s, "
                    f"TTFT {fmt(short['stats'].get('ttft_long_ms'))} → {fmt(long['stats'].get('ttft_long_ms'))} мс.")
            text.append("")

    text.append("### Общие факторы стенда")
    text.append("")
    text.append(
        "- **Ссылка PCIe решает для префилла, а не для генерации.** GPU0 и GPU3 сидят на "
        "одной линии (x1), GPU1/GPU2 — на x16. Генерация читает только веса и KV, которые "
        "уже в VRAM, поэтому x1 её почти не задевает; префилл гоняет промпт и батчи через "
        "шину, и там разница видна напрямую.")
    text.append(
        "- **NVLink отсутствует.** Все обмены между картами идут через PCIe host bridge "
        "(PHB), поэтому сплит модели на несколько карт добавляет синхронизацию на каждом "
        "шаге и не даёт линейного ускорения.")
    text.append(
        "- **30 ГБ RAM — жёсткое ограничение.** Модель, не влезающая в сумму VRAM, читается "
        "с SATA SSD (~286 МБ/с) при каждом обращении к выгруженному слою; это делает "
        "decode на порядок медленнее, чем у модели, целиком лежащей в VRAM.")
    text.append(
        "- **Квант — прямой обмен скорости на память.** Меньше бит на вес → меньше трафика "
        "памяти → быстрее decode, но и слабее качество; префилл при этом ограничен не "
        "только памятью, но и вычислительной плотностью (чем ниже квант, тем больше "
        "де-квантовки).")
    text.append("")

    text.append("### По конфигурациям")
    text.append("")
    for row in rows:
        config, data, stats = row["config"], row["data"], row["stats"]
        label = config["label"]
        if not stats.get("decode_max"):
            reason = "не измерена"
            if data and data.get("measure_status") not in (0, None):
                reason = f"запуск не удался (код {data['measure_status']}), лог `logs/{label}.log`"
            text.append(f"- **`{label}`** ({config.get('family_name') or config['family']}, "
                        f"{config.get('quant') or '—'}, {config['engine']}): {reason}.")
            continue
        gpus = config.get("gpu_ids") or []
        link = "CPU-бэкенд" if config.get("backend") == "cpu" else (
            "карты " + ", ".join(f"GPU{index} (x1)" if index in (0, 3) else f"GPU{index} (x16)" for index in gpus))
        parts = [
            f"**`{label}`** — {config.get('family_name') or config['family']}"
            f"{', MoE' if config.get('kind') == 'MoE' else ''}, {config.get('quant') or '—'}, "
            f"{config['engine']}, {link}",
            fit_verdict(config, data),
            f"загрузка {fmt(stats.get('load_s'))} с",
            f"decode {fmt(stats['decode_max'])} tok/s",
            f"префилл {fmt(stats.get('prefill_long'))} tok/s (промпт {fmt(stats.get('prompt_long'), 0)} токенов)",
            f"TTFT {fmt(stats.get('ttft_long_ms'))} мс",
            f"контекст {fmt_context(config)}",
        ]
        if stats.get("ram_mib"):
            parts.append(f"пик RAM процесса {fmt(stats['ram_mib'])} MiB")
        if stats.get("conc_ok"):
            aggregate = stats.get("conc_decode_aggregate")
            parts.append(
                f"4 параллельных запроса: по {fmt(stats.get('conc_decode_per_request'))} tok/s на запрос, "
                f"суммарно {fmt(aggregate)} tok/s "
                f"({'масштабируется' if aggregate and stats['decode_max'] and aggregate < stats['decode_max'] * 1.5 else 'суммарный потолок почти не растёт — узкое место в памяти карты'})")
        text.append("- " + "; ".join(parts) + ".")
    text.append("")
    text.append("### Что из этого следует для стенда")
    text.append("")
    text.append(
        "- Ставить на **GPU1/GPU2 (x16)**, а не на GPU0/GPU3 (x1): та же модель на той же "
        "карте, разница только в шине — и её видно в префилле.")
    text.append(
        "- **Сплит по картам только по необходимости** (модель не влезает в одну): суммарная "
        "скорость растёт слабо, а часть времени уходит на обмен через PHB.")
    text.append(
        "- **Держать рабочий набор моделей в VRAM.** Всё, что читается с SATA SSD на каждом "
        "токене, даёт непригодную скорость генерации независимо от движка.")
    text.append(
        "- **Параллельные запросы** на одной модели поднимают суммарный throughput, но "
        "опускают скорость каждого запроса: планировать под нагрузку, а не по одному клиенту.")
    return "\n".join(text)


if __name__ == "__main__":
    main()
