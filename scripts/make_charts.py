#!/usr/bin/env python3
"""Графики для полного отчёта (report.md).

Читает report_data.json (scripts/export_report_data.py) и рисует набор PNG в
каталог reports/. Требует matplotlib+numpy из .venv проекта:

    .venv/bin/python scripts/make_charts.py

Все подписи — по-русски; шрифт DejaVu Sans (есть в matplotlib по умолчанию и
содержит кириллицу).
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "reports"
DATA = ROOT / "report_data.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})

ENGINE_COLOR = {
    "llamacpp": "#2b6cb0",
    "llamacpp-vulkan": "#dd6b20",
    "llamacpp-cpu": "#718096",
    "vllm": "#38a169",
    "vllm-exl3": "#805ad5",
    "tabbyapi": "#d53f8c",
    "vllm-club3090": "#2f855a",
    "sglang": "#c05621",
    "hyperqwen": "#b7791f",
}
ENGINE_LABEL = {
    "llamacpp": "llama.cpp CUDA",
    "llamacpp-vulkan": "llama.cpp Vulkan",
    "llamacpp-cpu": "llama.cpp CPU",
    "vllm": "vLLM",
    "vllm-exl3": "exl3-vLLM",
    "tabbyapi": "TabbyAPI (ExLlamaV3)",
    "vllm-club3090": "vLLM + club-3090",
    "sglang": "SGLang + club-3090",
    "hyperqwen": "HyperQwen",
}


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def short(label: str, limit: int = 30) -> str:
    return label if len(label) <= limit else label[: limit - 1] + "…"


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  {path.relative_to(ROOT)}")


def chart_decode_rating(rows: list[dict]) -> None:
    """Горизонтальный рейтинг decode: топ-20 по максимуму."""
    top = rows[:20][::-1]
    labels = [short(r["label"]) for r in top]
    values = [r["decode_max"] for r in top]
    colors = [ENGINE_COLOR.get(r["engine"], "#888") for r in top]

    fig, ax = plt.subplots(figsize=(11, 9))
    bars = ax.barh(labels, values, color=colors, height=0.72)
    for bar, row in zip(bars, top):
        ax.text(bar.get_width() + max(values) * 0.012, bar.get_y() + bar.get_height() / 2,
                f"{row['decode_max']:.0f}", va="center", fontsize=9.5, color="#2d3748")
    ax.set_xlabel("Скорость генерации, tok/s (максимум по всем длинам промпта)")
    ax.set_title("Топ-20 конфигураций по скорости генерации (decode)", fontsize=14, pad=14)
    ax.set_xlim(0, max(values) * 1.09)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ENGINE_COLOR.values()]
    ax.legend(handles, ENGINE_LABEL.values(), loc="lower right", frameon=False, fontsize=10)
    save(fig, "01-decode-rating.png")


def chart_prefill_vs_decode(rows: list[dict]) -> None:
    """Разброс prefill vs decode — два независимых узких места.

    Подписи проставляются только у крайних точек (топ/дно по каждой оси),
    иначе на 40+ точках текст неразбираемо слипается.
    """
    subset = [r for r in rows if r["prefill_long"] and r["decode_long"]]
    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    for engine in ENGINE_COLOR:
        part = [r for r in subset if r["engine"] == engine]
        if not part:
            continue
        ax.scatter([r["prefill_long"] for r in part], [r["decode_long"] for r in part],
                   s=[max(45, (r["size_gb"] or 1) * 8) for r in part],
                   color=ENGINE_COLOR[engine], alpha=0.72, edgecolor="white", linewidth=1.1,
                   label=ENGINE_LABEL[engine])
    # Подписываем только выбросы, чтобы текст читался.
    ranked = sorted(subset, key=lambda r: r["decode_long"] * r["prefill_long"], reverse=True)
    labelled = {r["label"] for r in ranked[:4]}
    labelled |= {r["label"] for r in sorted(subset, key=lambda r: r["decode_long"])[:2]}
    labelled |= {r["label"] for r in sorted(subset, key=lambda r: r["prefill_long"], reverse=True)[:3]}
    # Точки, близкие на графике, получают разные вертикальные смещения: считаем,
    # сколько уже подписанных точек рядом (в лог-координатах), и отступаем по
    # номеру соседа. Иначе 4 конфига q35-4b с почти одинаковыми координатами
    # печатают текст друг поверх друга.
    placed: list[tuple[float, float, int]] = []
    for r in subset:
        if r["label"] not in labelled:
            continue
        x, y = r["prefill_long"], r["decode_long"]
        neighbour = sum(
            1 for px, py, _ in placed
            if abs(np.log10(y) - np.log10(py)) < 0.05 and abs(np.log10(x) - np.log10(px)) < 0.12
        )
        dy = 6 + neighbour * 15
        placed.append((x, y, neighbour))
        ax.annotate(short(r["label"], 24), (x, y), fontsize=8,
                    xytext=(8, dy), textcoords="offset points",
                    color="#2d3748",
                    arrowprops=dict(arrowstyle="-", color="#a0aec0", lw=0.6))
    ax.margins(y=0.18)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Префилл, tok/s (log)")
    ax.set_ylabel("Генерация, tok/s (log)")
    ax.set_title("Префилл против генерации: у каждой оси своё узкое место\n"
                 "(размер кружка — размер файла весов)", fontsize=13, pad=12)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, "02-prefill-vs-decode.png")


def chart_quant_scaling(rows: list[dict]) -> None:
    """Как квант Qwen3.8-27B меняет генерацию и размер.

    Берётся одно семейство (qwen3.8-27b, вариант jc) и только 256k-точки: иначе
    в одну колонку попадают разные семейства (Q6_K у jc и Q6_K_P у hau) и разные
    контексты, и столбцы перестают сравнивать одно с другим.
    """
    quant_rows = [r for r in rows
                  if r["family"] == "qwen3.8-27b"
                  and r["label"].startswith("q38-jc-")
                  and "ctx32k" not in r["label"]]
    order = ["IQ2_M", "IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
    quant_rows = [next((r for r in quant_rows if r["quant"] == q), None) for q in order]
    quant_rows = [r for r in quant_rows if r]
    if not quant_rows:
        return
    labels = [f"{r['quant']}\n{r['size_gb']:.1f} ГБ" for r in quant_rows]

    fig, ax = plt.subplots(figsize=(10.5, 6))
    x = np.arange(len(quant_rows))
    bars = ax.bar(x, [r["decode_long"] for r in quant_rows], 0.6, color="#2b6cb0")
    ax.set_xticks(x, labels, fontsize=10)
    ax.set_ylabel("tok/s")
    ax.set_title("Цена кванта: Qwen3.8-27B (JonatanColetti) в llama.cpp CUDA при 256k контексте\n"
                 "чем крупнее квант — тем точнее ответ и тем медленнее генерация", fontsize=13, pad=12)
    for bar, r in zip(bars, quant_rows):
        ax.text(bar.get_x() + bar.get_width() / 2, r["decode_long"] + 0.8,
                f"{r['decode_long']:.1f}", ha="center", fontsize=9.5)
        ax.text(bar.get_x() + bar.get_width() / 2, 1.2,
                f"{len(r['gpu_ids'])} карт", ha="center", fontsize=8, color="white")
    ax.set_ylim(0, max(r["decode_long"] for r in quant_rows) * 1.14)
    save(fig, "03-quant-scaling.png")


def chart_engine_compare(rows: list[dict]) -> None:
    """vLLM против llama.cpp на 4 параллельных запросах. Только те, кто реально
    отдал все 4 потока (conc_ok == 4), иначе столбцы несравнимы."""
    subset = [r for r in rows if r["conc_agg"] and r.get("conc_ok") == 4]
    subset.sort(key=lambda r: r["conc_agg"], reverse=True)
    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(subset))
    width = 0.4
    colors_req = ["#90cdf4" if r["engine"] != "vllm" else "#9ae6b4" for r in subset]
    colors_agg = [ENGINE_COLOR.get(r["engine"], "#888") for r in subset]
    ax.bar(x - width / 2, [r["conc_per_req"] for r in subset], width,
           label="на запрос (медиана)", color=colors_req, edgecolor="#4a5568", linewidth=0.5)
    ax.bar(x + width / 2, [r["conc_agg"] for r in subset], width,
           label="суммарно по 4 потокам", color=colors_agg)
    ax.set_xticks(x, [short(r["label"], 22) for r in subset], rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("tok/s генерации")
    ax.set_title("Параллельная нагрузка: 4 одновременных запроса\n"
                 "vLLM обгоняет llama.cpp по суммарной пропускной способности", fontsize=13, pad=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#cbd5e0", edgecolor="#4a5568"),
               plt.Rectangle((0, 0), 1, 1, color="#2b6cb0"),
               plt.Rectangle((0, 0), 1, 1, color="#38a169")]
    ax.legend(handles, ["на запрос", "суммарно, llama.cpp", "суммарно, vLLM"],
              frameon=False, fontsize=10)
    save(fig, "04-concurrency.png")


def chart_memory(rows: list[dict]) -> None:
    """Пик VRAM и RAM по конфигурациям."""
    subset = sorted(rows, key=lambda r: r["vram_mib"] or 0, reverse=True)
    labels = [short(r["label"], 26) for r in subset]
    vram = [(r["vram_mib"] or 0) / 1024 for r in subset]
    ram = [(r["ram_mib"] or 0) / 1024 for r in subset]

    fig, ax = plt.subplots(figsize=(12.5, 7))
    x = np.arange(len(subset))
    ax.bar(x, vram, 0.62, color="#805ad5", label="пик VRAM (все карты)")
    ax.bar(x, ram, 0.62, bottom=vram, color="#d69e2e", alpha=0.85, label="пик RAM процесса")
    ax.axhline(24 * 4, color="#e53e3e", linestyle="--", linewidth=1.3,
               label="потолок VRAM стенда (4 × 24 ГБ)")
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("ГиБ")
    ax.set_title("Память: пик VRAM по всем картам и пик RAM процесса движка", fontsize=13, pad=12)
    ax.legend(frameon=False, fontsize=10)
    save(fig, "05-memory.png")


def chart_load_time(rows: list[dict]) -> None:
    """Время загрузки модели против размера файла весов."""
    subset = [r for r in rows if r["load_s"] and r["size_gb"]]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for engine in ENGINE_COLOR:
        part = [r for r in subset if r["engine"] == engine]
        if not part:
            continue
        ax.scatter([r["size_gb"] for r in part], [r["load_s"] for r in part],
                   color=ENGINE_COLOR[engine], s=70, alpha=0.8,
                   edgecolor="white", linewidth=1.1, label=ENGINE_LABEL[engine])
    stacked = sorted([r for r in subset if r["load_s"] > 400], key=lambda r: r["load_s"])
    stacked_labels = {r["label"] for r in stacked}
    for r in subset:
        if r["label"] in stacked_labels:
            continue
        if r["load_s"] > 150 or r["size_gb"] > 40:
            ax.annotate(short(r["label"], 20), (r["size_gb"], r["load_s"]),
                        fontsize=7.5, xytext=(-95, 4), textcoords="offset points",
                        color="#4a5568",
                        arrowprops=dict(arrowstyle="-", color="#cbd5e0", lw=0.6))
    ax.set_xlabel("Размер файла весов, ГБ")
    ax.set_ylabel("Время до готовности отвечать, с")
    ax.set_title("Загрузка модели: размер файла и бэкенд\n"
                 "Три bf16-27B читаются с диска дольше всех (>400 с: два 50-ГБ шарда)",
                 fontsize=13, pad=12)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    # Три bf16-27B почти совпадают по обеим осям — подписи в стопку влево.
    for index, r in enumerate(stacked):
        ax.annotate(short(r["label"], 22), (r["size_gb"], r["load_s"]),
                    fontsize=7.5, xytext=(-125, 6 - index * 13), textcoords="offset points",
                    color="#2d3748",
                    arrowprops=dict(arrowstyle="-", color="#a0aec0", lw=0.6))
    ax.margins(x=0.08, y=0.14)
    save(fig, "06-load-time.png")


def chart_gpu_count(rows: list[dict]) -> None:
    """Цена сплита по картам: тот же Q4_K_M на 1/2/4 картах."""
    labels_of_interest = ["q38-jc-q4km-1gpu", "q38-jc-q4km-2gpu", "q38-jc-q4km-4gpu",
                          "q38-jc-q4km-1gpu-ctx32k", "q38-jc-q4km-gpu0-x1"]
    subset = [r for r in rows if r["label"] in labels_of_interest]
    if len(subset) < 3:
        return
    subset.sort(key=lambda r: (len(r["gpu_ids"]), r["context"] or 0))
    names = []
    for r in subset:
        gpus = r["gpu_ids"]
        link = " × ".join("x1" if g in (0, 3) else "x16" for g in gpus) or "—"
        ctx = f"{int(r['context'])//1024}k" if r["context"] else "?"
        names.append(f"{len(gpus)} карт [{link}]\n{ctx}")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.5))
    x = np.arange(len(subset))
    axes[0].bar(x, [r["decode_long"] for r in subset], 0.6, color="#2b6cb0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8, rotation=30, ha="right")
    axes[0].set_ylabel("tok/s")
    axes[0].set_title("Генерация (decode)")
    axes[1].bar(x, [r["prefill_long"] for r in subset], 0.6, color="#dd6b20")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8, rotation=30, ha="right")
    axes[1].set_ylabel("tok/s")
    axes[1].set_title("Префилл")
    for axis, field in ((axes[0], "decode_long"), (axes[1], "prefill_long")):
        for xi, r in zip(x, subset):
            axis.text(xi, r[field] * 1.015, f"{r[field]:.1f}", ha="center", fontsize=9)
        axis.set_ylim(0, max(r[field] for r in subset) * 1.16)
    fig.suptitle("Цена сплита: один и тот же файл Qwen3.8-27B Q4_K_M на разном числе карт и шинах",
                 fontsize=13.5)
    save(fig, "07-gpu-count.png")


def chart_ttft(rows: list[dict]) -> None:
    """TTFT на длинном промпте (~16k) — сколько ждать первого токена."""
    subset = [r for r in rows if r["ttft_long_ms"]]
    subset.sort(key=lambda r: r["ttft_long_ms"])
    subset = subset[:20][::-1]
    labels = [short(r["label"]) for r in subset]
    values = [r["ttft_long_ms"] / 1000 for r in subset]
    colors = [ENGINE_COLOR.get(r["engine"], "#888") for r in subset]

    fig, ax = plt.subplots(figsize=(11, 9))
    bars = ax.barh(labels, values, color=colors, height=0.72)
    for bar, r in zip(bars, subset):
        ax.text(bar.get_width() + max(values) * 0.012, bar.get_y() + bar.get_height() / 2,
                f"{r['ttft_long_ms']/1000:.1f}", va="center", fontsize=9.5, color="#2d3748")
    ax.set_xlabel("Время до первого токена при промпте ~16k, с")
    ax.set_title("Латентность TTFT: 20 конфигураций с наименьшей задержкой", fontsize=14, pad=14)
    ax.set_xlim(0, max(values) * 1.09)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ENGINE_COLOR.values()]
    ax.legend(handles, ENGINE_LABEL.values(), loc="lower right", frameon=False, fontsize=10)
    save(fig, "08-ttft.png")


def main() -> None:
    data = load()
    rows = data["rows"]
    OUT.mkdir(exist_ok=True)
    print(f"графики -> {OUT}")
    chart_decode_rating(rows)
    chart_ttft(rows)
    chart_prefill_vs_decode(rows)
    chart_quant_scaling(rows)
    chart_engine_compare(rows)
    chart_memory(rows)
    chart_load_time(rows)
    chart_gpu_count(rows)


if __name__ == "__main__":
    main()
