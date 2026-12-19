#!/usr/bin/env python3
"""Графики и сравнительный отчёт: NInfer vs seppia(unsloth) vs seppia(swift).

Строит гистограммы (столбцы по конфигурациям на каждой глубине):
- charts в отчётах seppia-unsloth и seppia-swift (decode/prefill/TTFT vs глубина);
- отчёт engine-speed-comparison-2026-12-19 (3 гистограммы + averages).

Запуск: .venv/bin/python scripts/make_engine_compare_2026-12-19.py
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

NINFER = REPORTS / "ninfer-qwen4-window-depth-sweep-2026-12-16"
UNSLORTH = REPORTS / "seppia-0.8.0-qwen4-window-depth-sweep-2026-12-19"
SWIFT = REPORTS / "seppia-0.8.0-swift-qwen4-window-depth-sweep-2026-12-19"
COMPARE = REPORTS / "engine-speed-comparison-2026-12-19"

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

# Имена сетапов — используются в подписях графиков и в отчётах.
SETUP_A = "Сетап 1 — NInfer v0.26.0-rtx3090 — WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090"
SETUP_B = "Сетап 2 — seppia v0.8.0 (cu134) — ukisai/Swift-Qwen4-35B-A3B-GGUF IQ4_XS"
SETUP_C = "Сетап 3 — seppia v0.8.0 (cu134) — unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS"

SETUPS = [
    ("NInfer", SETUP_A, {"color": "#e53e3e"}),
    ("seppia · Swift", SETUP_B, {"color": "#dd6b20"}),
    ("seppia · unsloth", SETUP_C, {"color": "#2b6cb0"}),
]

SHORT = {s[0]: s[1].split(" — ")[0] for s in SETUPS}
LABEL_COLOR = "#1a202c"


def fmt_duration(seconds: float) -> str:
    total = int(round(seconds))
    if total < 60:
        return f"{total} с"
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days} д")
    if hours:
        parts.append(f"{hours} ч")
    if minutes:
        parts.append(f"{minutes} мин")
    if secs or not parts:
        parts.append(f"{secs} с")
    return " ".join(parts)


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def seppia_chart(rows: list[dict], out_dir: pathlib.Path, setup_id: str) -> None:
    out_dir.mkdir(exist_ok=True)
    rows = [r for r in rows if not r.get("cached_tokens")]
    labels = [{"p2k": "2K", "p200k": "199K", "p400k": "400K", "p600k": "600K",
               "p800k": "800K", "p996k": "996K"}[r["depth"]] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    panels = (
        ("decode_tps_server", "Decode, ток/с", False),
        ("prefill_tps_server", "Prefill, ток/с", False),
        ("ttft_client_s", "TTFT", True),
    )
    for ax, (key, ylabel, is_time) in zip(axes, panels):
        y = [r[key] for r in rows]
        bars = ax.bar(labels, y, color="#2b6cb0", width=0.6)
        for bar, yi in zip(bars, y):
            text = fmt_duration(yi) if is_time else f"{yi:.0f}"
            ax.text(bar.get_x() + bar.get_width() / 2, yi + max(y) * 0.025,
                    text, ha="center", fontsize=8.5, color=LABEL_COLOR)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11.5)
        ax.set_ylim(0, max(y) * 1.18)
        if is_time:
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _p: fmt_duration(v)))
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle(f"Скорости по глубине промпта (чистый кэш) — {setup_id}",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sup = fig._suptitle.get_window_extent(renderer)
    for ax in axes:
        if sup.overlaps(ax.title.get_window_extent(renderer)):
            raise RuntimeError(
                f"charts-speed.png ({setup_id}): suptitle перекрывает заголовок панели")
    fig.savefig(out_dir / "charts-speed.png")
    plt.close(fig)
    print(f"  {out_dir.name}/charts-speed.png")


def native_rows(rows: list[dict], window_by_depth: dict[str, str]) -> dict[str, dict]:
    """Строки «родного» окна: каждая глубина в минимальном подходящем окне."""
    out = {}
    for r in rows:
        want = window_by_depth.get(r["depth"])
        # Небольшой prefix-cache-hit от warmup (<=2k токенов) допустим:
        # серверный prefill-rate всё равно считается по prompt_ms.
        if want and r["window_tag"] == want and (r.get("cached_tokens") or 0) <= 2000:
            out[r["depth"]] = r
    return out


DEPTH_ORDER = ["p200k", "p400k", "p600k", "p800k", "p996k"]
NATIVE = {"p200k": "w200k", "p400k": "w400k", "p600k": "w600k",
          "p800k": "w800k", "p996k": "w1m"}
DEPTH_LABEL = {"p200k": "199K\n--ctx 200K", "p400k": "400K\n--ctx 400K",
               "p600k": "600K\n--ctx 600K", "p800k": "800K\n--ctx 800K",
               "p996k": "996K\n--ctx 1M"}


def comparison_histograms(series: dict[str, dict[str, dict]]) -> None:
    out = COMPARE / "charts"
    out.mkdir(parents=True, exist_ok=True)
    labels = list(series)
    colors = {s[0]: s[2]["color"] for s in SETUPS}
    width = 0.26
    panels = (
        ("decode_tps_server", "Decode, ток/с", "decode.png",
         "Скорость генерации (decode) по глубине промпта", False),
        ("prefill_tps_server", "Prefill, ток/с", "prefill.png",
         "Скорость чтения контекста (prefill) по глубине промпта", False),
        ("ttft_client_s", "TTFT", "ttft.png",
         "Время до первого токена (TTFT) по глубине промпта", True),
    )
    x = np.arange(len(DEPTH_ORDER))
    for key, ylabel, name, title, is_time in panels:
        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        rot90 = is_time or len(labels) >= 4
        ymax = 0
        for i, label in enumerate(labels):
            y = [series[label][d][key] for d in DEPTH_ORDER]
            bars = ax.bar(x + (i - 1) * width, y, width,
                          color=colors[label], label=SHORT[label])
            for bar, yi in zip(bars, y):
                text = fmt_duration(yi) if is_time else f"{yi:.0f}"
                ax.text(bar.get_x() + bar.get_width() / 2, yi + ymax_hint(y),
                        text, ha="center", va="bottom",
                        rotation=90 if rot90 else 0,
                        fontsize=8.5, color=LABEL_COLOR)
            ymax = max(ymax, max(y))
        ax.set_xticks(x, [DEPTH_LABEL[d] for d in DEPTH_ORDER])
        ax.set_xlabel("Глубина промпта и окно контекста (--ctx) сетапа")
        ax.set_ylabel(ylabel)
        if is_time:
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _p: fmt_duration(v)))
        # Легенда — над координатным полем, текст не заходит на столбцы.
        legend = ax.legend(frameon=False, fontsize=9, loc="lower left", mode="expand",
                           bbox_to_anchor=(0.0, 1.0, 1.0, 0.30), borderaxespad=0.0,
                           handlelength=1.6, handletextpad=0.8)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend_h_pt = legend.get_window_extent(renderer).height * 72.0 / fig.dpi
        title_lines = title.count("\n") + 1
        ax.set_title(title, fontsize=12.5, pad=legend_h_pt + 30.0)
        fig.canvas.draw()
        if ax.title.get_window_extent(renderer).y0 < legend.get_window_extent(renderer).y1:
            raise RuntimeError(f"charts/{name}: заголовок перекрывает легенду "
                               f"(строк заголовка={title_lines}, легенда={legend_h_pt:.1f}pt)")
        ax.set_ylim(0, ymax * (1.30 if is_time else (1.22 if rot90 else 1.16)))
        fig.canvas.draw()
        boxes = [t.get_window_extent(renderer) for t in ax.texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i].overlaps(boxes[j]):
                    raise RuntimeError(f"charts/{name}: подписи значений перекрываются")
        fig.savefig(out / name)
        plt.close(fig)
        print(f"  charts/{name}")

    # Средние по пяти глубинам: decode и prefill.
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, key, title in (
        (axes[0], "decode_tps_server", "Средний decode по глубинам 199K–996K, ток/с"),
        (axes[1], "prefill_tps_server", "Средний prefill по глубинам 199K–996K, ток/с"),
    ):
        means = {label: np.mean([series[label][d][key] for d in DEPTH_ORDER])
                 for label in labels}
        order = sorted(means, key=means.get)  # медленно -> быстро
        bars = ax.bar([label for label in order], [means[label] for label in order],
                      color=[colors[label] for label in order], width=0.55)
        for bar, label in zip(bars, order):
            ax.text(bar.get_x() + bar.get_width() / 2, means[label] + max(means.values()) * 0.02,
                    f"{means[label]:.0f}", ha="center", fontsize=10, color=LABEL_COLOR)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, max(means.values()) * 1.15)
        ax.tick_params(axis="x", labelsize=8.2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([SHORT[label] for label in order], rotation=8)
    fig.tight_layout()
    fig.savefig(out / "averages.png")
    plt.close(fig)
    print("  charts/averages.png")


def ymax_hint(values: list[float]) -> float:
    return max(values) * 0.02


def main() -> None:
    seppia_chart(load(UNSLORTH / "results.jsonl"), UNSLORTH, SHORT["seppia · unsloth"])
    seppia_chart(load(SWIFT / "results.jsonl"), SWIFT, SHORT["seppia · Swift"])

    series = {
        "NInfer": native_rows(load(NINFER / "results.jsonl"), NATIVE),
        "seppia · Swift": native_rows(load(SWIFT / "results.jsonl"), NATIVE),
        "seppia · unsloth": native_rows(load(UNSLORTH / "results.jsonl"), NATIVE),
    }
    for label, rows in series.items():
        missing = [d for d in DEPTH_ORDER if d not in rows]
        if missing:
            raise SystemExit(f"{label}: нет строк {missing}")
    comparison_histograms(series)

    print("\nСводка (родные окна, чистый кэш):")
    for label, rows in series.items():
        dec = np.mean([rows[d]["decode_tps_server"] for d in DEPTH_ORDER])
        pre = np.mean([rows[d]["prefill_tps_server"] for d in DEPTH_ORDER])
        ttft = np.mean([rows[d]["ttft_client_s"] for d in DEPTH_ORDER])
        print(f"  {label:18s} decode={dec:6.1f}  prefill={pre:6.1f}  ttft={ttft:6.1f}")


if __name__ == "__main__":
    main()