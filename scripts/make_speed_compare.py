#!/usr/bin/env python3
"""Обобщённый генератор графиков сравнительного отчёта «движок × окно × глубина».

Стиль повторяет утверждённые графики отчёта engine-speed-comparison-2026-12-19:
гистограммы decode/prefill/TTFT (легенда над координатным полем, значения над
столбцами) и averages.png (средние decode и prefill, сортировка медленно -> быстро).

Вход: JSON-конфиг (см. compare.config.example.json): список сетапов; каждый
сетап ссылается на results.jsonl своего прогона и перечисляет строки таблицы
результатов (depth + window + label; строки «родных» окон).
Выход: decode.png, prefill.png, ttft.png, averages.png в out_dir.

Метрики из полей results.jsonl:
  decode  -> decode_tps_server
  prefill -> prefill_tps_server
  ttft    -> ttft_client_s

Запуск:
  python3 scripts/make_speed_compare.py --config compare.config.json
"""
import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

PANELS = (
    ("decode_tps_server", "Decode, ток/с", "decode.png",
     "Скорость генерации (decode) по глубине промпта"),
    ("prefill_tps_server", "Prefill, ток/с", "prefill.png",
     "Скорость чтения контекста (prefill) по глубине промпта"),
    ("ttft_client_s", "TTFT, с", "ttft.png",
     "Время до первого токена (TTFT) по глубине промпта"),
)


def load_records(path: pathlib.Path) -> dict:
    recs = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            recs[(r["window_tag"], r["depth"])] = r
    return recs


def pick(setup: dict, root: pathlib.Path) -> dict:
    recs = load_records(root / setup["results"])
    rows = []
    for r in setup["rows"]:
        rec = recs.get((r["window"], r["depth"]))
        if rec is None:
            raise SystemExit(f"{setup['name']}: нет строки {r['window']}/{r['depth']}")
        max_cached = r.get("max_cached")
        if max_cached is not None and (rec.get("cached_tokens") or 0) > max_cached:
            raise SystemExit(f"{setup['name']}: {r['window']}/{r['depth']} "
                             f"cached_tokens > {max_cached} (не «родная» строка)")
        rows.append((r, rec))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = json.loads(pathlib.Path(args.config).read_text())
    root = pathlib.Path(args.config).resolve().parent
    out_dir = pathlib.Path(cfg["out_dir"])
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    setups = cfg["setups"]
    series = {s["name"]: pick(s, root) for s in setups}
    labels = list(series)
    colors = {s["name"]: s["color"] for s in setups}
    xlabels = [r["label"] for r, _ in series[labels[0]]]
    width = 0.8 / max(len(labels), 1)

    for key, ylabel, fname, title in PANELS:
        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        x = np.arange(len(xlabels))
        ymax = 0
        for i, label in enumerate(labels):
            y = [rec[key] for _, rec in series[label]]
            bars = ax.bar(x + (i - (len(labels) - 1) / 2) * width, y, width,
                          color=colors[label], label=label)
            for bar, yi in zip(bars, y):
                ax.text(bar.get_x() + bar.get_width() / 2, yi + max(ymax, 1) * 0.02,
                        f"{yi:,.0f}", ha="center", fontsize=8)
            ymax = max(ymax, max(y))
        ax.set_xticks(x, xlabels)
        ax.set_xlabel(cfg.get("x_label", "Глубина промпта и окно контекста (--ctx) сетапа"))
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=9, loc="lower left", mode="expand",
                  bbox_to_anchor=(0.0, 1.0, 1.0, 0.30), borderaxespad=0.0,
                  handlelength=1.6, handletextpad=0.8)
        ax.set_title(cfg.get("titles", {}).get(key, title), fontsize=12.5, pad=78)
        ax.set_ylim(0, ymax * 1.16)
        fig.savefig(out_dir / fname)
        plt.close(fig)
        print(f"  {out_dir.name}/{fname}", file=sys.stderr)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, key, title_key, title in (
        (axes[0], "decode_tps_server", "averages_decode",
         "Средний decode по глубинам 199K–996K, ток/с"),
        (axes[1], "prefill_tps_server", "averages_prefill",
         "Средний prefill по глубинам 199K–996K, ток/с"),
    ):
        means = {label: float(np.mean([rec[key] for _, rec in series[label]]))
                 for label in labels}
        order = sorted(means, key=means.get)  # медленно -> быстро
        bars = ax.bar(order, [means[l] for l in order],
                      color=[colors[l] for l in order], width=0.55)
        for bar, label in zip(bars, order):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    means[label] + max(means.values()) * 0.02,
                    f"{means[label]:,.0f}", ha="center", fontsize=10)
        ax.set_title(cfg.get("titles", {}).get(title_key, title), fontsize=12)
        ax.set_ylim(0, max(means.values()) * 1.15)
        ax.tick_params(axis="x", labelsize=8.2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=8)
    fig.tight_layout()
    fig.savefig(out_dir / "averages.png")
    plt.close(fig)
    print(f"  {out_dir.name}/averages.png", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())