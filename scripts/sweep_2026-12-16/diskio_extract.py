#!/usr/bin/env python3
"""Извлечение дисковой статистики (n-gram block reads) из engine-логов свипа.

Считаются только чистые прогоны driver3 (диапазоны по driver.log).
Сегментация: строки запросов относятся к последнему 'engine ready' выше по файлу.
"""
import json
import re
from pathlib import Path

from chart_guard import assert_no_text_overlap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("/home/nek/projects/bench-gh/reports/ninfer-qwen4-window-depth-sweep-2026-12-16")

# чистые прогоны driver3: (start, end) по driver.log
CLEAN = {
    "w200k": ("20:07:27", "20:13:29"),
    "w400k": ("20:13:29", "20:19:26"),
    "w600k": ("20:19:26", "20:28:10"),
    "w800k": ("20:28:10", "20:39:15"),
    "w1m":   ("20:39:15", "21:24:05"),
}
WINDOWS = ["w200k", "w400k", "w600k", "w800k", "w1m"]
TAGS = {"w200k": "200K", "w400k": "400K", "w600k": "600K", "w800k": "800K", "w1m": "1M"}

READY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})\.\d+\s+INFO\s+engine ready")
NGRAM_RE = re.compile(
    r"n-gram rows (\d+) \((\d+) cached, (\d+) from RAM \(([\d.]+)% of the blocks held\), "
    r"(\d+) block reads, ([\d.]+) s"
)


def secs(hhmmss):
    h, m, s = (int(x) for x in hhmmss.split(":"))
    return h * 3600 + m * 60 + s


def parse_window(tag):
    path = R / f"{tag}.engine.log"
    lo, hi = CLEAN[tag]
    lo, hi = secs(lo), secs(hi)
    cur_in = False
    cur_ts = 0
    out = {"tag": tag, "window": TAGS[tag], "requests": 0, "block_reads": 0,
           "read_s": 0.0, "held_pcts": [], "instances_clean": 0, "rows_total": 0}
    for line in path.read_text(errors="ignore").splitlines():
        m = READY_RE.match(line)
        if m:
            cur_ts = secs(m.group(2))
            cur_in = lo <= cur_ts <= hi
            if cur_in:
                out["instances_clean"] += 1
            continue
        if not cur_in or "request:" not in line:
            continue
        m = NGRAM_RE.search(line)
        if m:
            out["requests"] += 1
            out["rows_total"] += int(m.group(1))
            out["held_pcts"].append(float(m.group(4)))
            out["block_reads"] += int(m.group(5))
            out["read_s"] += float(m.group(6))
    out["held_pct_last"] = out["held_pcts"][-1] if out["held_pcts"] else None
    out["read_s"] = round(out["read_s"], 2)
    return out


def make_chart(data):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=150)
    xs = range(len(data))
    tags = [d["window"] for d in data]
    reads = [d["block_reads"] for d in data]
    held = [d["held_pct_last"] for d in data]
    rd = [d["read_s"] for d in data]

    b1 = a1.bar(xs, [max(r, 1) for r in reads], color="#4C78A8", width=0.6)
    a1.set_yscale("log")
    a1.set_ylim(1, 3e6)
    # Явные тики в диапазоне оси: иначе локатор рисует 10^-1 и 10^7 сверх
    # рамки, и их подписи висят над осью / упираются в заголовок.
    a1.set_yticks([1, 10, 100, 1000, 10000, 100000, 1000000])
    a1.set_xticks(list(xs))
    a1.set_xticklabels(tags)
    a1.set_ylabel("block reads (n-gram volume, лог. шкала)")
    a1.set_title("Чтения n-gram volume с диска за прогон окна")
    for x, r, t in zip(xs, reads, rd):
        a1.annotate(f"{r:,}\n{t:.1f} с".replace(",", " "), (x, max(r, 1)),
                    ha="center", va="bottom", fontsize=8.5,
                    xytext=(0, 3), textcoords="offset points")
    a1.grid(axis="y", alpha=0.3)
    a1.set_axisbelow(True)

    b2 = a2.bar(xs, held, color="#E45756" if held[0] < 90 else "#4C78A8", width=0.6)
    a2.set_ylim(0, 112)
    # Тик 120 сверх ylim рисовал подпись поверх заголовка панели — тики явно.
    a2.set_yticks([0, 20, 40, 60, 80, 100])
    a2.set_xticks(list(xs))
    a2.set_xticklabels(tags)
    a2.set_ylabel("доля n-gram, удержанная в RAM, %")
    a2.set_title("Удержание n-gram-таблицы в RAM (--ngram-ram-mib auto)")
    for x, h in zip(xs, held):
        a2.annotate(f"{h:.0f}%", (x, h), ha="center", va="bottom", fontsize=9,
                    xytext=(0, 3), textcoords="offset points")
    a2.grid(axis="y", alpha=0.3)
    a2.set_axisbelow(True)

    fig.suptitle("Дисковый I/O при инференсе: чтения n-gram volume (11.7 Гб, NVMe, блок 4 КиБ)",
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    assert_no_text_overlap(fig, "chart_disk.png")
    out = R / "charts" / "chart_disk.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    data = [parse_window(t) for t in WINDOWS]
    (R / "diskio.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    for d in data:
        print(d["window"], "reqs", d["requests"], "inst", d["instances_clean"],
              "reads", d["block_reads"], "s", d["read_s"], "held", d["held_pct_last"])
    p = make_chart(data)
    print("chart:", p)


if __name__ == "__main__":
    main()
