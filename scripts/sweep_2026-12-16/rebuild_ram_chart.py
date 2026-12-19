#!/usr/bin/env python3
"""Пересборка charts/chart_ram.png: верхнее поле осей увеличено (~3 строки запаса
над самыми верхними надписями), чтобы подписи не наезжали на рамку.
Данные — задокументированные значения из отчёта (таблица RSS по окнам + состав
памяти хоста: anon 26.2, shmem 42.8/27.8, page cache 46.2, MemFree 5.0,
MemAvailable 51.3/78.0, всего 121.5 ГиБ)."""
from pathlib import Path

from chart_guard import assert_no_text_overlap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("/home/nek/projects/bench-gh/reports/ninfer-qwen4-window-depth-sweep-2026-12-16")
plt.rcParams["font.family"] = "DejaVu Sans"

windows = ["200K", "400K", "600K", "800K", "1M"]
rss = [14.1, 19.1, 21.4, 23.8, 26.5]
anon = [8.6, 11.2, 11.2, 11.2, 11.2]
shmem = [5.3, 7.7, 10.0, 12.4, 15.0]
peak_1m = 26.6

C_ANON = "#1f77b4"
C_SHMEM = "#2ca02c"
C_CACHE = "#ff7f0e"
C_FREE = "#bbbbbb"
ru = lambda v: f"{v:.1f}".replace(".", ",")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.16, 4.66), dpi=150)
xs = range(len(windows))

# --- левая панель: RSS движка по окнам (anon + shmem) ---
a1.bar(xs, anon, color=C_ANON, width=0.6, label="anon")
a1.bar(xs, shmem, bottom=anon, color=C_SHMEM, width=0.6, label="shmem")
a1.set_ylim(0, 38.0)   # верхнее поле +3 строки: суммы 26,5 и пик 26,6 не касаются рамки
a1.set_xticks(list(xs))
a1.set_xticklabels(windows)
a1.set_ylabel("ГиБ")
a1.set_title("RSS движка по окнам контекста")
for x, v in zip(xs, rss):
    a1.annotate(ru(v), (x, v), ha="center", va="bottom", fontsize=9,
                xytext=(0, 4), textcoords="offset points")
a1.annotate(f"пик под нагрузкой {ru(peak_1m)}", (4, peak_1m), ha="center",
            va="bottom", fontsize=8.5, style="italic", color="#555555",
            xytext=(0, 20), textcoords="offset points")
a1.grid(axis="y", alpha=0.3)
a1.set_axisbelow(True)

# --- правая панель: состав памяти хоста ---
host_total = 121.5
s_anon = 26.2
s_shmem_run, s_shmem_stop = 42.8, 27.8
s_cache = 46.2
s_free = 5.0
s_other_stop = round(host_total - s_shmem_stop - s_cache, 1)  # 47.5 = anon+MemFree+slab
memavail = [51.3, 78.0]

a2.bar(0, s_anon, color=C_ANON, width=0.5, label="anon")
a2.bar(0, s_shmem_run, bottom=s_anon, color=C_SHMEM, width=0.5, label="shmem")
a2.bar(0, s_cache, bottom=s_anon + s_shmem_run, color=C_CACHE, width=0.5,
       label="файловый page cache")
a2.bar(0, s_free, bottom=s_anon + s_shmem_run + s_cache, color=C_FREE, width=0.5,
       label="MemFree")
a2.bar(1, s_shmem_stop, color=C_SHMEM, width=0.5)
a2.bar(1, s_cache, bottom=s_shmem_stop, color=C_CACHE, width=0.5)
a2.bar(1, s_other_stop, bottom=s_shmem_stop + s_cache, color=C_FREE, width=0.5,
       label="остальное (anon + MemFree + slab)")
a2.set_ylim(0, 150.0)  # верхнее поле +3 строки под подписи MemAvailable над барами
a2.set_xticks([0, 1])
a2.set_xticklabels(["При работающем\nдвижке с окном 1M", "После остановки\nдвижка"],
                   fontsize=9)
a2.set_ylabel("ГиБ")
a2.set_title(f"Состав памяти хоста (всего {ru(host_total)} ГиБ)")

segs = [
    (0, s_anon / 2, f"anon {ru(s_anon)}", "white"),
    (0, s_anon + s_shmem_run / 2, f"shmem {ru(s_shmem_run)}", "white"),
    (0, s_anon + s_shmem_run + s_cache / 2, f"page cache {ru(s_cache)}", "white"),
    (1, s_shmem_stop / 2, f"shmem {ru(s_shmem_stop)}", "white"),
    (1, s_shmem_stop + s_cache / 2, f"page cache {ru(s_cache)}", "white"),
    (1, s_shmem_stop + s_cache + s_other_stop / 2, f"остальное {ru(s_other_stop)}", "#333333"),
]
for x, y, t, c in segs:
    a2.annotate(t, (x, y), ha="center", va="center", fontsize=8, color=c)
for x, v, top in zip([0, 1], memavail, [120.2, 121.5]):
    a2.annotate(f"MemAvailable {ru(v)}", (x, top + 3.5), ha="center", va="bottom",
                fontsize=8.5, style="italic", color="#555555")
a2.grid(axis="y", alpha=0.3)
a2.set_axisbelow(True)

# легенда — под обоими графиками и всеми надписями
h1, l1 = a1.get_legend_handles_labels()
h2, l2 = a2.get_legend_handles_labels()
seen, H, L = set(), [], []
for hh, ll in list(zip(h1, l1)) + list(zip(h2, l2)):
    if ll not in seen:
        seen.add(ll)
        H.append(hh)
        L.append(ll)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.legend(H, L, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3,
           frameon=False, fontsize=9)
assert_no_text_overlap(fig, "chart_ram.png")
out = R / "charts" / "chart_ram.png"
fig.savefig(out)
plt.close(fig)
print("saved", out)
