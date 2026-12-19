#!/usr/bin/env python3
"""Перестановка хвоста отчёта: приложение «Дисковый I/O» — до страниц с «Выводы»,
вывод — последняя страница.

Порядок: 1-5 (без изменений) + приложение (Стр. 6, пересборка с новым футером)
+ VRAM/Аномалии/Выводы (Стр. 7) + хвост вывода (Стр. 8).
Старый футер на оригинальных страницах 6-7 удаляется из контент-потока (последний
блок BT…ET) и заменяется оверлеем с новым номером.
"""
from pathlib import Path

from fpdf import FPDF
from pypdf import PdfReader, PdfWriter
from pypdf.generic import IndirectObject

R = Path("/home/nek/projects/bench-gh/reports/ninfer-qwen4-window-depth-sweep-2026-12-16")
FONT = Path("/usr/share/fonts/truetype/dejavu")
FOOT = "Стр. {n} — Qwen4-35B-A3B window/depth sweep, 2026-12-16"
GRAY = (110, 110, 110)


class ReportPDF(FPDF):
    foot_n = 0

    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(*GRAY)
        self.cell(0, 6, FOOT.format(n=self.foot_n), align="C")
        self.set_text_color(0, 0, 0)


def new_pdf(n):
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margin(15)
    pdf.add_font("DejaVu", "", str(FONT / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT / "DejaVuSans-Bold.ttf"))
    pdf.foot_n = n
    return pdf


# ---------- 1. приложение «Дисковый I/O» с футером Стр. 6 ----------
import json

data = json.loads((R / "diskio.json").read_text())
fmt = lambda n: f"{n:,}".replace(",", " ")

pdf = new_pdf(6)
pdf.add_page()
pdf.set_font("DejaVu", "B", 12)
pdf.cell(0, 7, "Приложение: дисковый I/O при инференсе", new_x="LMARGIN", new_y="NEXT")
pdf.ln(1)
pdf.set_font("DejaVu", "", 9.5)
pdf.multi_cell(0, 4.6,
    "Статистика — из журнал-строк движка на каждый запрос чистого прогона окна (bench + warmup). "
    "Единственный источник случайных чтений с диска во время прогона — n-gram volume (11.7 ГиБ, NVMe, "
    "блок 4 КиБ = 56 строк × 72 Б). Модель (20.9 ГиБ) читается с диска один раз при старте движка; "
    "MoE-эксперты при --partial-ram-residency стримятся из pinned RAM, а не с диска.",
    align="J", new_x="LMARGIN", new_y="NEXT")
pdf.ln(2.5)
cols = [22, 26, 34, 36, 62]
heads = ["Окно", "Запросов", "Block reads", "Время чтения, с",
         "n-gram в RAM (конец прогона)"]
pdf.set_font("DejaVu", "B", 9.5)
top = pdf.get_y()
x = 15
for w, htxt in zip(cols, heads):
    pdf.set_xy(x, top)
    pdf.multi_cell(w, 4.2, htxt, align="C", new_x="LEFT", new_y="TOP",
                   max_line_height=4.2, padding=0)
    x += w
pdf.set_xy(15, top + 8.8)
pdf.set_draw_color(150, 150, 150)
pdf.line(15, pdf.get_y(), 195, pdf.get_y())
pdf.ln(1.2)
pdf.set_font("DejaVu", "", 9.5)
for d in data:
    row = [d["window"], str(d["requests"]), fmt(d["block_reads"]),
           f'{d["read_s"]:.1f}', f'{d["held_pct_last"]:.0f}%']
    for w, v in zip(cols, row):
        pdf.cell(w, 5.6, v, align="L" if w == cols[0] else "C",
                 new_x="RIGHT", new_y="LAST")
    pdf.ln(5.6)
pdf.ln(3)
pdf.image(str(R / "charts" / "chart_disk.png"), x=15, w=180)
pdf.ln(2.5)
pdf.set_font("DejaVu", "", 9.5)
appx_bullets = [
    "Аномалия 200K: удержание n-gram-таблицы в RAM (--ngram-ram-mib auto) за прогон упало со 100% до 65–66%, остаток читался с NVMe — 462 тыс. block reads / 25.3 с на прогон окна. На 400K–1M удержание 87–100%, чтения минимальны (93–23 тыс. блоков) и в основном в начале прогона, пока таблица загружается в RAM.",
    "Данных нет: посекундные счётчики процесса /proc/<pid>/io (read_bytes, rchar, syscr/syscw) в этом свипе не снимались — точных байт и операций на прогон нет.",
    "Данных нет: RSS движка под нагрузкой снимался только для окна 1M (пик 26.6 ГиБ, раздел «Потребление host RAM»); для остальных окон доступен только RSS в покое.",
    "В будущих прогонах добавляется в отчёт: посекундная съёмка /proc/<pid>/io с разбивкой по фазам (загрузка движка / warmup / bench) и RSS движка в покое и под нагрузкой (bench-gh/scripts/io_rss_sampler.py).",
]
for b in appx_bullets:
    pdf.multi_cell(0, 4.6, "•  " + b, align="J", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(0.8)
assert pdf.pages_count == 1, f"приложение распалось на {pdf.pages_count} стр."
appx_path = Path("/tmp/opencode/appx_page6.pdf")
pdf.output(str(appx_path))

# ---------- 2. оверлеи футеров «Стр. 7» и «Стр. 8» ----------
def baseline_of(path):
    items = []

    def visit(text, cm, tm, font_dict, font_size):
        if text.strip():
            items.append(round(tm[5], 2))

    PdfReader(path).pages[0].extract_text(visitor_text=visit)
    return max(items) if items else None


def build_overlay(foot_text, path, y_top_mm):
    o = FPDF(orientation="P", unit="mm", format="A4")
    o.set_margin(15)
    o.set_auto_page_break(False)
    o.add_font("DejaVu", "", str(FONT / "DejaVuSans.ttf"))
    o.add_page()
    o.set_y(-y_top_mm)
    o.set_font("DejaVu", "", 8)
    o.set_text_color(120, 120, 120)
    o.cell(0, 6, foot_text, align="C")
    o.output(str(path))


TARGET = 20.28
overlays = {}
for n in (7, 8):
    best = None
    for y_mm in (10.4, 10.7, 10.99, 11.3, 11.6):
        p = Path(f"/tmp/opencode/ov{n}_{y_mm}.pdf")
        build_overlay(FOOT.format(n=n), p, y_mm)
        b = baseline_of(p)
        if best is None or abs(b - TARGET) < abs(best[1] - TARGET):
            best = (y_mm, b)
    y_mm, b = best
    print(f"оверлей Стр. {n}: y_top={y_mm} мм, baseline={b} pt (цель {TARGET})")
    out = Path(f"/tmp/opencode/ov{n}.pdf")
    build_overlay(FOOT.format(n=n), out, y_mm)
    overlays[n] = out

# ---------- 3. склейка + surgery футеров ----------
src = PdfReader(str(R / "report.pdf"))
assert len(src.pages) == 8, f"ожидалось 8 страниц, нашлось {len(src.pages)}"
w = PdfWriter()
for i in (0, 1, 2, 3, 4):
    w.add_page(src.pages[i])
w.add_page(PdfReader(str(appx_path)).pages[0])
for i in (5, 6):
    w.add_page(src.pages[i])

for pi, n in ((6, 7), (7, 8)):
    pg = w.pages[pi]
    c = pg["/Contents"]
    if isinstance(c, IndirectObject):
        c = c.get_object()
    data = c.get_data()
    pos = data.rfind(b"BT")
    tail = data[pos:]
    assert tail.startswith(b"BT") and b"Td" in tail and b"Tj" in tail \
        and b"ET" in tail and b"20.28" in tail, \
        f"стр {pi}: последний BT-блок не похож на футер: {tail[:100]!r}"
    c.set_data(data[:pos])
    pg.merge_page(PdfReader(str(overlays[n])).pages[0])

with open(R / "report.pdf", "wb") as f:
    w.write(f)
print("OK: страниц", len(w.pages))
