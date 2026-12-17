#!/usr/bin/env python3
"""Полная пересборка отчёта:
- стр.1: метки полей отдельной строкой, содержимое ниже (фикс наезжания);
- стр.5: «Потребление host RAM» с новым графиком (верхнее поле +3 строки);
- стр.8: приложение «Дисковый I/O».
Порядок: новый стр.1 + оригинал стр.2-4 + новая стр.5 + оригинал стр.6-7 + стр.8.
"""
import json
from pathlib import Path

from fpdf import FPDF
from pypdf import PdfReader, PdfWriter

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


# ---------------- стр. 1: титул + методология + ключевые результаты ----------------
FIELDS = [
    ("Дата измерения:", "2026-12-16, 20:07–21:36 (локальное время)"),
    ("Стенд:", "1× RTX 3090 24 ГиБ (GPU2), host RAM 121.5 ГиБ, PCIe ~11 ГиБ/с"),
    ("Движок:", "eva-optimized-ninfer-3090 (llm-launcher, plugin 37)"),
    ("Модель:", "WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090 (IQ4_XS, MTP draft 3)"),
    ("Промпты:", "префиксы одного корпуса (дамп исходников vLLM): 2K ⊂ 199K ⊂ 400K ⊂ 600K ⊂ 800K ⊂ 996K токенов"),
    ("Параметры запроса:", "stream, temperature 0, max_tokens 512, OpenAI /v1/chat/completions"),
    ("Методология:", "каждый прогон — свежий запуск движка (чистые кэши, cached_tokens=0); "
     "warmup-гейт: 2 подряд разминки ≥150 ток/с; TTFT — клиентский, prefill/decode — серверные "
     "timings (predicted_per_second), сверены с клиентскими (расхождение <1%)"),
    ("Параллельная нагрузка:", "на хосте всюду шла агентская сессия (собственный инференс-движок LLM "
     "на отдельной GPU) и до 19:30 — сторонний бенчмарк на третьей GPU; общие ресурсы — CPU-ядра и "
     "host RAM; сами замеры велись на одном GPU при max-concurrency 1, параллельных запросов к "
     "тестируемому движку не было"),
    ("Флаги (постоянные):", "--kv-dtype int8 --spec mtp --draft-tokens 3 --ngram-ram-mib auto "
     "--partial-ram-residency --prefill-cpu-share 0.4 --host-context-mib 2560 --max-concurrency 1 "
     "--prefill-chunk 4096 --mtp-joint-acceptance --gdn-async-commit --shared-expert-stream "
     "--gdn-head-map; менялись только --max-context/--kv-capacity"),
]
KEY_BULLETS = [
    "decode зависит от ОКНА, а не от глубины промпта: в окне 1M он плоский (83–96 ток/с) от 2K до 996K токенов; между окнами 258–262 (200–400K) → 174 (600K) → 131 (800K) → 85–88 (1M);",
    "механизм: KV int8 растёт с 2.4 до 12.3 ГиБ и вытесняет VRAM-фреймы MoE-экспертов (94.7% → 35.2% experts в VRAM); остальные 1033 → 7112 experts живут в pinned RAM (2.7 → 12.3 ГиБ) и стримятся по PCIe при каждом прогоне;",
    "prefill зависит от обоих факторов: 2566 ток/с (200K@199K) → 1615 ток/с (1M@996K), −37%;",
    "TTFT линеен по глубине: ≈0.63 мс/токен в окне 1M (77.8 с → 113.4 с при смене окна 200K→1M на глубине 199K);",
    "практический вывод: если окно >400K не нужно — держать 200–400K: decode в ~3 раза быстрее, TTFT на 199K-промпте в ~1.5 раза меньше.",
]

pdf = new_pdf(1)
pdf.add_page()
pdf.set_font("DejaVu", "B", 15)
pdf.multi_cell(0, 7.5, "Бенчмарк Qwen4-35B-A3B (NInfer): влияние размера окна контекста и глубины промпта на скорость",
               new_x="LMARGIN", new_y="NEXT")
pdf.ln(3)
pdf.set_font("DejaVu", "", 10)
for label, content in FIELDS:
    pdf.set_font("DejaVu", "B", 10)
    pdf.cell(0, 5.0, label, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 10)
    pdf.multi_cell(0, 4.8, content, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.6)
pdf.ln(1)
pdf.set_font("DejaVu", "B", 12)
pdf.cell(0, 7, "Ключевые результаты", new_x="LMARGIN", new_y="NEXT")
pdf.ln(1)
pdf.set_font("DejaVu", "", 10)
for b in KEY_BULLETS:
    pdf.multi_cell(0, 4.8, "•  " + b, align="J", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(0.8)
assert pdf.pages_count == 1, f"стр.1 распалась на {pdf.pages_count} стр."
p1 = Path("/tmp/opencode/page1.pdf")
pdf.output(str(p1))

# ---------------- стр. 5: Потребление host RAM ----------------
ram_rows = [
    ["200K", "14,1", "8,6", "5,3", "2,7 ГиБ / 1033", "2,5", "—"],
    ["400K", "19,1", "11,2", "7,7", "5,0 ГиБ / 2522", "2,5", "—"],
    ["600K", "21,4", "11,2", "10,0", "7,3 ГиБ / 3984", "2,5", "—"],
    ["800K", "23,8", "11,2", "12,4", "9,7 ГиБ / 5473", "2,5", "—"],
    ["1M", "26,5", "11,2", "15,0", "12,3 ГиБ / 7112", "2,5", "26,6"],
]
heads = ["Окно", "RSS\nдвижка,\nГиБ", "anon", "shmem",
         "pinned slots\n(experts)", "host\ntier", "Пик RSS,\nГиБ"]
widths = [18, 30, 17, 17, 44, 24, 30]

pdf = new_pdf(5)
pdf.add_page()
pdf.set_font("DejaVu", "B", 12)
pdf.cell(0, 7, "Потребление host RAM", new_x="LMARGIN", new_y="NEXT")
pdf.ln(1)
pdf.image(str(R / "charts" / "chart_ram.png"), x=15, w=180)
pdf.ln(4)
pdf.set_font("DejaVu", "B", 12)
top = pdf.get_y()
x = 15
for w, htxt in zip(widths, heads):
    pdf.set_xy(x, top)
    pdf.multi_cell(w, 4.4, htxt, align="C", new_x="LEFT", new_y="TOP",
                   max_line_height=4.4, padding=0)
    x += w
pdf.set_xy(15, top + 13.6)
pdf.set_draw_color(150, 150, 150)
pdf.line(15, pdf.get_y(), 195, pdf.get_y())
pdf.ln(1.2)
pdf.set_font("DejaVu", "", 12)
for row in ram_rows:
    for w, v in zip(widths, row):
        pdf.cell(w, 6.2, v, align="L" if w == widths[0] else "C",
                 new_x="RIGHT", new_y="LAST")
    pdf.ln(6.2)
pdf.ln(3)
pdf.set_font("DejaVu", "", 8.5)
pdf.multi_cell(0, 4.2,
    "Пик RSS замерялся только для окна 1M — под 996K-токенным промптом; для остальных окон показан RSS в покое (нагрузка не подавалась).",
    new_x="LMARGIN", new_y="NEXT")
pdf.ln(2.5)
pdf.set_font("DejaVu", "", 9.5)
pdf.multi_cell(0, 4.6,
    "Замерялось напрямую по /proc/<pid>/status и smaps_rollup процесса ninfer-serve (окно 1M, GPU2), для остальных окон — RSS в покое после загрузки весов. Всего памяти на хосте 121.5 ГиБ. При работающем движке с окном 1M: MemFree 5.0 ГиБ, файловый page cache 46.2 ГиБ, shmem (pinned-слоты всех четырёх движков) 42.8 ГиБ, anon всех процессов 26.2 ГиБ, MemAvailable 51.3 ГиБ. После остановки тестируемого движка MemAvailable 78.0 ГиБ, shmem 27.8 ГиБ, файловый page cache не изменился (46.2 ГиБ). Page cache вытесняемый ядром первым и в MemAvailable уже учтён, поэтому низкий MemFree не означает реальный дефицит памяти.",
    align="J", new_x="LMARGIN", new_y="NEXT")
pdf.ln(2.5)
ram_bullets = [
    "Движок с окном 1M держит 26.5 ГиБ RSS: 11.25 ГиБ anon (рабочие буферы, staging-буферы prefill, MTP) + 15.04 ГиБ shmem (pinned slots экспертов 12.3 ГиБ + host tier context cache 2.5 ГиБ).",
    "Под 996K-токенным промптом пик RSS 26.6 ГиБ — рост относительно покоя ~0.1 ГиБ: KV-кэш 1M токенов живёт в VRAM (12.03 ГиБ) и не создаёт host-спайка.",
    "RSS растёт с окном: 14.1 ГиБ (200K) → 19.1 ГиБ (400K) → 26.5 ГиБ (1M); основная часть прироста — shmem (pinned slots экспертов), anon-часть меняется слабо.",
    "Объявленные движком аллокации (slots + host tier) занижают реальный footprint: 14.8 ГиБ против 26.5 ГиБ фактического RSS — разница это anon-буферы, о которых движок не отчитывается в логе.",
]
for b in ram_bullets:
    pdf.multi_cell(0, 4.6, "•  " + b, align="J", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(0.8)
assert pdf.pages_count == 1, f"RAM-страница распалась на {pdf.pages_count} стр."
ram_page = Path("/tmp/opencode/ram_page.pdf")
pdf.output(str(ram_page))

# ---------------- стр. 8: приложение «Дисковый I/O» ----------------
data = json.loads((R / "diskio.json").read_text())
fmt = lambda n: f"{n:,}".replace(",", " ")

pdf = new_pdf(8)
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
n_app = pdf.pages_count
assert n_app == 1, f"приложение распалось на {n_app} стр."
app = Path("/tmp/opencode/app_page.pdf")
pdf.output(str(app))

# ---------------- склейка ----------------
main = PdfReader("/tmp/opencode/report_9p_backup.pdf")
assert len(main.pages) == 9, f"ожидалось 9 страниц, нашлось {len(main.pages)}"
p1r = PdfReader(str(p1))
ramr = PdfReader(str(ram_page))
appr = PdfReader(str(app))
w = PdfWriter()
w.add_page(p1r.pages[0])          # новая стр.1
for i in (1, 2, 3):               # оригинальные стр.2-4
    w.add_page(main.pages[i])
w.add_page(ramr.pages[0])         # новая стр.5 (RAM)
for i in (5, 6):                  # оригинальные стр.6-7
    w.add_page(main.pages[i])
for p in appr.pages:              # приложение
    w.add_page(p)
with open(R / "report.pdf", "wb") as f:
    w.write(f)
print("OK: страниц", len(w.pages))
