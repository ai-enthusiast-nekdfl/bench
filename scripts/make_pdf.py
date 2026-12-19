#!/usr/bin/env python3
"""Сборка PDF из markdown-отчётов.

Из report.md и всех документов, на которые он ссылается (bench.md, task.md),
делается PDF с встроенными графиками. Гиперссылок в PDF нет: ссылки
превращаются в обычный текст, а изображения встраиваются как картинки.

    .venv/bin/python scripts/make_pdf.py            # report.md + связанные
    .venv/bin/python scripts/make_pdf.py readme.md  # конкретный файл

Зависимости (в .venv проекта):

    .venv/bin/pip install weasyprint markdown

Результат — <имя>.pdf рядом с исходным .md.
"""
from __future__ import annotations

import pathlib
import re
import sys

import markdown
from weasyprint import HTML, CSS

ROOT = pathlib.Path(__file__).resolve().parent.parent

CSS_TEXT = """
@page { size: A4; margin: 15mm 13mm 17mm 13mm; }
body { font-family: "DejaVu Sans", sans-serif; font-size: 9.5pt; line-height: 1.45;
       color: #1a202c; }
h1 { font-size: 20pt; color: #1a365d; border-bottom: 2.5px solid #2b6cb0;
     padding-bottom: 6px; margin: 0 0 14px 0; }
h2 { font-size: 14pt; color: #2c5282; margin: 20px 0 8px 0;
     border-bottom: 1px solid #cbd5e0; padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 11.5pt; color: #2d3748; margin: 15px 0 6px 0; page-break-after: avoid; }
h4 { font-size: 10pt; color: #4a5568; margin: 12px 0 4px 0; page-break-after: avoid; }
p { margin: 6px 0; }
table { border-collapse: collapse; width: 100%; margin: 9px 0; font-size: 6.9pt;
        page-break-inside: auto; }
th { background: #2b6cb0; color: #fff; text-align: left; padding: 4px 4px;
     font-weight: 600; }
td { border-bottom: 1px solid #e2e8f0; padding: 3px 4px; vertical-align: top; }
tr { page-break-inside: avoid; }
tr:nth-child(even) td { background: #f7fafc; }
/* Числа и метрики не переносим: иначе "6 164.1" рвётся на две строки. */
td code, th code { white-space: nowrap; }
/* Длинные идентификаторы (хэши, коммиты, имена файлов) помечаются {.brk}
   в markdown и переносятся внутри слова, чтобы не наезжать на соседние поля. */
code.brk { white-space: normal; word-break: break-all; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 7.8pt;
       background: #edf2f7; padding: 1px 3px; border-radius: 3px; color: #1a202c; }
pre { background: #f7fafc; border: 1px solid #e2e8f0; border-left: 3px solid #2b6cb0;
      border-radius: 4px; padding: 7px 9px; margin: 7px 0; page-break-inside: avoid;
      white-space: pre-wrap; word-break: break-all; }
pre code { background: none; padding: 0; font-size: 7.2pt; line-height: 1.35; }
img { max-width: 100%; display: block; margin: 10px auto;
      page-break-inside: avoid; border: 1px solid #e2e8f0; border-radius: 4px; }
blockquote { border-left: 3px solid #cbd5e0; margin: 8px 0; padding: 2px 12px;
             color: #4a5568; }
ul, ol { margin: 6px 0; padding-left: 20px; }
li { margin: 2.5px 0; }
a { color: inherit; text-decoration: none; }
strong { color: #1a202c; }
"""


def md_files_linked(start: pathlib.Path) -> list[pathlib.Path]:
    """report.md и все .md, на которые он ссылается (транзитивно)."""
    seen: list[pathlib.Path] = []
    queue = [start]
    while queue:
        path = queue.pop(0)
        if path in seen or not path.exists():
            continue
        seen.append(path)
        for target in re.findall(r"\]\(([^)]+\.md)\)", path.read_text(encoding="utf-8")):
            candidate = (path.parent / target).resolve()
            if candidate not in seen:
                queue.append(candidate)
    return seen


def to_html(md_path: pathlib.Path) -> str:
    text = md_path.read_text(encoding="utf-8")

    # Ссылки на .md-документы: текст показываем, но указываем на PDF-версию,
    # потому что в PDF гиперссылок нет и .md-файла рядом не будет.
    text = re.sub(r"\]\(([A-Za-z0-9_./-]+)\.md\)", r"](\1.pdf)", text)

    html = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
    )

    # Гиперссылки не нужны: оставляем только текст.
    html = re.sub(r"<a\b[^>]*>(.*?)</a>", r"\1", html, flags=re.DOTALL)

    # Картинки встраиваем по абсолютному пути: HTML собирается из строки, и
    # относительные пути weasyprint иначе разрешает не от файла отчёта.
    def embed(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "file://", "data:")):
            return match.group(0)
        resolved = (md_path.parent / src).resolve()
        return f'src="{resolved.as_uri()}"' if resolved.exists() else match.group(0)

    return re.sub(r'src="([^"]+)"', embed, html)


def build(md_path: pathlib.Path) -> pathlib.Path:
    pdf_path = md_path.with_suffix(".pdf")
    HTML(string=to_html(md_path), base_url=str(md_path.parent)).write_pdf(
        pdf_path, stylesheets=[CSS(string=CSS_TEXT)],
    )
    return pdf_path


def main() -> None:
    args = sys.argv[1:]
    if args:
        targets = [(ROOT / name).resolve() for name in args]
    else:
        targets = [ROOT / "report.md"]
    for target in targets:
        if not target.exists():
            print(f"нет файла: {target}")
            continue
        for source in md_files_linked(target):
            pdf = build(source)
            print(f"  {source.name} -> {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
