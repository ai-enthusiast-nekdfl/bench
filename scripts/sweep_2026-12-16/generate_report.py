#!/usr/bin/env python3
"""Генератор отчёта свип-теста «окно контекста × глубина промпта».

Два режима:
  build  — из results.jsonl (+ results_verify.jsonl, опциональные ram.json,
           diskio.json, vram.json, environment.json и фрагменты) собирает
           report.md и графики charts/*.png;
  render — из report.md собирает PDF по утверждённой раскладке
           (model-context-sweep-test.md §5): метки полей отдельной строкой,
           порядок страниц «титул → результаты → графики → RAM → приложение
           (дисковый I/O) → раскладка VRAM + аномалии → выводы последними»,
           футер на каждой странице;
  all    — build + render.

Правила §5 (обязательны к соблюдению):
  * отсутствующие данные не скрываются: «нет данных» + план съёмки;
  * отчёт обязан содержать блок «Окружение» (ОС, ядро, драйвер NVIDIA, CUDA,
    Python) и «Патчи / аналоги» — версии могут меняться между прогонами,
    но в отчёте фиксируются;
  * «Выводы» — последний раздел (renderer переносит его в конец при рендере).

Фрагменты (каталог --fragments, все опциональны):
  fields.md        строки «**Метка:** содержимое» — весь блок полей титула;
                   если файла нет, поля собираются автоматически из
                   environment.json и CLI; отсутствующие «Окружение» и
                   «Патчи / аналоги» достраиваются автоматически в любом случае
  key-results.md   буллеты «Ключевых результатов» (титульная страница)
  ram.md           повествование раздела RAM (после авто-таблицы)
  disk-intro.md    абзац-вступление раздела дискового I/O (до авто-таблицы)
  disk.md          буллеты раздела дискового I/O
  anomalies.md     буллеты аномалий
  conclusions.md   буллеты выводов
  notes.json       примечания к таблице результатов: {"200K|p2k": "..."}

CLI-пример (эталонная конфигурация):
  generate_report.py all --run-dir reports/my-sweep --name my-sweep --date 2026-12-17
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vram_extract import (VRAM_HEADERS, render_chart as layout_chart,  # noqa: E402
                          vram_rows, window_sort_key)
from chart_guard import assert_no_text_overlap  # noqa: E402

FONT = Path("/usr/share/fonts/truetype/dejavu")
GRAY = (110, 110, 110)
PAGE_BREAK_SECTIONS = ("Результаты", "Графики", "Потребление", "Приложение",
                       "Раскладка VRAM")
FLOW_SECTIONS = ("Ключевые результаты", "Аномалии", "Выводы")
MISSING = "нет данных"

DEFAULT_METHODOLOGY = (
    "каждый прогон — свежий запуск движка (чистые кэши, cached_tokens=0); "
    "warmup-гейт: 2 подряд разминки ≥150 ток/с; TTFT — клиентский, "
    "prefill/decode — серверные timings, сверены с клиентскими; "
    "глубины: p2k + своя глубина окна (у окна без соответствующей глубины — весь набор)"
)
DEFAULT_PROMPTS = (
    "префиксы одного корпуса (testdata/, дамп исходников vLLM v1): "
    "2K ⊂ 199K ⊂ 400K ⊂ 600K ⊂ 800K ⊂ 996K токенов"
)


def ru(x, digits=0) -> str:
    s = f"{x:,.{digits}f}".replace(",", " ")
    return s.replace(".", ",") if digits else s


def strip_inline(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text).replace("`", "")


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def read_fragment(fragments: Path, name: str) -> str | None:
    path = fragments / name
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return None


def window_label(row: dict) -> str:
    return re.sub(r"^w", "", row["window_tag"]).upper()


# ----------------------------- build -----------------------------

def load_rows(run_dir: Path, merge_verify: bool) -> tuple[list[dict], int]:
    rows = [json.loads(line) for line in
            (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    verify_count = 0
    vfile = run_dir / "results_verify.jsonl"
    if merge_verify and vfile.exists():
        verify = [json.loads(line) for line in
                  vfile.read_text(encoding="utf-8").splitlines() if line.strip()]
        verify_count = len(verify)
        vmap = {(r["window_tag"], r["depth"]): r for r in verify}
        merged = [vmap.pop((r["window_tag"], r["depth"]), r) for r in rows]
        merged.extend(vmap.values())
        rows = merged
    rows.sort(key=lambda r: (r["window"], r["prompt_tokens"]))
    return rows, verify_count


def results_table(rows: list[dict], notes: dict) -> str:
    head = ("| Окно | Промпт, ток | TTFT, с | Prefill, ток/с | Decode, ток/с "
            "| MTP accept | Примечание |")
    sep = "|---|---|---|---|---|---|---|"
    out = [head, sep]
    for r in rows:
        label = window_label(r)
        acc, n = r.get("draft_accepted"), r.get("draft_n")
        mtp = f"{round(acc / n * 100)}%" if acc and n else MISSING
        out.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            label,
            ru(r["prompt_tokens"]) if r.get("prompt_tokens") else MISSING,
            ru(r["ttft_client_s"], 2) if r.get("ttft_client_s") is not None else MISSING,
            ru(r["prefill_tps_server"]) if r.get("prefill_tps_server") else MISSING,
            ru(r["decode_tps_server"]) if r.get("decode_tps_server") else MISSING,
            mtp,
            notes.get(f"{label}|{r['depth']}", ""),
        ))
    return "\n".join(out)


def ram_table(ram: dict) -> str:
    head = ("| Окно | RSS движка, ГиБ | anon | shmem | pinned slots (experts) "
            "| host tier | Пик RSS, ГиБ |")
    sep = "|---|---|---|---|---|---|---|"
    out = [head, sep]
    for w in sorted(ram.get("windows", []), key=lambda d: window_sort_key(d["window"])):
        out.append("| {} | {} | {} | {} | {} ГиБ / {} | {} | {} |".format(
            w["window"],
            ru(w["rss_gib"], 1) if w.get("rss_gib") is not None else MISSING,
            ru(w["anon_gib"], 1) if w.get("anon_gib") is not None else MISSING,
            ru(w["shmem_gib"], 1) if w.get("shmem_gib") is not None else MISSING,
            ru(w["pinned_gib"], 1) if w.get("pinned_gib") is not None else MISSING,
            w.get("pinned_frames", MISSING),
            ru(w["host_tier_gib"], 1) if w.get("host_tier_gib") is not None else MISSING,
            ru(w["peak_rss_gib"], 1) if w.get("peak_rss_gib") is not None else "—",
        ))
    return "\n".join(out)


def disk_table(diskio: list[dict]) -> str:
    head = ("| Окно | Запросов | Block reads | Время чтения, с "
            "| n-gram в RAM (конец прогона) |")
    sep = "|---|---|---|---|---|"
    out = [head, sep]
    for d in sorted(diskio, key=lambda r: window_sort_key(str(r.get("window", "")))):
        out.append("| {} | {} | {} | {} | {} |".format(
            d.get("window", "?"), d.get("requests", MISSING),
            ru(d["block_reads"]) if d.get("block_reads") is not None else MISSING,
            ru(d["read_s"], 1) if d.get("read_s") is not None else MISSING,
            f"{round(d['held_pct_last'])}%" if d.get("held_pct_last") is not None else MISSING,
        ))
    return "\n".join(out)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    return plt


def chart_metric(rows: list[dict], metric: str, out: Path, title: str,
                 ylabel: str, x_mode: str) -> Path | None:
    """x_mode: 'window' — категории по окнам; 'tokens' — числовая ось токенов."""
    try:
        plt = _plt()
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(12.16, 4.66))
    series: dict = {}
    for r in rows:
        value = r.get(metric)
        if value is None:
            continue
        if x_mode == "window":
            key, x = window_label(r), r["window"]
        else:
            key, x = window_label(r), r["prompt_tokens"]
        series.setdefault((key, x), []).append((r["depth"], value))
    depths = sorted({r["depth"] for r in rows},
                    key=lambda d: min(r["prompt_tokens"] for r in rows if r["depth"] == d))
    if x_mode == "window":
        xlabels = sorted({window_label(r) for r in rows},
                         key=lambda l: min(r["window"] for r in rows
                                           if window_label(r) == l))
        xmap = {l: i for i, l in enumerate(xlabels)}
        for depth in depths:
            pts = sorted((xmap[window_label(r)], r[metric]) for r in rows
                         if r["depth"] == depth and r.get(metric) is not None)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=depth)
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels)
        ax.set_xlabel("Окно контекста")
    else:
        for window in sorted({window_label(r) for r in rows},
                             key=lambda l: min(r["window"] for r in rows
                                               if window_label(r) == l)):
            pts = sorted((r["prompt_tokens"], r[metric]) for r in rows
                         if window_label(r) == window and r.get(metric) is not None)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=window)
        ax.set_xlabel("Промпт, токенов")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(6, len(labels) or 1), frameon=False, fontsize=9)
    assert_no_text_overlap(fig, out.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def chart_ram(ram: dict, out: Path) -> Path | None:
    try:
        plt = _plt()
    except ImportError:
        return None
    windows = sorted(ram.get("windows", []), key=lambda d: window_sort_key(d["window"]))
    if not windows:
        return None
    host = ram.get("host")
    fig = plt.figure(figsize=(12.16, 4.66))
    a1 = fig.add_subplot(121 if host else 111)
    labels = [w["window"] for w in windows]
    anon = [w.get("anon_gib") or 0 for w in windows]
    shmem = [w.get("shmem_gib") or 0 for w in windows]
    rss = [w.get("rss_gib") for w in windows]
    xs = range(len(labels))
    a1.bar(xs, anon, color="#1f77b4", width=0.6, label="anon")
    a1.bar(xs, shmem, bottom=anon, color="#2ca02c", width=0.6, label="shmem")
    tops = [ (a or 0) + (s or 0) for a, s in zip(anon, shmem) ]
    peaks = [w.get("peak_rss_gib") for w in windows]
    upper = max([t for t in tops if t] + [p for p in peaks if p] + [1.0]) * 1.45
    a1.set_ylim(0, upper)
    a1.set_xticks(list(xs))
    a1.set_xticklabels(labels)
    a1.set_ylabel("ГиБ")
    a1.set_title("RSS движка по окнам контекста")
    for x, v in zip(xs, rss):
        if v is not None:
            a1.annotate(ru(v, 1), (x, v), ha="center", va="bottom", fontsize=9,
                        xytext=(0, 4), textcoords="offset points")
    for x, p in zip(xs, peaks):
        if p is not None:
            a1.annotate(f"пик под нагрузкой {ru(p, 1)}", (x, p), ha="center",
                        va="bottom", fontsize=8.5, style="italic", color="#555555",
                        xytext=(0, 20), textcoords="offset points")
    a1.grid(axis="y", alpha=0.3)
    a1.set_axisbelow(True)
    if host:
        a2 = fig.add_subplot(122)
        total = host.get("total_gib")
        s_anon = host.get("anon_gib", 0)
        s_run = host.get("shmem_run_gib", 0)
        s_stop = host.get("shmem_stop_gib", 0)
        s_cache = host.get("cache_gib", 0)
        s_free = host.get("free_gib", 0)
        a2.bar(0, s_anon, color="#1f77b4", width=0.5, label="anon")
        a2.bar(0, s_run, bottom=s_anon, color="#2ca02c", width=0.5, label="shmem")
        a2.bar(0, s_cache, bottom=s_anon + s_run, color="#ff7f0e", width=0.5,
               label="файловый page cache")
        a2.bar(0, s_free, bottom=s_anon + s_run + s_cache, color="#bbbbbb",
               width=0.5, label="MemFree")
        a2.bar(1, s_stop, color="#2ca02c", width=0.5)
        a2.bar(1, s_cache, bottom=s_stop, color="#ff7f0e", width=0.5)
        rest = total - s_stop - s_cache if total else 0
        a2.bar(1, rest, bottom=s_stop + s_cache, color="#bbbbbb", width=0.5,
               label="остальное (anon + MemFree + slab)")
        a2.set_ylim(0, (total or max(s_anon + s_run + s_cache, 1)) * 1.25)
        a2.set_xticks([0, 1])
        a2.set_xticklabels(["При работающем\nдвижке", "После остановки\nдвижка"], fontsize=9)
        a2.set_ylabel("ГиБ")
        a2.set_title(f"Состав памяти хоста"
                     + (f" (всего {ru(total, 1)} ГиБ)" if total else ""))
        a2.grid(axis="y", alpha=0.3)
        a2.set_axisbelow(True)
        for x, v in zip([0, 1], host.get("memavail_gib", [])):
            a2.annotate(f"MemAvailable {ru(v, 1)}", (x, (total or 0) * 0.99),
                        ha="center", va="bottom", fontsize=8.5, style="italic",
                        color="#555555")
    handles, labels_ = a1.get_legend_handles_labels()
    if host:
        h2, l2 = a2.get_legend_handles_labels()
        seen, H, L = set(), [], []
        for hh, ll in list(zip(handles, labels_)) + list(zip(h2, l2)):
            if ll not in seen:
                seen.add(ll)
                H.append(hh)
                L.append(ll)
        handles, labels_ = H, L
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels_, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=3, frameon=False, fontsize=9)
    assert_no_text_overlap(fig, out.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def chart_disk(diskio: list[dict], out: Path) -> Path | None:
    try:
        plt = _plt()
    except ImportError:
        return None
    data = sorted(diskio, key=lambda r: window_sort_key(str(r.get("window", ""))))
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(12.16, 4.66))
    labels = [str(d.get("window", "?")) for d in data]
    reads = [d.get("block_reads") or 0 for d in data]
    xs = range(len(labels))
    ax.bar(xs, reads, color="#1f77b4", width=0.6)
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Block reads (лог. шкала)")
    ax.set_title("Дисковый I/O по окнам")
    for x, d in zip(xs, data):
        if d.get("block_reads") is not None:
            ax.annotate(f"{ru(d['block_reads'])}\nчтение {ru(d.get('read_s') or 0, 1)} с\n"
                        f"n-gram в RAM {round(d.get('held_pct_last') or 0)}%",
                        (x, d["block_reads"]), ha="center", va="bottom", fontsize=8,
                        xytext=(0, 4), textcoords="offset points")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    assert_no_text_overlap(fig, out.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def env_summary(env: dict | None) -> str:
    if not env:
        return MISSING
    gpus = env.get("gpus") or []
    driver = gpus[0]["driver_version"] if gpus else None
    parts = [
        env.get("os") or MISSING,
        f"ядро {env['kernel']}" if env.get("kernel") else None,
        f"драйвер NVIDIA {driver}" if driver else None,
        f"CUDA {env['cuda_version']}" if env.get("cuda_version") else None,
        f"Python {env['python']}" if env.get("python") else None,
    ]
    return "; ".join(p for p in parts if p) or MISSING


def auto_fields(env: dict | None, args) -> list[tuple[str, str]]:
    fields = [
        ("Дата:", args.date or MISSING),
        ("Стенд:", args.stand or MISSING),
        ("Движок:", ((env or {}).get("engine_version") or MISSING)
         + (f" ({env['engine_bin']})" if (env or {}).get("engine_bin") else "")),
        ("Модель:", (env or {}).get("model") or MISSING),
        ("Промпты:", DEFAULT_PROMPTS),
        ("Параметры запроса:",
         f"stream, temperature 0, max_tokens {args.max_tokens}, "
         "OpenAI /v1/chat/completions"),
        ("Методология:", DEFAULT_METHODOLOGY),
        ("Параллельная нагрузка:", args.load or MISSING),
        ("Флаги (постоянные):",
         (args.flags or "") + "; менялись только --max-context/--kv-capacity"),
    ]
    if not any(label.startswith("Окружение") for label, _ in fields):
        fields.append(("Окружение:", env_summary(env)))
    if not any(label.startswith("Патчи") for label, _ in fields):
        fields.append(("Патчи / аналоги:", args.patches or "не применялись"))
    return fields


def fields_md(fields: list[tuple[str, str]]) -> str:
    return "\n".join(f"**{label}** {content}" for label, content in fields)


def ensure_env_fields(text: str, env: dict | None, patches: str) -> str:
    if "Окружение:" not in text:
        text += f"\n**Окружение:** {env_summary(env)}  "
    if "Патчи" not in text:
        text += f"\n**Патчи / аналоги:** {patches or 'не применялись'}  "
    return text


def build(args) -> Path:
    run_dir = args.run_dir
    out_dir = args.out_dir or run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = out_dir / "charts"
    fragments = args.fragments
    env = load_json(args.env_json) if args.env_json else load_json(run_dir / "environment.json")
    notes = load_json(args.notes_json) if args.notes_json else (load_json(run_dir / "notes.json") or {})
    rows, verify_count = load_rows(run_dir, not args.no_verify_merge)
    if not rows:
        raise SystemExit("results.jsonl пуст — нечего собирать")

    made = []
    made.append(chart_metric(rows, "decode_tps_server", charts / "chart_decode.png",
                             "Decode (сервер), ток/с", "ток/с", "window"))
    made.append(chart_metric(rows, "prefill_tps_server", charts / "chart_prefill.png",
                             "Prefill, ток/с", "ток/с", "window"))
    made.append(chart_metric(rows, "ttft_client_s", charts / "chart_ttft.png",
                             "TTFT vs глубина промпта", "с", "tokens"))

    ram = load_json(args.ram_json) if args.ram_json else load_json(run_dir / "ram.json")
    if ram:
        made.append(chart_ram(ram, charts / "chart_ram.png"))
    diskio = (load_json(args.diskio_json) if args.diskio_json
              else load_json(run_dir / "diskio.json"))
    if diskio:
        made.append(chart_disk(diskio, charts / "chart_disk.png"))

    vram_path = args.vram_json if args.vram_json else run_dir / "vram.json"
    vram = load_json(vram_path)
    if vram is None:
        logs = sorted(p for p in run_dir.glob("w*.engine.log") if ".verify." not in p.name)
        if logs:
            sys.path.insert(0, str(HERE))
            import vram_extract
            vram = {}
            for log_path in logs:
                parsed = vram_extract.parse_log(log_path)
                if parsed:
                    tag = re.sub(r"^w", "", log_path.stem.split(".")[0]).upper()
                    vram[tag] = parsed
            if vram:
                vram_path.write_text(json.dumps(vram, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
                (run_dir / "vram_table.md").write_text(
                    vram_extract.render_table(vram), encoding="utf-8")
    if vram:
        made.append(layout_chart(vram, args.total_vram_mib, charts / "chart_layout.png"))

    fields_text = read_fragment(fragments, "fields.md") if fragments else None
    if fields_text:
        fields_text = ensure_env_fields(fields_text, env, args.patches)
    else:
        fields_text = fields_md(auto_fields(env, args))

    title = args.title or "Бенчмарк окна контекста × глубины промпта"
    key_results = read_fragment(fragments, "key-results.md") if fragments else None
    ram_md = read_fragment(fragments, "ram.md") if fragments else None
    disk_intro = read_fragment(fragments, "disk-intro.md") if fragments else None
    disk_md = read_fragment(fragments, "disk.md") if fragments else None
    anomalies = read_fragment(fragments, "anomalies.md") if fragments else None
    conclusions = read_fragment(fragments, "conclusions.md") if fragments else None

    parts = [f"# {title}", "", fields_text, ""]
    parts += ["## Ключевые результаты", ""]
    parts += [key_results or f"- ({MISSING}: фрагмент key-results.md не предоставлен)", ""]
    parts += ["## Результаты", "", results_table(rows, notes), ""]
    parts += ["## Графики", "",
              "### Decode, ток/с", "", "![decode vs окно](charts/chart_decode.png)", "",
              "### Prefill, ток/с", "", "![prefill vs окно](charts/chart_prefill.png)", "",
              "### TTFT vs глубина", "", "![TTFT vs глубина](charts/chart_ttft.png)", ""]
    parts += ["## Потребление host RAM", ""]
    if ram:
        parts += ["![host RAM](charts/chart_ram.png)", "", ram_table(ram), ""]
        if ram_md:
            parts += [ram_md, ""]
        else:
            parts += [f"Повествование: {MISSING} (фрагмент ram.md не предоставлен).", ""]
    else:
        parts += [f"{MISSING}: посекундный сбор RSS движка (scripts/io_rss_sampler.py) "
                  "в этом прогоне не выполнялся. План съёмки: запустить io_rss_sampler.py "
                  "параллельно прогону, собрать ram.json и пересобрать отчёт.", ""]
    parts += ["## Приложение: дисковый I/O при инференсе", ""]
    if diskio:
        if disk_intro:
            parts += [disk_intro, ""]
        parts += [disk_table(diskio), "", "![Дисковый I/O](charts/chart_disk.png)", ""]
        parts += [disk_md or f"- ({MISSING}: фрагмент disk.md не предоставлен)", ""]
    else:
        parts += [f"{MISSING}: счётчики дискового I/O в этом прогоне не снимались. "
                  "План съёмки: pidstat -d / /proc/<pid>/io параллельно прогону, "
                  "diskio.json и пересборка отчёта.", ""]
    parts += ["## Раскладка VRAM по окнам", ""]
    if vram:
        parts += ["| " + " | ".join(VRAM_HEADERS) + " |",
                  "|" + "---|" * len(VRAM_HEADERS)]
        parts += ["| " + " | ".join(r) + " |" for r in vram_rows(vram)]
        parts += ["", "![раскладка VRAM](charts/chart_layout.png)", ""]
    else:
        parts += [f"{MISSING}: engine-логи с раскладкой VRAM не найдены. "
                  "План съёмки: строки VRAM/expert cache/capacity из stdout движка "
                  "→ vram_extract.py.", ""]
    parts += ["## Аномалии и замечания по измерениям", ""]
    parts += [anomalies or f"- ({MISSING}: фрагмент anomalies.md не предоставлен)", ""]
    parts += ["## Выводы", ""]
    parts += [conclusions or f"- ({MISSING}: фрагмент conclusions.md не предоставлен)", ""]
    parts += ["---",
              f"Данные: `results.jsonl` ({len(rows)} прогонов)"
              + (f", `results_verify.jsonl` ({verify_count} перезапусков)" if verify_count else "")
              + ", engine-логи и environment.json в каталоге отчёта. "
              "PDF-версия: `report.pdf`.", ""]

    md_path = out_dir / "report.md"
    md_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"[build] {md_path}")
    for chart in made:
        print(f"[build] график: {chart if chart else '(matplotlib недоступен — пропущен)'}")
    return md_path


# ----------------------------- render -----------------------------

def parse_blocks(md_text: str):
    lines = md_text.splitlines()
    blocks: list[tuple] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("### "):
            blocks.append(("h3", stripped[4:]))
        elif stripped.startswith("## "):
            blocks.append(("h2", stripped[3:]))
        elif stripped.startswith("# "):
            blocks.append(("h1", stripped[2:]))
        elif re.match(r"^\*\*.+?:\*\*", stripped):
            match = re.match(r"^\*\*(.+?):\*\*\s*(.*)$", stripped)
            blocks.append(("field", match.group(1) + ":", match.group(2).rstrip()))
        elif stripped.startswith("!["):
            match = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
            blocks.append(("image", match.group(2), match.group(1)))
        elif stripped.startswith("|"):
            table = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if not re.match(r"^\|[\s\-|:]+\|$", row):
                    table.append([strip_inline(c.strip())
                                  for c in row.strip("|").split("|")])
                i += 1
            blocks.append(("table", table))
            continue
        elif stripped.startswith("- "):
            blocks.append(("bullet", strip_inline(stripped[2:])))
        elif stripped == "---":
            blocks.append(("hr", None))
        else:
            blocks.append(("para", strip_inline(stripped)))
        i += 1
    return blocks


def split_sections(blocks):
    head, sections, current = [], [], None
    for block in blocks:
        if block[0] == "h2":
            current = {"title": block[1], "blocks": []}
            sections.append(current)
        elif current is None:
            head.append(block)
        else:
            current["blocks"].append(block)
    return head, sections


def enforce_conclusions_last(sections):
    idx = next((i for i, s in enumerate(sections)
                if re.search(r"вывод", s["title"], re.I)), None)
    if idx is not None and idx != len(sections) - 1:
        section = sections.pop(idx)
        sections.append(section)
    return sections


class ReportPDF:
    def __init__(self, name: str, date: str):
        from fpdf import FPDF

        footer_text = f"Стр. {{n}} — {name}, {date}" if name and date \
            else f"Стр. {{n}} — {name or date}"

        class PDF(FPDF):
            def footer(self):
                self.set_y(-12)
                self.set_font("DejaVu", "", 8)
                self.set_text_color(*GRAY)
                self.cell(0, 6, footer_text.format(n=self.page_no()), align="C")
                self.set_text_color(0, 0, 0)

        pdf = PDF(orientation="P", unit="mm", format="A4")
        pdf.set_margin(15)
        pdf.add_font("DejaVu", "", str(FONT / "DejaVuSans.ttf"))
        pdf.add_font("DejaVu", "B", str(FONT / "DejaVuSans-Bold.ttf"))
        self.pdf = pdf

    def __getattr__(self, item):
        return getattr(self.pdf, item)


def png_size_mm(path: Path, width_mm: float) -> float:
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or len(head) < 24:
        return width_mm * 0.5
    w_px, h_px = struct.unpack(">II", head[16:24])
    return width_mm * h_px / w_px if w_px else width_mm * 0.5


def render_table_pdf(pdf, table: list[list[str]], base_x: float = 15.0,
                     total_w: float = 180.0):
    if not table:
        return
    ncols = max(len(row) for row in table)
    table = [row + [""] * (ncols - len(row)) for row in table]
    over = 2.0   # внутренние поля multi_cell в fpdf2 (эффективная ширина = w − 2 мм)
    pad = over + 1.5

    pdf.set_font("DejaVu", "B", 9.5)
    header_w = [pdf.get_string_width(cell) for cell in table[0]]
    pdf.set_font("DejaVu", "", 9.5)
    cell_w = []
    for col in range(ncols):
        cell_w.append(max(pdf.get_string_width(row[col]) for row in table[1:])
                      if len(table) > 1 else 0.0)
    weights = [max(header_w[c], cell_w[c]) + pad for c in range(ncols)]

    scale = total_w / sum(weights)
    widths = [w * scale for w in weights]
    # минимальная ширина — под самое длинное СЛОВО (слово не рвётся;
    # перенос заголовка по словам допустим, как в эталонной вёрстке)
    mins = []
    for col in range(ncols):
        pdf.set_font("DejaVu", "", 9.5)
        data_word = max((pdf.get_string_width(word)
                         for row in table for word in row[col].split()), default=0.0)
        pdf.set_font("DejaVu", "B", 9.5)
        head_word = max((pdf.get_string_width(word)
                         for word in table[0][col].split()), default=0.0)
        mins.append(max(data_word, head_word) + over + 0.8)
    for i in range(ncols):  # забор у самой широкой колонки
        while widths[i] < mins[i]:
            j = max(range(ncols), key=lambda k: widths[k])
            take = min(mins[i] - widths[i], widths[j] - mins[j])
            widths[i] += take
            widths[j] -= take
            if take <= 0.01:
                break
    widths[-1] += total_w - sum(widths)

    def lines_for(cell: str, w: float, bold: bool) -> int:
        pdf.set_font("DejaVu", "B" if bold else "", 9.5)
        return max(1, math.ceil(pdf.get_string_width(cell) / max(w - over - 0.6, 1.0)))

    def draw_header():
        pdf.set_font("DejaVu", "B", 9.5)
        top = pdf.get_y()
        x = base_x
        max_lines = 1
        for w, cell in zip(widths, table[0]):
            pdf.set_xy(x, top)
            pdf.multi_cell(w, 4.6, cell, align="C", new_x="LEFT", new_y="TOP",
                           max_line_height=4.6, padding=0)
            max_lines = max(max_lines, lines_for(cell, w, bold=True))
            x += w
        y_line = top + max_lines * 4.6 + 0.6
        pdf.set_xy(base_x, y_line)
        pdf.set_draw_color(150, 150, 150)
        pdf.line(base_x, y_line, base_x + total_w, y_line)
        pdf.set_xy(base_x, y_line + 1.2)

    draw_header()
    pdf.set_font("DejaVu", "", 9.5)
    for row in table[1:]:
        lines = max(lines_for(cell, w, bold=False) for cell, w in zip(row, widths))
        row_h = lines * 4.6
        if pdf.get_y() + row_h > 277:
            pdf.add_page()
            draw_header()
            pdf.set_font("DejaVu", "", 9.5)
        y0 = pdf.get_y()
        x = base_x
        for w, cell in zip(widths, row):
            pdf.set_xy(x, y0)
            pdf.multi_cell(w, 4.6, cell, align="L" if w == widths[0] else "C",
                           new_x="RIGHT", new_y="TOP", max_line_height=4.6, padding=0)
            x += w
        pdf.set_xy(base_x, y0 + row_h)
    pdf.ln(3)


def render_blocks(pdf, blocks, md_dir: Path, first: bool = False):
    for block in blocks:
        kind = block[0]
        if kind == "h1":
            pdf.set_font("DejaVu", "B", 15)
            pdf.multi_cell(0, 7.5, block[1], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
        elif kind == "h2":
            pdf.ln(2)
            pdf.set_font("DejaVu", "B", 12)
            pdf.multi_cell(0, 7, block[1], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif kind == "h3":
            pdf.ln(1.5)
            pdf.set_font("DejaVu", "B", 11)
            pdf.multi_cell(0, 6, block[1], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(0.5)
        elif kind == "field":
            pdf.set_font("DejaVu", "B", 10)
            pdf.cell(0, 5.0, block[1], new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("DejaVu", "", 10)
            if block[2]:
                pdf.multi_cell(0, 4.8, block[2], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.6)
        elif kind == "bullet":
            pdf.set_font("DejaVu", "", 9.5)
            pdf.multi_cell(0, 4.6, "•  " + block[1], align="J",
                           new_x="LMARGIN", new_y="NEXT")
            pdf.ln(0.8)
        elif kind == "para":
            pdf.set_font("DejaVu", "", 9.5)
            pdf.multi_cell(0, 4.6, block[1], align="J", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif kind == "table":
            render_table_pdf(pdf, block[1])
        elif kind == "image":
            path = md_dir / block[1]
            if not path.exists():
                pdf.set_font("DejaVu", "", 9.5)
                pdf.multi_cell(0, 4.6, f"[график не найден: {block[1]}]",
                               new_x="LMARGIN", new_y="NEXT")
                continue
            h_mm = png_size_mm(path, 180.0)
            if pdf.get_y() + h_mm > 277:
                pdf.add_page()
            pdf.image(str(path), x=15, w=180)
            pdf.ln(3)
        elif kind == "hr":
            pdf.ln(1)


def render(md_path: Path, pdf_path: Path, name: str, date: str) -> int:
    blocks = parse_blocks(md_path.read_text(encoding="utf-8"))
    head, sections = split_sections(blocks)
    sections = enforce_conclusions_last(sections)
    pdf = ReportPDF(name, date).pdf
    pdf.add_page()
    render_blocks(pdf, head, md_path.parent, first=True)
    for section in sections:
        title = section["title"]
        if title in FLOW_SECTIONS or any(title.startswith(s) for s in FLOW_SECTIONS):
            pass
        elif any(title.startswith(s) for s in PAGE_BREAK_SECTIONS):
            pdf.add_page()
        render_blocks(pdf, [("h2", title)] + section["blocks"], md_path.parent)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(pdf_path))
    return pdf.pages_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Генератор отчёта свипа (build/render/all)")
    sub = parser.add_subparsers(dest="mode", required=True)

    def add_common(p):
        p.add_argument("--run-dir", required=True, type=Path)
        p.add_argument("--out-dir", type=Path, default=None)
        p.add_argument("--fragments", type=Path, default=None)
        p.add_argument("--notes-json", type=Path, default=None)
        p.add_argument("--ram-json", type=Path, default=None)
        p.add_argument("--diskio-json", type=Path, default=None)
        p.add_argument("--vram-json", type=Path, default=None)
        p.add_argument("--env-json", type=Path, default=None)
        p.add_argument("--total-vram-mib", type=int, default=24576)
        p.add_argument("--no-verify-merge", action="store_true")

    def add_report(p):
        p.add_argument("--name", default="")
        p.add_argument("--date", default="")
        p.add_argument("--title", default=None)
        p.add_argument("--stand", default=None)
        p.add_argument("--load", default=None)
        p.add_argument("--flags", default=None)
        p.add_argument("--patches", default=None)
        p.add_argument("--max-tokens", type=int, default=512)

    p_build = sub.add_parser("build")
    add_common(p_build)
    add_report(p_build)
    p_render = sub.add_parser("render")
    p_render.add_argument("--md", required=True, type=Path)
    p_render.add_argument("--pdf", required=True, type=Path)
    p_render.add_argument("--name", default="")
    p_render.add_argument("--date", default="")
    p_all = sub.add_parser("all")
    add_common(p_all)
    add_report(p_all)
    p_all.add_argument("--pdf", type=Path, default=None)

    args = parser.parse_args()
    if args.mode == "render":
        pages = render(args.md, args.pdf, args.name, args.date)
        print(f"[render] {args.pdf} — страниц: {pages}")
        return 0
    md_path = build(args)
    if args.mode == "all":
        pdf_path = args.pdf or (args.out_dir or args.run_dir) / "report.pdf"
        pages = render(md_path, pdf_path, args.name, args.date)
        print(f"[render] {pdf_path} — страниц: {pages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
