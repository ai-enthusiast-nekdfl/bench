#!/usr/bin/env python3
"""Извлечение раскладки VRAM по окнам из engine-логов свипа.

Источники (stdout движка, файл w<tag>[.verify].engine.log):
  [<id>] VRAM: <pre> MiB in use before loading; model <m> GiB, KV <kv> GiB
          (up to <kvmax>), workspace <w> GiB, expert cache <n> experts
          (<g> GiB); <free> MiB free after startup
  [<id>] expert cache: <frames> frames (<g> GiB, <pct>% of the <total>
          routed experts); KV <tok> tokens INT8, <mib> MiB backed (...)
  [<id>] partial RAM residency: <n> experts held only in VRAM were written
          back to RAM (...)
  [<id>] partial RAM residency: <n> experts read into VRAM frames (...),
          <m> of <total> frames; the other <k> in <g> GiB of pinned RAM
          slots (<s> s)
  INFO  [<id>] capacity | KV <tok> tokens, <dtype>, <mode> | pages
          <a>/<b> | runtime <g> GiB | free <m> MiB

Если движок перезапускался внутри одного файла — берётся ПОСЛЕДНЕЕ
вхождение каждой строки (актуальное состояние запуска).

Выход (в --run-dir):
  vram.json          {tag: {...}} — раскладка по окнам
  vram_table.md      таблица для отчёта (runbook §4, шаг 4)
  charts/chart_layout.png  stacked-бары: model + expert cache + KV +
                         workspace + free (легенда снизу, подписи значений)

CLI:
  vram_extract.py --run-dir DIR [--total-vram-mib 24576] [--include-verify]

Свой движок: поменяй regex в PARSERS под его строки лога — методика
(какие величины снимать) постоянна, форматы строк — переменная часть.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from chart_guard import assert_no_text_overlap

PARSERS = {
    "vram": re.compile(
        r"VRAM: (?P<before>\d+) MiB in use before loading; "
        r"model (?P<model>[\d.]+) GiB, KV (?P<kv>[\d.]+) GiB "
        r"\(up to (?P<kvmax>[\d.]+)\), workspace (?P<workspace>[\d.]+) GiB, "
        r"expert cache (?P<experts>\d+) experts \((?P<experts_gib>[\d.]+) GiB\); "
        r"(?P<free>\d+) MiB free"),
    "expert_cache": re.compile(
        r"expert cache: (?P<frames>\d+) frames \((?P<gib>[\d.]+) GiB, "
        r"(?P<pct>[\d.]+)% of the (?P<total>\d+) routed experts\); "
        r"KV (?P<tokens>\d+) tokens \w+, (?P<backed>\d+) MiB backed"),
    "ram_writeback": re.compile(
        r"partial RAM residency: (?P<n>\d+) experts held only in VRAM "
        r"were written back to RAM"),
    "ram_slots": re.compile(
        r"partial RAM residency: .*?(?P<kept>\d+) of (?P<total>\d+) frames; "
        r"the other (?P<slots>\d+) in (?P<gib>[\d.]+) GiB of pinned RAM slots"),
    "capacity": re.compile(
        r"capacity \| KV (?P<tokens>[\d,]+) tokens, (?P<dtype>\w+), (?P<mode>\w+) "
        r"\| pages (?P<pages>[\d,]+)/(?P<capacity>[\d,]+) "
        r"\| runtime (?P<runtime>[\d.]+) GiB \| free (?P<free>[\d.]+) MiB"),
}


def parse_log(path: Path) -> dict | None:
    """Последнее вхождение каждой строки-паттерна → раскладка окна."""
    out: dict = {"source": path.name}
    text = path.read_text(errors="replace")
    for key, pattern in PARSERS.items():
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        m = matches[-1]
        if key == "vram":
            out.update(before_mib=int(m["before"]), model_gib=float(m["model"]),
                       kv_gib=float(m["kv"]), kv_max_gib=float(m["kvmax"]),
                       workspace_gib=float(m["workspace"]),
                       experts_vram=int(m["experts"]),
                       experts_vram_gib=float(m["experts_gib"]),
                       free_after_mib=int(m["free"]))
        elif key == "expert_cache":
            out.update(frames=int(m["frames"]), frames_gib=float(m["gib"]),
                       frames_pct=float(m["pct"]), routed_total=int(m["total"]),
                       kv_tokens=int(m["tokens"]), kv_backed_mib=int(m["backed"]))
        elif key == "ram_writeback":
            out["ram_writeback_experts"] = int(m["n"])
        elif key == "ram_slots":
            out.update(ram_slots_experts=int(m["slots"]),
                       ram_slots_gib=float(m["gib"]))
        elif key == "capacity":
            out["capacity"] = {
                "kv_tokens": int(m["tokens"].replace(",", "")),
                "dtype": m["dtype"], "mode": m["mode"],
                "pages": int(m["pages"].replace(",", "")),
                "capacity": int(m["capacity"].replace(",", "")),
                "runtime_gib": float(m["runtime"]), "free_mib": float(m["free"]),
            }
    return out if len(out) > 1 else None


def window_tag(path: Path) -> str:
    name = path.stem
    return re.sub(r"^w", "", name).split(".")[0].upper()


def window_sort_key(tag: str) -> tuple[int, float]:
    match = re.match(r"([\d.]+)\s*([KM]?)", tag.upper())
    if not match:
        return (999, 0.0)
    value = float(match.group(1))
    mult = {"K": 1e3, "M": 1e6}.get(match.group(2), 1.0)
    return (0, value * mult)


def ru(x, digits=0):
    """Русский формат: пробел-тысячи, запятая-десятичная (как в отчётах)."""
    s = f"{x:,.{digits}f}".replace(",", " ")
    return s.replace(".", ",") if digits else s


VRAM_HEADERS = ["Окно", "KV (ГиБ)", "Эксперты в VRAM", "% experts",
                "RAM slots (ГиБ)", "RAM experts", "Свободно VRAM (МиБ)"]


def vram_rows(vram: dict) -> list[list[str]]:
    """Строки таблицы раскладки VRAM (формат утверждённого отчёта 2026-12-16)."""
    rows = []
    for tag in sorted(vram, key=window_sort_key):
        d = vram[tag]
        experts = (f"{d['frames']} фреймов / {ru(d['frames_gib'], 2)} ГиБ"
                   if "frames_gib" in d else "нет данных")
        slots = ru(d["ram_slots_gib"], 1) if "ram_slots_gib" in d else "нет данных"
        rows.append([
            tag,
            ru(d["kv_gib"], 2) if "kv_gib" in d else "нет данных",
            experts,
            ru(d["frames_pct"], 1) + "%" if "frames_pct" in d else "нет данных",
            slots,
            str(d["ram_slots_experts"]) if "ram_slots_experts" in d else "нет данных",
            str(d["free_after_mib"]) if "free_after_mib" in d else "нет данных",
        ])
    return rows


def render_table(vram: dict) -> str:
    head = "| " + " | ".join(VRAM_HEADERS) + " |"
    sep = "|" + "---|" * len(VRAM_HEADERS)
    rows = ["| " + " | ".join(r) + " |" for r in vram_rows(vram)]
    return "\n".join([head, sep] + rows) + "\n"


def render_chart(vram: dict, total_mib: int, out: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    tags = sorted(vram, key=window_sort_key)
    if not tags:
        return None
    fig, ax = plt.subplots(figsize=(12.16, 4.66))
    total = total_mib / 1024
    series = [
        ("Модель", [d.get("model_gib", 0) for d in vram.values()], "#1f77b4"),
        ("Expert cache (VRAM)", [d.get("frames_gib", 0) for d in vram.values()], "#9467bd"),
        ("KV", [d.get("kv_gib", 0) for d in vram.values()], "#ff7f0e"),
        ("Workspace", [d.get("workspace_gib", 0) for d in vram.values()], "#2ca02c"),
        ("Свободно", [max(0.0, total - sum(vram[t].get(k, 0) for k in
                                           ("model_gib", "frames_gib", "kv_gib",
                                            "workspace_gib"))) for t in tags], "#bbbbbb"),
    ]
    bottom = [0.0] * len(tags)
    for label, values, color in series:
        ax.bar(tags, values, bottom=bottom, label=label, color=color, width=0.55)
        bottom = [b + v for b, v in zip(bottom, values)]
    for i, tag in enumerate(tags):
        ax.annotate(f"{bottom[i]:.1f}", (i, bottom[i]), ha="center", va="bottom",
                    fontsize=9)
    ax.set_ylabel("ГиБ")
    ax.set_title(f"Раскладка VRAM по окнам (всего {total:.0f} ГиБ)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    assert_no_text_overlap(fig, out.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--total-vram-mib", type=int, default=24576)
    parser.add_argument("--include-verify", action="store_true",
                        help="брать *.verify.engine.log вместо основных")
    args = parser.parse_args()

    pattern = "*.verify.engine.log" if args.include_verify else "w*.engine.log"
    vram: dict = {}
    for path in sorted(args.run_dir.glob(pattern)):
        if not args.include_verify and ".verify." in path.name:
            continue
        parsed = parse_log(path)
        if parsed is None:
            print(f"[warn] {path.name}: ни одной распознанной строки", flush=True)
            continue
        tag = window_tag(path)
        if ".verify." in path.name:
            tag += " (verify)"
        vram[tag] = parsed
        print(f"[ok] {path.name} → окно {tag}: KV {parsed.get('kv_gib')} GiB, "
              f"frames {parsed.get('frames')} ({parsed.get('frames_pct')}%)",
              flush=True)
    if not vram:
        print(f"[error] в {args.run_dir} ({pattern}) нет engine-логов", flush=True)
        return 1

    (args.run_dir / "vram.json").write_text(
        json.dumps(vram, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.run_dir / "vram_table.md").write_text(render_table(vram), encoding="utf-8")
    chart = render_chart(vram, args.total_vram_mib,
                         args.run_dir / "charts" / "chart_layout.png")
    print(f"[done] vram.json, vram_table.md"
          + (f", {chart.relative_to(args.run_dir)}" if chart else
             " (matplotlib недоступен — график пропущен)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
