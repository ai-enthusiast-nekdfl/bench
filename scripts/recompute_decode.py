"""Пересчёт decode в results/*.json по токенам вместо SSE-чанков.

До 26.10.2026 measure.py считал decode как (число чанков с текстом − 1) /
окно decode. У движков со спекулятивным декодированием один чанк несёт
несколько токенов, и decode занижался в 3–5 раз. Окно (decode_window_ms) и
число токенов (completion_tokens из usage) в результатах сохранены, поэтому
decode пересчитывается без повторного замера той же формулой, что теперь в
measure.py: (completion_tokens − 1) / окно.

Запуск идемпотентен: уже пересчитанные записи (decode_basis = "tokens")
не трогаются. Журнал metrics.jsonl не меняется — это история как есть.
"""
from __future__ import annotations

import json
import pathlib
import statistics

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def fix_run(run: dict) -> bool:
    window_ms = run.get("decode_window_ms")
    tokens = run.get("completion_tokens")
    if not (window_ms and tokens and tokens > 1):
        return False
    decode = round((tokens - 1) / (window_ms / 1000), 1)
    changed = decode != run.get("decode_tok_s")
    run["decode_tok_s"] = decode
    return changed


def main() -> None:
    for path in sorted(RESULTS.glob("*.json")):
        if path.name == "skipped.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("decode_basis") == "tokens" or not data.get("prefill_runs"):
            continue
        before = max((r.get("decode_tok_s") or 0) for r in data["prefill_runs"])
        changed = any([fix_run(run) for run in data["prefill_runs"]])
        concurrency = data.get("concurrency_run") or {}
        per_request = concurrency.get("per_request") or []
        if any([fix_run(item) for item in per_request]):
            changed = True
            speeds = [item["decode_tok_s"] for item in per_request if item.get("decode_tok_s")]
            if speeds:
                concurrency["decode_tok_s_per_request_median"] = round(statistics.median(speeds), 1)
        data["decode_basis"] = "tokens"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        after = max((r.get("decode_tok_s") or 0) for r in data["prefill_runs"])
        if changed:
            print(f"{data['label']}: decode {before} -> {after} tok/s")


if __name__ == "__main__":
    main()
