#!/usr/bin/env python3
"""Манифест прогона: производный от bench.config.json.

Единственный источник истины о тестах — bench.config.json (его правит человек
или агент). Этот скрипт раскладывает тесты по картам по политике x16-first
(bench_config.allocate_gpus) и пишет manifest.json, из которого собираются
отчёты (scripts/report.py, scripts/task_report.py). Так раскладка карт в
замерах и в отчётах не может разойтись.

Исторические профили (32k) в bench.config.json помечены historical и в очередь
не попадают: это база сравнения цены длинного контекста.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from bench_config import allocate_gpus, load_config  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


def build_profiles(config: dict) -> list[dict]:
    hardware = config["hardware"]
    profiles: list[dict] = []
    for test in config["tests"]:
        profile = dict(test)
        gpu_ids = allocate_gpus(test, hardware)
        profile["gpu_ids"] = gpu_ids
        # multi_gpu — для отчётов; не выставляем у CPU-профилей и одиночных карт.
        profile["multi_gpu"] = len(gpu_ids) > 1
        profile.pop("pin_gpus", None)
        profiles.append(profile)
    return profiles


def main() -> None:
    config = load_config()
    profiles = build_profiles(config)
    out = ROOT / "manifest.json"
    out.write_text(
        json.dumps(
            {"profiles": profiles, "not_supported": config.get("not_supported", [])},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    print(f"конфигураций: {len(profiles)} (не поддержано стендом: {len(config.get('not_supported', []))})")
    for profile in profiles:
        gpus = profile["gpu_ids"]
        link = "CPU" if not gpus else " × ".join(
            "x1" if index in (config["hardware"].get("slow_gpus") or []) else "x16" for index in gpus
        )
        mark = " [uncensored]" if profile.get("uncensored") else ""
        print(f"  {profile['label']:32s} {profile.get('engine', 'llamacpp'):17s} "
              f"{str(profile.get('size_gb')):>6}G  gpu={gpus} ({link}){mark}")


if __name__ == "__main__":
    main()
