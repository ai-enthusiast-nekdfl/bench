#!/usr/bin/env python3
"""Общий доступ к bench.config.json: загрузка конфига и раскладка карт.

Модуль один на раннер (scripts/run_bench.py) и генератор манифеста
(scripts/manifest.py), поэтому раскладка карт в замерах и в отчётах не может
разойтись: результат сверяется с манифестом по gpu_ids.

Политика карт: hardware.gpu_order = [1, 2, 0, 3] — сначала быстрые x16
(GPU1, GPU2), затем медленные x1 (GPU0, GPU3). pin_gpus в тесте перебивает
политику (нужен для проверки «одна линия PCIe против шестнадцати»).
Vulkan-тесты получают authored-набор: --device VulkanN привязан к физическим
индексам, карты переставлять нельзя.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = ROOT / "bench.config.json"


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def allocate_gpus(test: dict, hardware: dict) -> list[int]:
    """Карты под тест по политике x16-first (см. модульную документацию)."""
    pinned = test.get("pin_gpus")
    if pinned is not None:
        return list(pinned)
    count = int(test.get("gpu_count") or 0)
    if count == 0:
        return []
    if test.get("engine") == "llamacpp-vulkan" or test.get("backend") == "vulkan":
        authored = list(test.get("gpu_ids_authored") or [])
        if authored:
            return authored
    return list(hardware["gpu_order"])[:count]


def link_label(gpus: list[int], hardware: dict) -> str:
    """Человекочитаемая подпись шины: x16 против x1."""
    if not gpus:
        return "CPU"
    slow = set(hardware.get("slow_gpus") or [])
    return " × ".join("x1" if index in slow else "x16" for index in gpus)
