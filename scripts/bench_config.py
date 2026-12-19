#!/usr/bin/env python3
"""Общий доступ к bench.config.json: загрузка конфига и раскладка карт.

Модуль один на раннер (scripts/bench.py), генератор манифеста
(scripts/manifest.py) и отчёты, поэтому раскладка карт в замерах и в отчётах
не может разойтись: результат сверяется с манифестом по gpu_ids.

Политика карт: hardware.gpu_order задаёт приоритет карт (например, сначала
PCIe x16, затем PCIe x1). pin_gpus в тесте перебивает политику (нужен для
проверки «узкая линия PCIe против широкой»). Vulkan-тесты получают
authored-набор: --device VulkanN привязан к физическим индексам, карты
переставлять нельзя.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = ROOT / "bench.config.json"


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def allocate_gpus(test: dict, hardware: dict) -> list[int]:
    """Карты под тест по приоритету gpu_order (pin_gpus перебивает политику)."""
    pinned = test.get("pin_gpus")
    if pinned is not None:
        return list(pinned)
    if test.get("base_url"):
        return list(test.get("gpu_ids") or [])
    count = int(test.get("gpu_count") or 0)
    if count == 0:
        return []
    if test.get("engine") == "llamacpp-vulkan" or test.get("backend") == "vulkan":
        authored = list(test.get("gpu_ids_authored") or [])
        if authored:
            return authored
    return list(hardware["gpu_order"])[:count]


def link_label(gpus: list[int], hardware: dict) -> str:
    """Человекочитаемая подпись шины по списку slow_gpus из конфига."""
    if not gpus:
        return "CPU"
    slow = set(hardware.get("slow_gpus") or [])
    return " × ".join("x1" if index in slow else "x16" for index in gpus)
