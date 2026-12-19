#!/usr/bin/env python3
"""Геометрическая проверка графиков: без наложения текстовых подписей.

Вызывать assert_no_text_overlap(fig, name) перед fig.savefig(): собирает
window-extent всех текстовых элементов (заголовки, подписи осей, тики,
аннотации, легенды — включая figure-level) и бросает RuntimeError, если
любые две метки пересекаются. Так в отчёт не попадает PNG с наезжающим
текстом; проверка детерминированная и работает без визуального осмотра.
"""
from __future__ import annotations


def _all_texts(fig) -> list:
    out = list(fig.texts)
    for legend in getattr(fig, "legends", []):
        out.extend(legend.texts)
    for ax in fig.axes:
        out.extend(ax.texts)
        out.append(ax.title)
        out.append(ax.xaxis.label)
        out.append(ax.yaxis.label)
        out.extend(ax.get_xticklabels())
        out.extend(ax.get_yticklabels())
        legend = ax.get_legend()
        if legend is not None:
            out.extend(legend.texts)
    return out


def assert_no_text_overlap(fig, name: str, tol_px: float = 1.0) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes: list[tuple[str, object]] = []
    for text in _all_texts(fig):
        if not text.get_text() or not text.get_visible():
            continue
        try:
            bb = text.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((text.get_text().replace("\n", " / "), bb))
    bad: list[str] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > tol_px and dy > tol_px:
                bad.append(f"{boxes[i][0][:40]!r} x {boxes[j][0][:40]!r}")
    if bad:
        raise RuntimeError(
            f"{name}: наложение текстовых подписей ({len(bad)}): "
            + "; ".join(bad[:8])
        )