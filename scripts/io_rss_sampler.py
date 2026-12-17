#!/usr/bin/env python3
"""Посекундная съёмка дискового I/O и RSS процесса инференса для отчётов.

Добавлен по итогам свипа ninfer-qwen4-window-depth-sweep-2026-12-16: в том
свипе посекундные счётчики не снимались, поэтому в отчёт добавлено приложение
«Дисковый I/O» с пометками «нет данных» (см. report.md / report.pdf).

Что снимается (по умолчанию 1 Гц):
  * /proc/<pid>/io     — rchar, wchar, syscr, syscw, read_bytes, write_bytes;
  * /proc/<pid>/status — VmRSS, VmHWM, RssAnon, RssShmem.

Чтение /proc/<pid>/io требует того же пользователя, что и процесс (или root).

Фазы: load (старт движка) / warmup / bench / idle. Задаются set_phase() из
кода или CLI-аргументом --phase NAME SECONDS (фазы идут последовательно).

CLI:
  python3 io_rss_sampler.py --port 20037 --out run.jsonl
  python3 io_rss_sampler.py --pid 1234 --out run.jsonl \
      --phase load 20 --phase warmup 30 --phase bench 120

Использование из кода:
  from io_rss_sampler import IoRssSampler
  s = IoRssSampler(port=20037)
  s.start()
  s.set_phase("warmup")
  ...
  s.set_phase("bench")
  ...
  s.stop()
  print(json.dumps(s.summary(), ensure_ascii=False, indent=2))

Результат: JSONL-файл (маркеры фаз + посекундные сэмплы) и сводка summary():
дельты read_bytes/rchar/syscr/syscw/write_bytes по фазам, RSS в покое
(первый сэмпл фазы idle/load) и пик RSS под нагрузкой.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

_IO_KEYS = ("rchar", "wchar", "syscr", "syscw", "read_bytes", "write_bytes")
_STATUS_KEYS = ("VmRSS", "VmHWM", "RssAnon", "RssShmem")


def find_pid(port: int) -> int:
    """Искать процесс инференса по --port N в его cmdline."""
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        for i, arg in enumerate(cmd):
            if arg == "--port" and i + 1 < len(cmd) and cmd[i + 1] == str(port):
                return int(p.name)
    raise SystemExit(f"процесс с --port {port} не найден")


def _read_io(pid: int) -> dict:
    raw = {}
    for line in Path(f"/proc/{pid}/io").read_text().splitlines():
        key, _, value = line.partition(":")
        raw[key.strip()] = int(value)
    return {k: raw.get(k, 0) for k in _IO_KEYS}


def _read_status(pid: int) -> dict:
    out = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key in _STATUS_KEYS:
            out[key.lower()] = int(value.split()[0])  # КиБ
    return out


class IoRssSampler:
    def __init__(self, pid: int | None = None, port: int | None = None,
                 interval: float = 1.0):
        if pid is None:
            if port is None:
                raise ValueError("нужен pid или port")
            pid = find_pid(port)
        self.pid = pid
        self.interval = interval
        self.phase = "run"
        self.samples: list[dict] = []
        self.markers: list[dict] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_phase(self, name: str) -> None:
        self.markers.append({"t": round(time.time(), 3), "phase": name})
        self.phase = name

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                rec = {"t": round(time.time(), 3), "phase": self.phase}
                rec.update(_read_io(self.pid))
                rec.update(_read_status(self.pid))
                self.samples.append(rec)
                self._stop.wait(self.interval)
        except OSError as e:
            self.error = str(e)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> dict:
        """Дельты дискового I/O по фазам + RSS в покое и пик под нагрузкой."""
        result: dict = {"pid": self.pid, "error": self.error,
                        "samples": len(self.samples), "phases": {}}
        if not self.samples:
            return result
        groups: dict[str, list[dict]] = {}
        for rec in self.samples:
            groups.setdefault(rec["phase"], []).append(rec)
        for name, recs in groups.items():
            first, last = recs[0], recs[-1]
            dt = max(last["t"] - first["t"], 1e-9)
            peak_kib = max(r["vmrss"] for r in recs)
            result["phases"][name] = {
                "seconds": round(dt, 1),
                "read_bytes": last["read_bytes"] - first["read_bytes"],
                "read_mib_per_s": round(
                    (last["read_bytes"] - first["read_bytes"]) / dt / 2**20, 2),
                "rchar": last["rchar"] - first["rchar"],
                "syscr": last["syscr"] - first["syscr"],
                "syscw": last["syscw"] - first["syscw"],
                "write_bytes": last["write_bytes"] - first["write_bytes"],
                "rss_first_kib": first["vmrss"],
                "rss_peak_kib": peak_kib,
                "rss_peak_gib": round(peak_kib / 2**20, 2),
            }
        result["rss_idle_kib"] = self.samples[0]["vmrss"]
        result["rss_peak_gib"] = round(
            max(r["vmrss"] for r in self.samples) / 2**20, 2)
        result["vmhwm_last_kib"] = self.samples[-1]["vmhwm"]
        return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Посекундная съёмка /proc/<pid>/io и RSS процесса инференса.")
    ap.add_argument("--pid", type=int, help="pid процесса (иначе --port)")
    ap.add_argument("--port", type=int, help="порт движка (--port N в cmdline)")
    ap.add_argument("--interval", type=float, default=1.0, help="период съёмки, с")
    ap.add_argument("--phase", action="append", nargs=2, default=None,
                    metavar=("NAME", "SEC"),
                    help="последовательные фазы, напр. --phase load 20 "
                         "--phase warmup 30 --phase bench 120 (можно повторять)")
    ap.add_argument("--duration", type=float, default=60.0,
                    help="длительность фазы run, если --phase не задан")
    ap.add_argument("--out", required=True, help="JSONL-файл результата")
    args = ap.parse_args()

    sampler = IoRssSampler(pid=args.pid, port=args.port, interval=args.interval)
    print(f"pid={sampler.pid}, съёмка в {args.out}", flush=True)
    sampler.start()
    if args.phase:
        for name, seconds in args.phase:
            sampler.set_phase(name)
            time.sleep(float(seconds))
    else:
        sampler.set_phase("run")
        time.sleep(args.duration)
    sampler.stop()

    with open(args.out, "w") as f:
        for marker in sampler.markers:
            f.write(json.dumps(marker, ensure_ascii=False) + "\n")
        for rec in sampler.samples:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(sampler.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
