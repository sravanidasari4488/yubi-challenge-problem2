"""Environment block for the benchmark report (CPU, RAM, versions, seed, data size)."""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from importlib import metadata


@dataclass(frozen=True)
class EnvInfo:
    """Measured host / runtime facts (never hand-typed into the report)."""

    python: str
    platform: str
    processor: str
    cpu_model: str
    cpu_count: int | None
    ram_gb: float | None
    numpy: str
    pandas: str
    lightgbm: str
    sklearn: str
    matplotlib: str
    seed: int
    n_bonds: int
    n_trade_rows: int
    n_panel_rows: int
    n_days: int
    measured_on_this_machine: bool = True


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _ram_gb() -> float | None:
    """Best-effort physical RAM; Windows via ctypes, else POSIX sysconf."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / (1024.0**3)
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return float(pages * page_size) / (1024.0**3)
    except Exception:
        return None
    return None


def _cpu_model() -> str:
    """Human-readable CPU model when the OS exposes it."""
    proc = platform.processor() or platform.machine() or "unknown"
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            return str(name).strip() or proc
        except Exception:
            return proc
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return proc


def collect_env(
    *,
    seed: int,
    n_bonds: int,
    n_trade_rows: int,
    n_panel_rows: int,
    n_days: int,
) -> EnvInfo:
    """Snapshot the machine and library versions used for this run."""
    return EnvInfo(
        python=sys.version.split()[0],
        platform=platform.platform(),
        processor=platform.processor() or platform.machine(),
        cpu_model=_cpu_model(),
        cpu_count=os.cpu_count(),
        ram_gb=_ram_gb(),
        numpy=_pkg_version("numpy"),
        pandas=_pkg_version("pandas"),
        lightgbm=_pkg_version("lightgbm"),
        sklearn=_pkg_version("scikit-learn"),
        matplotlib=_pkg_version("matplotlib"),
        seed=seed,
        n_bonds=n_bonds,
        n_trade_rows=n_trade_rows,
        n_panel_rows=n_panel_rows,
        n_days=n_days,
        measured_on_this_machine=True,
    )
