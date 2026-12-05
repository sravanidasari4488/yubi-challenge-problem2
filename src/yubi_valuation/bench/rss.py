"""Process resident-set size (RSS) without an extra dependency."""

from __future__ import annotations

import sys


def current_rss_bytes() -> int | None:
    """Best-effort current / peak RSS in bytes (Windows WorkingSet or POSIX ru_maxrss)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            # Explicit argtypes so the pseudo-handle -1 is not truncated on Win64.
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            ok = bool(psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb))
            if not ok:
                return None
            # Peak working set since process start (closest portable "peak RSS").
            return int(counters.PeakWorkingSetSize)
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux: kilobytes; macOS: bytes.
        if sys.platform == "darwin":
            return int(usage)
        return int(usage) * 1024
    except Exception:
        return None


def current_rss_mib() -> float | None:
    """Current RSS in MiB, or ``None`` if unavailable."""
    raw = current_rss_bytes()
    if raw is None:
        return None
    return float(raw) / (1024.0 * 1024.0)


class PeakRSSTracker:
    """Sample RSS around a block and keep the maximum observed."""

    def __init__(self) -> None:
        """Start with no samples."""
        self.peak_mib: float | None = None

    def sample(self) -> None:
        """Record current RSS if higher than the running peak."""
        val = current_rss_mib()
        if val is None:
            return
        if self.peak_mib is None or val > self.peak_mib:
            self.peak_mib = val
