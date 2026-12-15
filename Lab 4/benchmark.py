"""Measure a fresh run, including imports, JIT compilation and file output."""

import json
import platform
import sys
from pathlib import Path
from time import perf_counter


def peak_resident_bytes():
    if sys.platform == "win32":
        from ctypes import POINTER, Structure, WinDLL, WinError, byref, c_size_t, sizeof
        from ctypes.wintypes import BOOL, DWORD, HANDLE

        class ProcessMemoryCounters(Structure):
            _fields_ = [
                ("cb", DWORD),
                ("PageFaultCount", DWORD),
                ("PeakWorkingSetSize", c_size_t),
                ("WorkingSetSize", c_size_t),
                ("QuotaPeakPagedPoolUsage", c_size_t),
                ("QuotaPagedPoolUsage", c_size_t),
                ("QuotaPeakNonPagedPoolUsage", c_size_t),
                ("QuotaNonPagedPoolUsage", c_size_t),
                ("PagefileUsage", c_size_t),
                ("PeakPagefileUsage", c_size_t),
            ]

        current_process = WinDLL("kernel32").GetCurrentProcess
        current_process.restype = HANDLE
        get_memory_info = WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_memory_info.argtypes = [HANDLE, POINTER(ProcessMemoryCounters), DWORD]
        get_memory_info.restype = BOOL
        counters = ProcessMemoryCounters()
        counters.cb = sizeof(counters)
        if not get_memory_info(current_process(), byref(counters), counters.cb):
            raise WinError()
        return counters.PeakWorkingSetSize

    import resource

    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum if sys.platform == "darwin" else maximum * 1024


def benchmark():
    start = perf_counter()
    from main import main

    main()
    elapsed = perf_counter() - start
    peak = peak_resident_bytes()

    import numba
    import numpy

    result = {
        "wall_seconds": round(elapsed, 6),
        "peak_resident_mib": round(peak / (1024 ** 2), 3),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "numba": numba.__version__,
    }
    report = json.dumps(result, indent=2) + "\n"
    output = Path(__file__).parent / "results" / "benchmark.json"
    output.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    benchmark()
