"""Measure one run of one algorithm in its own process.

A fresh process per run keeps memory left over from one algorithm out of the next one's figures.
"""

import gc
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from src.algorithms.registry import mine_spectrum
from src.data.cache import REPO_ROOT, load_baskets


def min_count_for(min_support: float, orders: int) -> int:
    """Smallest number of orders that reaches `min_support`."""
    # The tolerance stops 0.07 * 100 = 7.000000000000001 from becoming 8.
    return max(1, math.ceil(min_support * orders - 1e-9))


def parse_high_water(status: str) -> float | None:
    """Return the peak memory in MB from the text of /proc/self/status, if it is listed."""
    found = re.search(r"VmHWM:\s+(\d+) kB", status)
    return int(found.group(1)) / 1024 if found else None


def _peak_mb() -> float:
    """Highest memory (RSS) used by this process so far."""
    status = Path("/proc/self/status")
    if status.exists():
        # Linux: ru_maxrss can include the parent process, VmHWM does not.
        peak = parse_high_water(status.read_text())
        if peak is not None:
            return peak
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**2 if sys.platform == "darwin" else peak / 1024


def _forget_peak() -> bool:
    """Restart the Linux peak counter, so loading the data does not hide the mining peak."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False  # macOS, or a container that forbids it: the peak then includes loading


def measure(spec: dict) -> dict:
    """Run `spec` (path, algorithm, engine, min_count, optional target) in this process."""
    baskets = load_baskets(spec["path"])
    algorithm, engine = spec["algorithm"], spec["engine"]
    if engine != "python":
        import fim  # noqa: F401  (loaded now so the import is not timed)
    gc.collect()
    # The collector would slow down FP-Growth only, because its tree has many linked objects.
    gc.disable()
    peak_reset = _forget_peak()
    loaded = _peak_mb()
    reading = {}
    if engine != "python":
        # pyfim copies the Python lists on every call. With nothing frequent, that is all it does.
        start = time.perf_counter()
        mine_spectrum(algorithm, engine, baskets, len(baskets) + 1)
        reading = {"read_seconds": time.perf_counter() - start, "read_mb": _peak_mb() - loaded}
    start = time.perf_counter()
    found, work = mine_spectrum(
        algorithm, engine, baskets, spec["min_count"], spec.get("target", "all")
    )
    seconds = time.perf_counter() - start
    peak = _peak_mb()
    gc.enable()

    return {
        "orders": len(baskets),
        "seconds": seconds,
        "loaded_mb": loaded,
        "peak_mb": peak,
        "extra_mb": peak - loaded,
        "peak_reset": peak_reset,
        "itemsets": sum(found.values()),
        "longest": max((size for size, _ in found), default=0),
        # Equal for two runs when they find as many itemsets of every size and support.
        "fingerprint": hashlib.sha256(repr(sorted(found.items())).encode()).hexdigest()[:16],
        **reading,
        **work,
    }


def _limit_memory(gigabytes: float) -> None:
    if gigabytes and sys.platform == "linux":
        import resource

        limit = int(gigabytes * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def run_isolated(spec: dict, timeout_s: float, memory_limit_gb: float) -> dict:
    """Run `spec` in a new process. `status` is ok, timeout or failed."""
    command = [sys.executable, "-m", "src.experiments.measure", json.dumps(spec), str(memory_limit_gb)]
    try:
        done = subprocess.run(
            command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout_s
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"over {timeout_s} s"}
    if done.returncode != 0:
        # A negative code is a signal; -9 usually means the system ran out of memory.
        last_line = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
        return {"status": "failed", "error": last_line}
    return {"status": "ok", **json.loads(done.stdout.strip().splitlines()[-1])}


if __name__ == "__main__":
    _limit_memory(float(sys.argv[2]))
    print(json.dumps(measure(json.loads(sys.argv[1]))))
