"""Stretch (R9): latency of predict_rows at batch sizes 1, 10 and 100. Five runs each; median and range.
    python latency.py"""
import json
import os
import platform
import time
from pathlib import Path

from service import load_bundle, predict_rows

bundle = load_bundle()
rows = json.loads((Path(__file__).resolve().parent / "examples" / "batch_100.json").read_text())
predict_rows(bundle, rows[:1])                                   # warm-up, not timed
print(f"machine: {platform.platform()}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}")
for n in (1, 10, 100):
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        predict_rows(bundle, rows[:n])
        times.append(time.perf_counter() - t0)
    times.sort()
    print(f"batch {n:3d}: median {times[2] * 1000:7.1f} ms (range {times[0] * 1000:.1f} to {times[-1] * 1000:.1f}), "
          f"{times[2] * 1000 / n:6.2f} ms per row")
