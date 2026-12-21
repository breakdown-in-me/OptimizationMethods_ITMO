import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import json
from time import perf_counter
import numpy as np
from functions import get_function
from optimizer import optimize


def trial(t, seed, mode, limit):
    count = 0

    def counted(x):
        nonlocal count
        count += 1
        if count > limit or x.shape != (2,) or not np.all((lo <= x) & (x <= hi)):
            raise RuntimeError("Нарушены условия запуска")
        return t(x)

    lo, hi = np.array(t.bounds).T
    start = perf_counter()
    r = optimize(counted, t.bounds, limit, seed, t.constraints, mode=mode)
    elapsed = perf_counter() - start
    x = r["x"]
    value = t(x)
    assert count == r["nfe"] == len(r["history"]) and value == r["f"]
    scale = max(1, abs(t.f_star))
    error = (value - t.f_star) / scale
    first = next((i for i, v in enumerate(r["history"], 1)
                  if (v - t.f_star) / scale <= t.eps), None)
    return dict(func=t.name, mode=mode, seed=seed, x1=float(x[0]), x2=float(x[1]),
                f=value, nfe=count, time_s=elapsed, error=error,
                success=error <= t.eps, first=first)


def series(t, mode, seed, runs, limit):
    if runs > 1:
        trial(t, 0, mode, limit)
    rows = [trial(t, s, mode, limit) for s in range(seed, seed + runs)]
    if runs > 1:
        f = [r["f"] for r in rows]
        print(mode, "лучшее / медиана / худшее", min(f), np.median(f), max(f))
        for key in ("success", "time_s", "nfe", "first"):
            vals = [r[key] for r in rows if r[key] is not None]
            print(key, (np.median(vals) if key == "first" else np.mean(vals)) if vals else "—")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--func", default="rosenbrock")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--max-nfe", type=int, default=10000)
    p.add_argument("--mode", choices=["ga", "bfgs", "hybrid", "all"], default="hybrid")
    args = p.parse_args()
    modes = ["hybrid", "ga", "bfgs"] if args.mode == "all" else [args.mode]
    data = []
    for mode in modes:
        data.extend(series(get_function(args.func), mode, args.seed, args.runs, args.max_nfe))
        if args.runs == 1:
            r = data[-1]
            print("seed={seed} x*=({x1:.12g}, {x2:.12g}) f(x*)={f:.10g} NFE={nfe} время={time_s:.5f} с".format(**r),
                  "успех" if r["success"] else "порог не достигнут")
            print("JSON:", json.dumps(r))
    if args.runs > 1 and args.mode == "all":
        with open("results.csv", "w", newline="", encoding="utf8") as file:
            out = csv.DictWriter(file, fieldnames=data[0].keys())
            out.writeheader()
            out.writerows(data)
