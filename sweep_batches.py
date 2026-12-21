"""Sweep the performance settings of fruit_basket_gen_tests.py and report steady-state throughput.

Usage:
    python3 sweep_batches.py                                  # sweep both backends with defaults
    python3 sweep_batches.py --backends gpu --gpu-batches 100000 200000 400000
    python3 sweep_batches.py --generators extremes --algos greedy_normalized --duration 20

For each configuration the search runs for --warmup seconds (worker startup, numba compile),
then cases are counted for --duration seconds. Throughput depends on the generator and
algorithm mix, so sweep with the same --generators / --algos you plan to search with.
"""
import argparse
import itertools
import time

import fruit_basket_gen_tests as f


def measure(backend, overrides, warmup, duration):
    """Run the search with these settings; return (cases/s after warmup, failures seen)."""
    f.apply_overrides(overrides)
    results = f._gpu_results() if backend == "gpu" else f._cpu_results(overrides)
    start = time.perf_counter()
    t_first = t_last = None
    cases = failures = 0
    try:
        for counts, b, _ in results:
            now = time.perf_counter()
            failures += b is not None
            if now - start < warmup:
                continue
            if t_first is None:  # measure from the first batch that completes after warmup
                t_first = now
                continue
            cases += sum(counts.values())
            t_last = now
            if now - t_first >= duration:
                break
    finally:
        results.close()
    rate = cases / (t_last - t_first) if t_last and t_last > t_first else 0.0
    return rate, failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    p.add_argument("--batches", nargs="+", type=int, default=[1000, 2000, 5000, 10000, 20000, 50000],
                   help="CPU BATCH values")
    p.add_argument("--cpu-fractions", nargs="+", type=float, default=[0.5, 0.8, 1.0],
                   help="CPU_FRACTION values")
    p.add_argument("--gpu-batches", nargs="+", type=int, default=[50_000, 100_000, 200_000, 400_000, 800_000],
                   help="GPU_BATCH values")
    p.add_argument("--warmup", type=float, default=5.0, help="seconds to skip at the start of each run")
    p.add_argument("--duration", type=float, default=10.0, help="seconds to measure each run")
    p.add_argument("--generators", nargs="+", choices=list(f.GENERATORS_BY_NAME),
                   help="generators to use (default: the GENERATORS list in fruit_basket_gen_tests.py)")
    p.add_argument("--algos", nargs="+", choices=f.ALGO_NAMES, help="algorithms to use (default: all)")
    args = p.parse_args()

    mix = {}
    if args.generators:
        mix["GENERATORS"] = args.generators
    if args.algos:
        mix["ALGOS"] = args.algos
    f.apply_overrides(mix)
    print(f"Generators: {' '.join(g.__name__[len('_gen_'):] for g in f.GENERATORS)} | "
          f"algorithms: {' '.join(f.ALGOS)} | warmup {args.warmup:g}s, measure {args.duration:g}s per run")

    configs = []
    if "cpu" in args.backends:
        configs += [("cpu", {"BATCH": b, "CPU_FRACTION": c})
                    for c, b in itertools.product(args.cpu_fractions, args.batches)]
    if "gpu" in args.backends:
        configs += [("gpu", {"GPU_BATCH": b}) for b in args.gpu_batches]

    results = []
    for i, (backend, settings) in enumerate(configs, 1):
        label = " ".join(f"{k.lower()}={v}" for k, v in settings.items())
        print(f"[{i}/{len(configs)}] {backend} {label} ...", end=" ", flush=True)
        rate, failures = measure(backend, {**mix, **settings}, args.warmup, args.duration)
        note = f"  ({failures} failing case(s) found; their workers stopped early)" if failures else ""
        print(f"{rate:,.0f} cases/s{note}")
        results.append((rate, backend, settings))

    print("\nResults, fastest first:")
    for rate, backend, settings in sorted(results, key=lambda r: -r[0]):
        label = " ".join(f"{k.lower()}={v}" for k, v in settings.items())
        print(f"  {rate:>12,.0f} cases/s  {backend:3s}  {label}")
    for backend in args.backends:
        best = max((r for r in results if r[1] == backend), key=lambda r: r[0], default=None)
        if best:
            flags = " ".join(f"--{k.lower().replace('_', '-')} {v}" for k, v in best[2].items())
            print(f"Best {backend}: --backend {backend} {flags}  ({best[0]:,.0f} cases/s)")


if __name__ == "__main__":
    main()
