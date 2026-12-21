import gc
import multiprocessing as mp
import os
import random
import signal
import time

import numpy as np

from algorithms import ALGO_NAMES, MAX_SELECTED, classify_batch, classify_batch_torch, is_valid

NUM_BASKETS = 100
MAX_FRUIT = 1000
BACKEND = "gpu"  # "gpu": torch on the Apple GPU (MPS) plus multithreaded numba, or "cpu": numba worker processes
BATCH = 5000  # cases per batch for each CPU worker
GPU_BATCH = 1_600_000  # cases per batch on the GPU
CPU_FRACTION = 0.8  # fraction of CPU cores to run workers on
MASK_BASKETS = 0  # the last MASK_BASKETS baskets of each generated case are set to all 0's
SHRINK_ATTEMPTS = 100_000  # random-removal attempts before giving up
LAM_RANGE = (0.003, 1.0)  # log-uniform range for per-slot Poisson removal rate
ALGOS = list(ALGO_NAMES)  # algorithms tried on each case; a case fails if all of these fail


class Baskets:
    def __init__(self, baskets, method=None, params=None):
        if len(baskets) != NUM_BASKETS:
            raise ValueError(f"expected {NUM_BASKETS} baskets, got {len(baskets)}")
        self.baskets = baskets
        self.method = method  # name of the generator that produced this case
        self.params = params  # generator-specific parameters for this case, if any
        self.total_a, self.total_b, self.total_c = map(sum, zip(*baskets))

    def check(self, selection):
        """Return (True, None) if valid, else (False, reason)."""
        if len(selection) != NUM_BASKETS:
            return False, f"selection has length {len(selection)}, expected {NUM_BASKETS}"

        count = sum(selection)
        if count > MAX_SELECTED:
            return False, f"selected {count} baskets, expected at most {MAX_SELECTED}"

        chosen = [b for b, s in zip(self.baskets, selection) if s]
        sum_a, sum_b, sum_c = map(sum, zip(*chosen)) if chosen else (0, 0, 0)

        reasons = []
        if 2 * sum_a < self.total_a:
            reasons.append(f"A: {sum_a} < half of {self.total_a}")
        if 2 * sum_b < self.total_b:
            reasons.append(f"B: {sum_b} < half of {self.total_b}")
        if 2 * sum_c < self.total_c:
            reasons.append(f"C: {sum_c} < half of {self.total_c}")

        if reasons:
            return False, "; ".join(reasons)
        return True, None


# ---------------------------------------------------------------------------
# Random sources. The generators only use these methods, so the same generator code runs
# on numpy arrays (CPU) or torch tensors (GPU).
# ---------------------------------------------------------------------------

class NumpyRNG:
    def __init__(self, seed=None):
        self.g = np.random.default_rng(seed)

    def integers(self, low, high, size=None):
        return self.g.integers(low, high, size)

    def uniform(self, low, high, size):
        return self.g.uniform(low, high, size)

    def random(self, size):
        return self.g.random(size, dtype=np.float32)

    def where(self, cond, a, b):
        return np.where(cond, a, b)

    def to_int(self, x):
        return np.asarray(x).astype(np.int64, copy=False)

    def empty(self, shape):
        return np.empty(shape, np.int64)

    def split(self, n, parts):
        """Random split of n cases among `parts` generators (each case's choice uniform)."""
        return self.g.multinomial(n, [1 / parts] * parts).tolist()

    def to_numpy(self, x):
        return np.asarray(x)


class TorchRNG:
    def __init__(self, device="mps"):
        import torch
        self.torch, self.device = torch, torch.device(device)
        torch.manual_seed(int.from_bytes(os.urandom(8), "little") >> 1)

    def _t(self, x):
        return x if isinstance(x, self.torch.Tensor) else self.torch.tensor(x, device=self.device)

    def integers(self, low, high, size=None):
        """Uniform ints in [low, high), with numpy-style broadcasting of low and high."""
        low, high = self._t(low).int(), self._t(high).int()
        if size is None:
            size = self.torch.broadcast_shapes(low.shape, high.shape)
        span = high - low
        r = (self.random(size) * span).floor().int()
        return low + self.torch.minimum(r, span - 1)  # guard against float rounding up to span

    def uniform(self, low, high, size):
        return low + (high - low) * self.random(size)

    def random(self, size):
        return self.torch.rand(size, device=self.device)

    def where(self, cond, a, b):
        return self.torch.where(cond, a, b)

    def to_int(self, x):
        return x.int()  # truncation; generator values are never negative

    def empty(self, shape):
        return self.torch.empty(shape, dtype=self.torch.int32, device=self.device)

    def split(self, n, parts):
        """Even split. A random split changes tensor shapes every batch, which makes MPS
        about 5x slower; cases are independent, so this keeps the same generator mix."""
        return [n // parts + (i < n % parts) for i in range(parts)]

    def to_numpy(self, x):
        return x.cpu().numpy()


# ---------------------------------------------------------------------------
# Generators. Each returns (cases, params): an int array of shape (n, NUM_BASKETS, 3), and
# either None or a dict of per-case parameters, each an array (or tuple of arrays) of length n.
# ---------------------------------------------------------------------------

def _gen_uniform(rng, n):
    """Every count uniform in [0, MAX_FRUIT]."""
    return rng.integers(0, MAX_FRUIT + 1, (n, NUM_BASKETS, 3)), None


def _gen_sparse(rng, n):
    """Each count is zero with some probability, else uniform."""
    shape = (n, NUM_BASKETS, 3)
    p_zero = rng.uniform(0.3, 0.95, (n, 1, 1))
    return rng.where(rng.random(shape) < p_zero, 0, rng.integers(1, MAX_FRUIT + 1, shape)), None


def _gen_skewed(rng, n):
    """Counts drawn with a power-law skew toward small values."""
    k = rng.uniform(2, 6, (n, 1, 1))
    return rng.to_int(MAX_FRUIT * rng.random((n, NUM_BASKETS, 3)) ** k), None


def _gen_extremes(rng, n):
    """Each count is either 0 or 1."""
    p_max = rng.uniform(0.05, 0.95, (n, 1, 1))
    return rng.where(rng.random((n, NUM_BASKETS, 3)) < p_max, 2, 0), None


def _per_type_range(rng, lo, hi):
    """Fill baskets uniformly from per-case, per-type [lo, hi] ranges of shape (n, 1, 3)."""
    ranges = {f: (lo[:, 0, k], hi[:, 0, k]) for k, f in enumerate("ABC")}
    return rng.integers(lo, hi + 1, (len(lo), NUM_BASKETS, 3)), ranges


def _gen_per_type_range(rng, n):
    """Each fruit type gets its own random [lo, hi] range."""
    lo = rng.integers(0, MAX_FRUIT + 1, (n, 1, 3))
    hi = rng.integers(lo, MAX_FRUIT + 1)
    return _per_type_range(rng, lo, hi)


def _gen_per_type_range_a01(rng, n):
    """Like _gen_per_type_range, but A's range is always [0, 1]."""
    lo = rng.integers(0, MAX_FRUIT + 1, (n, 1, 3))
    hi = rng.integers(lo, MAX_FRUIT + 1)
    lo[..., 0], hi[..., 0] = 0, 1
    return _per_type_range(rng, lo, hi)


GENERATORS = [
    _gen_uniform,
    _gen_sparse,
    _gen_skewed,
    _gen_extremes,
    _gen_per_type_range,
    _gen_per_type_range_a01,
]


def generate_batch(rng, n):
    """Generate n cases, each from a randomly chosen generator. Cases from the same generator
    are stored contiguously. Returns (cases, blocks): cases (n, NUM_BASKETS, 3), and a list of
    (generator index, first case, end case, generator params) for each block."""
    out = rng.empty((n, NUM_BASKETS, 3))
    blocks, start = [], 0
    for g, count in enumerate(rng.split(n, len(GENERATORS))):
        if count:
            cases, gen_params = GENERATORS[g](rng, count)
            out[start:start + count] = rng.to_int(cases)
            blocks.append((g, start, start + count, gen_params))
            start += count
    if MASK_BASKETS:
        out[:, -MASK_BASKETS:] = 0
    return out, blocks


def case_at(rng, out, blocks, k):
    """Build the Baskets object for case k of a generated batch."""
    g, start, _, gen_params = next(blk for blk in blocks if blk[1] <= k < blk[2])
    p = None
    if gen_params is not None:
        get = lambda a: rng.to_numpy(a[k - start]).tolist()
        p = {name: tuple(map(get, v)) if isinstance(v, tuple) else get(v)
             for name, v in gen_params.items()}
    return Baskets(rng.to_numpy(out[k]).tolist(), GENERATORS[g].__name__, p)


def random_baskets():
    """Return a single random Baskets instance."""
    rng = NumpyRNG()
    return case_at(rng, *generate_batch(rng, 1), 0)


# ---------------------------------------------------------------------------
# Running the search
# ---------------------------------------------------------------------------

def _summarize(rng, out, blocks, codes):
    """Turn a batch's classifier codes into (per-algorithm pass counts, failing case, reason).
    Counts stop at the first failing case, which is re-checked with is_valid on ALGOS."""
    codes = rng.to_numpy(codes)
    fails = np.flatnonzero(codes < 0)
    end = int(fails[0]) if fails.size else len(codes)
    counts = dict(zip(ALGO_NAMES, np.bincount(codes[:end], minlength=len(ALGO_NAMES)).tolist()))
    if not fails.size:
        return counts, None, None
    b = case_at(rng, out, blocks, end)
    ok, reason = is_valid(b, ALGOS)
    if ok:
        raise RuntimeError(f"batch classifier failed a case that is_valid passes with {reason}")
    return counts, b, reason


def _cpu_worker(queue, overrides):
    """Run batches forever, reporting results; stop after the first failure."""
    apply_overrides(overrides)  # worker processes re-import this module, so re-apply the settings
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    gc.disable()  # no reference cycles are created; GC only slows list building
    rng = NumpyRNG()
    while True:
        out, blocks = generate_batch(rng, BATCH)
        result = _summarize(rng, out, blocks, classify_batch(out, ALGOS))
        queue.put(result)
        if result[1] is not None:
            return


def _cpu_results(overrides):
    """Yield batch results from CPU worker processes."""
    classify_batch(generate_batch(NumpyRNG(), 10)[0], ALGOS)  # compile or load the numba kernels once
    queue = mp.Queue()
    workers = [mp.Process(target=_cpu_worker, args=(queue, overrides), daemon=True)
               for _ in range(max(1, int((os.cpu_count() or 1) * CPU_FRACTION)))]
    for w in workers:
        w.start()
    try:
        while True:
            yield queue.get()
    finally:
        for w in workers:
            w.terminate()


def _gpu_results():
    """Yield batch results from the GPU, generating and classifying in this process."""
    rng = TorchRNG("mps")
    while True:
        out, blocks = generate_batch(rng, GPU_BATCH)
        yield _summarize(rng, out, blocks, classify_batch_torch(out, ALGOS))


def _report(b, reason):
    print(f"Reason: {reason}")
    if b.method is not None:
        print(f"Method: {b.method}")
    if b.params is not None:
        print(f"Params: {b.params}")
    print(f"Totals: A={b.total_a} B={b.total_b} C={b.total_c}")
    print(b.baskets)


def _still_fails(cand):
    """Return (Baskets, reason) if every algorithm in ALGOS fails on cand, else None."""
    c = Baskets(cand)
    ok, reason = is_valid(c, ALGOS)
    return None if ok else (c, reason)


def _single_removal(b):
    """Try removing one fruit from each slot in random order; return the first still-failing case."""
    positions = [(i, j) for i, bk in enumerate(b.baskets) for j in range(3) if bk[j] > 0]
    random.shuffle(positions)
    for i, j in positions:
        cand = list(b.baskets)
        cand[i] = list(cand[i])
        cand[i][j] -= 1
        found = _still_fails(cand)
        if found:
            return found
    return None


def _random_removal(b, rng):
    """Remove Poisson(lam) fruit from every slot, with a new lam each attempt;
    return the first still-failing case within SHRINK_ATTEMPTS attempts."""
    arr = np.array(b.baskets)
    log_lo, log_hi = np.log(LAM_RANGE[0]), np.log(LAM_RANGE[1])
    for _ in range(SHRINK_ATTEMPTS):
        lam = np.exp(rng.uniform(log_lo, log_hi))
        cand = np.maximum(arr - rng.poisson(lam, arr.shape), 0)
        if (cand == arr).all():
            continue
        found = _still_fails(cand.tolist())
        if found:
            return found
    return None


def shrink(b, reason):
    """Shrink a failing case while every algorithm in ALGOS still fails: single-fruit removals first, then
    random multi-fruit removals when stuck. Report and return the final case."""
    rng = np.random.default_rng()
    step = single = multi = 0
    while True:
        found = _single_removal(b)
        if found:
            single += 1
        else:
            found = _random_removal(b, rng)
            if not found:
                break
            multi += 1
        step += 1
        b, reason = found
        print(f"\rShrink step {step}: Totals A={b.total_a} B={b.total_b} C={b.total_c}\033[K",
              end="", flush=True)
    print(f"\nSmallest case after {step} steps (no single fruit removal and "
          f"{SHRINK_ATTEMPTS} random removals kept every algorithm in {ALGOS} failing):")
    print(f"Successful shrinks: {single} single-fruit, {multi} random")
    _report(b, reason)
    return b


def _fmt_share(name, n, passed):
    """'name 12.34%'; a share that rounds to 0.00% also shows its case count."""
    pct = f"{100 * n / max(passed, 1):.2f}%"
    return f"{name} {pct}" + (f" ({n:,} case{'' if n == 1 else 's'})" if pct == "0.00%" else "")


def _fmt_elapsed(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s" if m else f"{s}s"


def main(limit=None, overrides=None):
    """Test random cases until one fails, or until `limit` cases pass (if given).
    On failure, shrink the failing case. `overrides` maps setting names to new values."""
    overrides = overrides or {}
    apply_overrides(overrides)
    start = time.perf_counter()
    results = _gpu_results() if BACKEND == "gpu" else _cpu_results(overrides)
    totals = dict.fromkeys(ALGO_NAMES, 0)
    passed = 0
    print(f"Algorithms: {', '.join(ALGOS)}")
    print(f"Generators: {', '.join(g.__name__[len('_gen_'):] for g in GENERATORS)}")
    print("Settings: " + ", ".join(f"{name.lower()}={globals()[name]}" for name in
                                   ("BACKEND", "MAX_FRUIT", "BATCH", "GPU_BATCH", "CPU_FRACTION")))
    failed = None
    try:
        for counts, b, reason in results:
            for name, n in counts.items():
                totals[name] += n
            passed = sum(totals.values())
            if b is not None:
                print(f"\nFailed after {passed} passes")
                _report(b, reason)
                failed = b, reason
                break
            elapsed = time.perf_counter() - start
            by_algo = " › ".join(_fmt_share(name, totals[name], passed) for name in ALGOS)
            print(f"\rPassed: {passed:,}  {passed / elapsed:,.0f} cases/s  {_fmt_elapsed(elapsed)}  ({by_algo})\033[K",
                  end="", flush=True)
            if limit is not None and passed >= limit:
                print(f"\nReached limit with no failure.")
                break
    finally:
        results.close()
        elapsed = time.perf_counter() - start
        batch = GPU_BATCH if BACKEND == "gpu" else BATCH
        print(f"\n{passed / elapsed:,.0f} cases/s over {_fmt_elapsed(elapsed)}, BACKEND={BACKEND}, batch={batch}")
    if failed is not None:
        shrink(*failed)


# Settings that can be overridden from the command line, e.g. --max-fruit 10 --backend gpu
SETTINGS = ["BACKEND", "NUM_BASKETS", "MAX_FRUIT", "BATCH", "GPU_BATCH", "CPU_FRACTION",
            "MASK_BASKETS", "SHRINK_ATTEMPTS", "LAM_RANGE", "GENERATORS", "ALGOS"]
GENERATORS_BY_NAME = {name[len("_gen_"):]: fn for name, fn in globals().items() if name.startswith("_gen_")}


def apply_overrides(overrides):
    """Set module settings from {name: value}; GENERATORS is given as a list of generator names."""
    for name, value in overrides.items():
        if name == "GENERATORS":
            GENERATORS[:] = [GENERATORS_BY_NAME[g] for g in value]
        else:
            globals()[name] = value


def _parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Search random cases for one that every selected algorithm fails.")
    parser.add_argument("--limit", type=int, help="stop after this many passing cases")
    defaults = {name: globals()[name] for name in SETTINGS}
    defaults["GENERATORS"] = [g.__name__[len("_gen_"):] for g in GENERATORS]
    for name, default in defaults.items():
        flag = "--" + name.lower().replace("_", "-")
        if name == "BACKEND":
            parser.add_argument(flag, choices=["cpu", "gpu"], default=default, help=f"default: {default}")
        elif name == "LAM_RANGE":
            parser.add_argument(flag, type=float, nargs=2, default=list(default), metavar=("LO", "HI"),
                                help=f"default: {default[0]} {default[1]}")
        elif name == "GENERATORS":
            parser.add_argument(flag, nargs="+", choices=list(GENERATORS_BY_NAME), default=default, metavar="NAME",
                                help=f"generators to use, from: {' '.join(GENERATORS_BY_NAME)} (default: {' '.join(default)})")
        elif name == "ALGOS":
            parser.add_argument(flag, nargs="+", choices=ALGO_NAMES, default=default, metavar="NAME",
                                help=f"algorithms to try on each case, from: {' '.join(ALGO_NAMES)} "
                                     f"(default: {' '.join(default)})")
        else:
            parser.add_argument(flag, type=type(default), default=default, help=f"default: {default}")
    args = vars(parser.parse_args())
    overrides = {name: args[name.lower()] for name in SETTINGS if args[name.lower()] != defaults[name]}
    if "LAM_RANGE" in overrides:
        overrides["LAM_RANGE"] = tuple(overrides["LAM_RANGE"])
    return args["limit"], overrides


if __name__ == "__main__":
    main(*_parse_args())
