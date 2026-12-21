import gc
import multiprocessing as mp
import os
import random
import signal
import time

import numpy as np

from algorithms import ALGORITHMS, MAX_SELECTED, is_valid

NUM_BASKETS = 100
MAX_FRUIT = 100
BATCH = 5000
MASK_BASKETS = 0  # the last MASK_BASKETS baskets of each generated case are set to all 0's
SHRINK_ATTEMPTS = 100_000  # random-removal attempts before giving up
LAM_RANGE = (0.003, 1.0)  # log-uniform range for per-slot Poisson removal rate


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


# Each generator returns (cases, params): an int array of shape (n, NUM_BASKETS, 3),
# and either None or a list of n per-case parameter values.

def _gen_uniform(rng, n):
    """Every count uniform in [0, MAX_FRUIT]."""
    return rng.integers(0, MAX_FRUIT + 1, (n, NUM_BASKETS, 3)), None


def _gen_sparse(rng, n):
    """Each count is zero with some probability, else uniform."""
    shape = (n, NUM_BASKETS, 3)
    p_zero = rng.uniform(0.3, 0.95, (n, 1, 1))
    return np.where(rng.random(shape) < p_zero, 0, rng.integers(1, MAX_FRUIT + 1, shape)), None


def _gen_skewed(rng, n):
    """Counts drawn with a power-law skew toward small values."""
    k = rng.uniform(2, 6, (n, 1, 1))
    return (MAX_FRUIT * rng.random((n, NUM_BASKETS, 3)) ** k).astype(np.int64), None


def _gen_extremes(rng, n):
    """Each count is either 0 or MAX_FRUIT."""
    p_max = rng.uniform(0.05, 0.95, (n, 1, 1))
    return np.where(rng.random((n, NUM_BASKETS, 3)) < p_max, MAX_FRUIT, 0), None


def _per_type_range(rng, lo, hi):
    """Fill baskets uniformly from per-case, per-type [lo, hi] ranges of shape (n, 1, 3)."""
    ranges = [dict(zip("ABC", zip(l, h))) for l, h in zip(lo[:, 0].tolist(), hi[:, 0].tolist())]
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


def random_baskets_batch(rng, n):
    """Return n random Baskets, each from a randomly chosen generator."""
    which = rng.integers(0, len(GENERATORS), n)
    out = np.empty((n, NUM_BASKETS, 3), dtype=np.int64)
    params = [None] * n
    for g, gen in enumerate(GENERATORS):
        idx = np.flatnonzero(which == g)
        if idx.size:
            out[idx], gen_params = gen(rng, idx.size)
            if gen_params is not None:
                for k, p in zip(idx.tolist(), gen_params):
                    params[k] = p
    if MASK_BASKETS:
        out[:, -MASK_BASKETS:] = 0
    return [Baskets(case, GENERATORS[g].__name__, p)
            for case, g, p in zip(out.tolist(), which.tolist(), params)]


def random_baskets():
    """Return a single random Baskets instance."""
    return random_baskets_batch(np.random.default_rng(), 1)[0]


ALGO_NAMES = [name for name, _ in ALGORITHMS]


def _worker(queue):
    """Run batches forever, reporting per-algorithm pass counts (which algorithm in is_valid
    proved each case); report and stop on first failure."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    gc.disable()  # no reference cycles are created; GC only slows list building
    rng = np.random.default_rng()
    while True:
        counts = dict.fromkeys(ALGO_NAMES, 0)
        for b in random_baskets_batch(rng, BATCH):
            ok, info = is_valid(b)
            if not ok:
                queue.put((counts, b, info))
                return
            counts[info] += 1
        queue.put((counts, None, None))


def _report(b, reason):
    print(f"Reason: {reason}")
    if b.method is not None:
        print(f"Method: {b.method}")
    if b.params is not None:
        print(f"Params: {b.params}")
    print(f"Totals: A={b.total_a} B={b.total_b} C={b.total_c}")
    print(b.baskets)


def _still_fails(cand):
    """Return (Baskets, reason) if every algorithm fails on cand, else None."""
    c = Baskets(cand)
    ok, reason = is_valid(c)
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
    """Shrink a failing case while every algorithm still fails: single-fruit removals first, then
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
          f"{SHRINK_ATTEMPTS} random removals kept every algorithm failing):")
    print(f"Successful shrinks: {single} single-fruit, {multi} random")
    _report(b, reason)
    return b


def main(limit=None):
    """Test random cases until one fails, or until `limit` cases pass (if given).
    On failure, shrink the failing case."""
    start = time.perf_counter()
    queue = mp.Queue()
    workers = [mp.Process(target=_worker, args=(queue,), daemon=True)
               for _ in range(os.cpu_count()//2 or 1)]
    for w in workers:
        w.start()
    totals = dict.fromkeys(ALGO_NAMES, 0)
    passed = 0
    failed = None
    try:
        while True:
            counts, b, reason = queue.get()
            for name, n in counts.items():
                totals[name] += n
            passed = sum(totals.values())
            if b is not None:
                print(f"\nFailed after {passed} passes")
                _report(b, reason)
                failed = b, reason
                break
            by_algo = " · ".join(f"{name} {n:,}" for name, n in totals.items())
            print(f"\rPassed: {passed:,}  ({by_algo})\033[K", end="", flush=True)
            if limit is not None and passed >= limit:
                print(f"\nReached limit with no failure.")
                break
    finally:
        for w in workers:
            w.terminate()
        rate = passed / (time.perf_counter() - start)
        print(f"\n{rate:,.0f} cases/s, BATCH={BATCH}")
    if failed is not None:
        shrink(*failed)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="stop after this many passing cases")
    main(parser.parse_args().limit)
