"""Selection algorithms for the fruit basket problem.

Single-case API (used by the visualizer, shrinking and reporting):
    gluttony(b, order=None), greedy(b, order=None), greedy_normalized(b, order=None)
Each takes a case `b` (anything with .baskets, a list of [A, B, C] counts) and returns a
selection: a list of bools, one per basket. If `order` is a list, the selected basket
indices are appended to it in pick order. is_valid(b) tries them in ALGORITHMS order.

Batch API (used by the test generator):
    classify_batch(arr)        numpy int array (m, n, 3), runs on the CPU
    classify_batch_torch(t)    torch int tensor (m, n, 3), runs on its device (e.g. the GPU)
Both return, for each case, the index in ALGORITHMS of the first algorithm whose selection
is valid, or -1 if none is.

Both greedies are one lazy-greedy kernel compiled with numba; they differ only in the
per-fruit weights. classify_batch runs all three per case in one compiled loop. The GPU path
runs gluttony on the device and hands the cases it fails to the CPU kernel, multithreaded.
"""
import numpy as np
from numba import config, get_num_threads, njit, prange

# numba's built-in thread pool: the default OpenMP layer clashes with the copy torch loads.
config.THREADING_LAYER = "workqueue"

MAX_SELECTED = 51


# ---------------------------------------------------------------------------
# Shared kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _starting_needs(bk):
    """Half of each fruit's total, rounded up."""
    ta = tb = tc = 0
    for i in range(bk.shape[0]):
        ta += bk[i, 0]
        tb += bk[i, 1]
        tc += bk[i, 2]
    return (ta + 1) // 2, (tb + 1) // 2, (tc + 1) // 2


@njit(cache=True)
def _normalized_weights(na, nb, nc):
    """Weights that make value = sum(min(x, need)/start) an exact integer, scaled by
    start_a*start_b*start_c. A starting need of 0 always contributes 0, so its divisor is 1."""
    da = na if na else 1
    db = nb if nb else 1
    dc = nc if nc else 1
    return db * dc, da * dc, da * db


@njit(cache=True)
def _sift_down(keys, j, size):
    """Restore the max-heap property below position j."""
    while True:
        c = 2 * j + 1
        if c >= size:
            return
        if c + 1 < size and keys[c + 1] > keys[c]:
            c += 1
        if keys[c] <= keys[j]:
            return
        keys[c], keys[j] = keys[j], keys[c]
        j = c


@njit(cache=True)
def _lazy_greedy(bk, wa, wb, wc, order, max_picks):
    """Lazy greedy: repeatedly select the basket with the highest value
    wa*min(x, need_a) + wb*min(y, need_b) + wc*min(z, need_c), ties to the lower index,
    until every need is covered or max_picks baskets are picked.

    The heap is a max-heap of keys value*n + (n-1-index), so a larger key means a larger
    value, then a lower index. The top is re-evaluated; if its value is stale it is updated
    in place, otherwise it is selected. Picks are written to `order`.
    Returns (number of picks, whether every need is covered)."""
    n = bk.shape[0]
    na, nb, nc = _starting_needs(bk)
    keys = np.empty(n, np.int64)
    for i in range(n):
        v = min(bk[i, 0], na) * wa + min(bk[i, 1], nb) * wb + min(bk[i, 2], nc) * wc
        keys[i] = v * n + (n - 1 - i)
    size = n
    for j in range(n // 2 - 1, -1, -1):
        _sift_down(keys, j, size)

    picks = 0
    while (na > 0 or nb > 0 or nc > 0) and picks < max_picks:
        key = keys[0]
        i = n - 1 - key % n
        x, y, z = bk[i, 0], bk[i, 1], bk[i, 2]
        v = min(x, na) * wa + min(y, nb) * wb + min(z, nc) * wc
        if v != key // n:
            keys[0] = v * n + (n - 1 - i)
            _sift_down(keys, 0, size)
            continue
        size -= 1
        keys[0] = keys[size]
        _sift_down(keys, 0, size)
        order[picks] = i
        picks += 1
        na = na - x if na > x else 0
        nb = nb - y if nb > y else 0
        nc = nc - z if nc > z else 0
    return picks, na == 0 and nb == 0 and nc == 0


@njit(cache=True)
def _greedy_remaining(bk, order, max_picks):
    """Greedy weighted by how much of each fruit's target is still unfilled. Each step, every
    unpicked basket's value is recomputed and the highest is picked, ties to the lower index:
        value = sum over fruits of  min(x, need)/start  *  need/start
    i.e. the normalized contribution times the unfilled fraction (20% filled -> x0.8).
    Values are float64: exact integers would need about start**6 and overflow int64.
    Returns (number of picks, whether every need is covered)."""
    n = bk.shape[0]
    na, nb, nc = _starting_needs(bk)
    sa2 = float(max(na, 1)) ** 2
    sb2 = float(max(nb, 1)) ** 2
    sc2 = float(max(nc, 1)) ** 2
    picked = np.zeros(n, np.bool_)
    picks = 0
    while (na > 0 or nb > 0 or nc > 0) and picks < max_picks:
        best, best_v = -1, -1.0
        for i in range(n):
            if not picked[i]:
                v = (min(bk[i, 0], na) * na) / sa2 + (min(bk[i, 1], nb) * nb) / sb2 \
                    + (min(bk[i, 2], nc) * nc) / sc2
                if v > best_v:
                    best, best_v = i, v
        picked[best] = True
        order[picks] = best
        picks += 1
        x, y, z = bk[best, 0], bk[best, 1], bk[best, 2]
        na = na - x if na > x else 0
        nb = nb - y if nb > y else 0
        nc = nc - z if nc > z else 0
    return picks, na == 0 and nb == 0 and nc == 0


@njit(cache=True)
def _gluttony_keys(bk, keys):
    """Fill keys with total fruit * n + (n-1-index): larger total first, ties to the lower index."""
    n = bk.shape[0]
    for i in range(n):
        keys[i] = (bk[i, 0] + bk[i, 1] + bk[i, 2]) * n + (n - 1 - i)


@njit(cache=True)
def _gluttony_ok(bk, totals, hist):
    """Whether the MAX_SELECTED baskets with the most fruit (ties to the lower index) hold half
    of every fruit. Same selection as gluttony(), found by counting basket totals instead of
    sorting: every basket above a threshold total, plus the lowest-index baskets at it.
    hist is scratch space longer than the largest basket total."""
    n = bk.shape[0]
    k = min(MAX_SELECTED, n)
    ta = tb = tc = 0
    top_total = 0
    for i in range(n):
        t = bk[i, 0] + bk[i, 1] + bk[i, 2]
        totals[i] = t
        ta += bk[i, 0]
        tb += bk[i, 1]
        tc += bk[i, 2]
        if t > top_total:
            top_total = t
    for v in range(top_total + 1):
        hist[v] = 0
    for i in range(n):
        hist[totals[i]] += 1
    threshold, above = top_total, 0
    while above + hist[threshold] < k:
        above += hist[threshold]
        threshold -= 1
    at_threshold = k - above  # how many baskets with exactly the threshold total to take
    sa = sb = sc = 0
    for i in range(n):
        t = totals[i]
        if t > threshold or (t == threshold and at_threshold > 0):
            if t == threshold:
                at_threshold -= 1
            sa += bk[i, 0]
            sb += bk[i, 1]
            sc += bk[i, 2]
    return 2 * sa >= ta and 2 * sb >= tb and 2 * sc >= tc


@njit(cache=True)
def _classify_kernel(arr, codes, use_gluttony, use_greedy, use_normalized, use_remaining):
    """For each case, code = index in ALGORITHMS of the first used algorithm that is valid,
    else -1. A greedy is valid exactly when it covers every need within MAX_SELECTED picks."""
    n = arr.shape[1]
    totals = np.empty(n, np.int64)
    hist = np.empty(3 * max(arr.max(), 0) + 1, np.int64)
    order = np.empty(n, np.int64)
    for c in range(arr.shape[0]):
        bk = arr[c]
        codes[c] = -1
        if use_gluttony and _gluttony_ok(bk, totals, hist):
            codes[c] = 0
            continue
        if use_greedy:
            _, done = _lazy_greedy(bk, 1, 1, 1, order, MAX_SELECTED)
            if done:
                codes[c] = 1
                continue
        if use_normalized:
            wa, wb, wc = _normalized_weights(*_starting_needs(bk))
            _, done = _lazy_greedy(bk, wa, wb, wc, order, MAX_SELECTED)
            if done:
                codes[c] = 2
                continue
        if use_remaining:
            _, done = _greedy_remaining(bk, order, MAX_SELECTED)
            if done:
                codes[c] = 3


@njit(parallel=True)  # parallel kernels cannot be cached
def _classify_parallel(arr, codes, use_gluttony, use_greedy, use_normalized, use_remaining):
    """_classify_kernel split into chunks across numba's threads."""
    m = arr.shape[0]
    chunks = 4 * get_num_threads()
    size = (m + chunks - 1) // chunks
    for c in prange(chunks):
        lo = c * size
        hi = min(m, lo + size)
        if lo < hi:
            _classify_kernel(arr[lo:hi], codes[lo:hi], use_gluttony, use_greedy, use_normalized, use_remaining)


def _check_int64_range(arr):
    """Normalized greedy keys are about 3 * need**3 * n; make sure they fit in int64."""
    need = (int(arr.sum(-2).max(initial=0)) + 1) // 2
    if 3 * need ** 3 * arr.shape[-2] >= 2 ** 63:
        raise OverflowError("fruit counts too large for exact int64 greedy_normalized values")


# ---------------------------------------------------------------------------
# Single-case API
# ---------------------------------------------------------------------------

def _array(b):
    bk = np.ascontiguousarray(b.baskets, dtype=np.int64)
    _check_int64_range(bk)
    return bk


def _selection(n, picked, order):
    selection = [False] * n
    for i in picked:
        selection[i] = True
    if order is not None:
        order.extend(picked)
    return selection


def _run_greedy(b, weights, order):
    bk = _array(b)
    out = np.empty(len(bk), np.int64)
    picks, _ = _lazy_greedy(bk, *weights(bk), out, len(bk))
    return _selection(len(bk), out[:picks].tolist(), order)


def greedy(b, order=None):
    """Greedy on raw fruit counts: value = min(x, need_a) + min(y, need_b) + min(z, need_c)."""
    return _run_greedy(b, lambda bk: (1, 1, 1), order)


def greedy_normalized(b, order=None):
    """Greedy with each fruit normalized by its starting need:
    value = min(x, need_a)/start_a + min(y, need_b)/start_b + min(z, need_c)/start_c."""
    return _run_greedy(b, lambda bk: _normalized_weights(*_starting_needs(bk)), order)


def greedy_remaining(b, order=None):
    """Greedy with each fruit normalized by its starting need and weighted by the fraction of
    that need still unfilled: value = sum over fruits of min(x, need)/start * need/start."""
    bk = _array(b)
    out = np.empty(len(bk), np.int64)
    picks, _ = _greedy_remaining(bk, out, len(bk))
    return _selection(len(bk), out[:picks].tolist(), order)


def gluttony(b, order=None):
    """Select the MAX_SELECTED baskets with the most total fruit, ties to the lower index."""
    bk = _array(b)
    keys = np.empty(len(bk), np.int64)
    _gluttony_keys(bk, keys)
    top = np.argsort(-keys)[:MAX_SELECTED]
    return _selection(len(bk), top.tolist(), order)


# Tried in this order by is_valid; classify_batch and classify_batch_torch use the same order.
ALGORITHMS = [
    ("gluttony", gluttony),
    ("greedy", greedy),
    ("greedy_normalized", greedy_normalized),
    ("greedy_remaining", greedy_remaining),
]
ALGO_NAMES = [name for name, _ in ALGORITHMS]


def _use_flags(use):
    """One on/off flag per entry of ALGORITHMS for a list of algorithm names; None means all."""
    use = ALGO_NAMES if use is None else use
    unknown = set(use) - set(ALGO_NAMES)
    if unknown:
        raise ValueError(f"unknown algorithms {sorted(unknown)}; choose from {ALGO_NAMES}")
    return tuple(name in use for name in ALGO_NAMES)


def is_valid(b, use=None):
    """Try each algorithm in `use` (names; None means all), in ALGORITHMS order, and check its
    selection with b.check. Return (True, name) for the first that passes, else
    (False, reasons) listing every failure."""
    flags = _use_flags(use)
    reasons = []
    for (name, algo), on in zip(ALGORITHMS, flags):
        if not on:
            continue
        ok, reason = b.check(algo(b))
        if ok:
            return True, name
        reasons.append(f"{name}: {reason}")
    return False, "; ".join(reasons)


# ---------------------------------------------------------------------------
# Batch API
# ---------------------------------------------------------------------------

def classify_batch(arr, use=None):
    """CPU batch classifier. arr: int array (m, n, 3); use: algorithm names (None means all).
    Returns int64 codes (m,)."""
    flags = _use_flags(use)
    arr = np.ascontiguousarray(arr, dtype=np.int64)
    codes = np.empty(arr.shape[0], np.int64)
    if len(arr):
        _check_int64_range(arr)
        _classify_kernel(arr, codes, *flags)
    return codes


def classify_batch_torch(t, use=None):
    """GPU batch classifier. t: int tensor (m, n, 3) on any torch device; use: algorithm names
    (None means all). Returns int64 codes (m,) on the same device. Gluttony runs on the device;
    the cases it fails are copied to the CPU and run through the greedies with the
    multithreaded numba kernel."""
    import torch

    use_gluttony, *greedy_flags = _use_flags(use)
    m, n, _ = t.shape
    k = min(MAX_SELECTED, n)
    codes = torch.zeros(m, dtype=torch.int64, device=t.device)
    if not m:
        return codes
    if not use_gluttony:
        left = torch.arange(m, device=t.device)
        return _greedies_on_cpu(t, codes, left, greedy_flags)
    if (3 * int(t.max()) + 1) * n >= 2 ** 31:
        raise OverflowError("fruit counts too large for int32 gluttony keys on the GPU")
    rev = torch.arange(n - 1, -1, -1, device=t.device, dtype=torch.int32)

    # Gluttony. Keys (total fruit, ties to the lower index) are unique, so the selection is
    # every basket whose key is at least the k-th largest. Binary search for that key per case
    # (much faster on the GPU than topk or sort).
    keys = t.sum(2, dtype=torch.int32) * n + rev
    top_key = int(keys.max())
    lo = torch.zeros((m, 1), dtype=torch.int32, device=t.device)
    hi = torch.full((m, 1), top_key + 1, dtype=torch.int32, device=t.device)
    for _ in range(top_key.bit_length() + 1):
        mid = (lo + hi) // 2
        enough = (keys >= mid).sum(1, keepdim=True) >= k
        lo = torch.where(enough, mid, lo)
        hi = torch.where(enough, hi, mid)
    chosen = (t * (keys >= lo).unsqueeze(2)).sum(1)
    left = (~(2 * chosen >= t.sum(1)).all(1)).nonzero().squeeze(1)
    return _greedies_on_cpu(t, codes, left, greedy_flags)


def _greedies_on_cpu(t, codes, left, greedy_flags):
    """Classify cases `left` of tensor t with the greedies on the CPU; write into codes."""
    import torch

    if left.numel():
        sub = np.ascontiguousarray(t[left].cpu().numpy(), dtype=np.int64)
        _check_int64_range(sub)
        sub_codes = np.empty(len(sub), np.int64)
        _classify_parallel(sub, sub_codes, False, *greedy_flags)
        codes[left] = torch.from_numpy(sub_codes).to(t.device)
    return codes
