"""Selection algorithms for the fruit basket problem.

Each algorithm takes a case `b` (anything with .baskets and .total_a/.total_b/.total_c,
e.g. fruit_basket_gen_tests.Baskets) and returns a selection: a list of bools, one per basket.
If `order` is a list, the selected basket indices are appended to it in pick order.
"""
import heapq

MAX_SELECTED = 51


def _lazy_greedy(b, wa, wb, wc, order):
    """Lazy greedy: repeatedly select the basket with the highest value
    wa*min(x, need_a) + wb*min(y, need_b) + wc*min(z, need_c), ties to the lower index,
    until every need (half of each total, rounded up) is covered."""
    baskets = b.baskets
    na, nb, nc = (b.total_a + 1) // 2, (b.total_b + 1) // 2, (b.total_c + 1) // 2

    def value(x, y, z):
        return ((x if x < na else na) * wa + (y if y < nb else nb) * wb
                + (z if z < nc else nc) * wc)

    heap = [(-value(*bk), i) for i, bk in enumerate(baskets)]
    heapq.heapify(heap)
    selection = [False] * len(baskets)
    while na or nb or nc:
        neg_v, i = heap[0]
        x, y, z = baskets[i]
        v = value(x, y, z)
        if v != -neg_v:
            heapq.heapreplace(heap, (-v, i))
            continue
        heapq.heappop(heap)
        selection[i] = True
        if order is not None:
            order.append(i)
        na = na - x if na > x else 0
        nb = nb - y if nb > y else 0
        nc = nc - z if nc > z else 0
    return selection


def greedy(b, order=None):
    """Greedy on raw fruit counts: value = min(x, need_a) + min(y, need_b) + min(z, need_c)."""
    return _lazy_greedy(b, 1, 1, 1, order)


def greedy_normalized(b, order=None):
    """Greedy with each fruit normalized by its starting need:
    value = min(x, need_a)/start_a + min(y, need_b)/start_b + min(z, need_c)/start_c.

    Values are scaled by start_a*start_b*start_c so they stay exact integers. A starting
    need of 0 always contributes 0, so its divisor is replaced by 1."""
    da, db, dc = ((b.total_a + 1) // 2 or 1, (b.total_b + 1) // 2 or 1, (b.total_c + 1) // 2 or 1)
    return _lazy_greedy(b, db * dc, da * dc, da * db, order)


def gluttony(b, order=None):
    """Select the MAX_SELECTED baskets with the most total fruit, ties to the lower index."""
    totals = [x + y + z for x, y, z in b.baskets]
    top = sorted(range(len(totals)), key=totals.__getitem__, reverse=True)[:MAX_SELECTED]
    selection = [False] * len(totals)
    for i in top:
        selection[i] = True
    if order is not None:
        order.extend(top)
    return selection


# Tried in this order by is_valid: cheapest first.
ALGORITHMS = [
    ("gluttony", gluttony),
    ("greedy", greedy),
    ("greedy_normalized", greedy_normalized),
]


def is_valid(b):
    """Try each algorithm in ALGORITHMS order and check its selection with b.check.
    Return (True, name) for the first that passes, else (False, reasons) listing every failure."""
    reasons = []
    for name, algo in ALGORITHMS:
        ok, reason = b.check(algo(b))
        if ok:
            return True, name
        reasons.append(f"{name}: {reason}")
    return False, "; ".join(reasons)
