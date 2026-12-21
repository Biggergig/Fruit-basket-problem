# Fruit basket problem

The user is working on a math problem: given 100 baskets, each holding non-negative integer
counts of fruits A, B and C, can you always choose 51 baskets that together hold at least
half of every fruit? This repo is tooling for exploring it: random case generation, selection
algorithms, a search for cases where the algorithms fail, and a visualizer.

## How to work with the user

- **Implement exactly what is asked, nothing more.** No extra features, no unrequested
  assumptions. When a choice is genuinely ambiguous (e.g. a design decision that changes
  behaviour), ask before implementing; when the user says "ask questions first", do.
- **Never help solve the math problem.** No hints, proofs, counterexample ideas, or
  interpretations of what search results imply about the problem. Report tool output
  factually (counts, rates, which algorithm passed) without drawing conclusions about the
  problem itself.
- Keep messages short and conversational unless the user asks for detail.
- Keep code clean and brief.
- The user edits files while you work (settings, the GENERATORS list, the notes file) and
  other Claude sessions may work in this repo at the same time. Treat on-disk changes as
  intentional; don't revert them. `fruit_basket_notes.md` is the user's own; don't edit it.

## Files

- `algorithms.py`: the single source of every selection algorithm. Everything else imports
  from here; never re-implement an algorithm in another file.
  - Single-case API: `gluttony(b, order=None)`, `greedy(...)`, `greedy_normalized(...)`, etc.
    Each takes an object with `.baskets` and returns a list of bools; if `order` is a list,
    pick order is appended to it (the visualizer uses this).
  - `ALGORITHMS` / `ALGO_NAMES`: the order algorithms are tried in.
    `is_valid(b, use=None)` tries the `use` subset in that order.
  - Batch API: `classify_batch(arr, use)` (numba, CPU) and `classify_batch_torch(t, use)`
    (gluttony on the GPU, greedies on CPU threads). Both return per-case codes: the index in
    `ALGORITHMS` of the first passing algorithm, or -1.
  - Adding an algorithm means updating the single-case function, `ALGORITHMS`, the
    `use_*` flags in `_classify_kernel` / `_classify_parallel`, and both batch classifiers.
- `fruit_basket_gen_tests.py`: `Baskets` (data + `check`), generators, the parallel search,
  and shrinking of failing cases. Settings are constants at the top and can all be
  overridden on the command line (`--help`); CPU worker processes re-apply overrides.
- `visualize_greedy.py "<case>" NAME`: writes `fruit_basket_cases/case_NAME.html`, an
  interactive replay with a timeline, manual mode and a copy-case button. Its JavaScript has
  its own copy of the value formula for live manual-mode values (the browser cannot call the
  Python); keep it in sync with `algorithms.py` if a formula changes.
- `sweep_batches.py`: measures steady-state throughput over BATCH / CPU_FRACTION / GPU_BATCH.

## Running things

- The search runs forever until it finds a failure. **Always pass `--limit N`** (or wrap the
  command with `perl -e 'alarm 120; exec @ARGV' ...`) when running it yourself.
- `python3 fruit_basket_gen_tests.py --limit 1000000 --backend gpu --generators extremes --algos greedy_normalized`
- Throughput depends on the generator and algorithm mix; benchmark with the mix in use.

## Verifying changes

There is no test suite; verify with ad-hoc scripts and report what was checked.
- Compare algorithm changes against a simple reference implementation (e.g. recompute every
  value each step; exact fractions) on thousands of cases from every generator, checking
  selections and pick order.
- CPU and GPU classifiers must agree with each other and with `is_valid` for every subset of
  algorithms.
- To exercise the "every algorithm fails" path, copy the code to a temp dir with
  `MAX_SELECTED` lowered (e.g. 45) and run the search end to end on both backends with a
  small `--shrink-attempts`.
- Check HTML changes in Chrome (no console errors, screenshot).

## Implementation notes

- numba treats module globals such as `MAX_SELECTED` as compile-time constants; changing them
  at runtime does not affect compiled kernels (editing the file does, via cache invalidation).
- Kernels are cached in `__pycache__` (`cache=True`); the `parallel=True` kernel cannot be
  cached and recompiles each run. numba uses the `workqueue` threading layer because its
  OpenMP layer clashes with torch's.
- Values are exact integers (normalized weights scaled by products of needs); overflow guards
  raise if counts get too large for int64 (CPU) or int32 keys (GPU).
- On the GPU each batch splits cases evenly among generators: changing tensor shapes every
  batch makes MPS about 5x slower.
- Generators only use the `NumpyRNG` / `TorchRNG` methods, so one definition runs on both
  backends. Generator params are dicts of per-case arrays, extracted only for failing cases.

## Git

- After finishing and verifying each task, commit your changes with a clear message. Commit
  only the files you changed (check `git status` first; other sessions or the user may have
  uncommitted work). The repo-local author email is `ansdash2@gmail.com`.
- The sandbox cannot reach GitHub. For pushes, give the user the command to run, e.g.
  `git push origin main` (remote: https://github.com/Biggergig/Fruit-basket-problem.git).
