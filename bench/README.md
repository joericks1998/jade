# `bench/`

## Purpose

bench times `jade` in two ways: harnesses that run the same workload in Jade and in CPython, so a speed means something next to a language people know, and `compare.py`, which builds and runs the same programs with two `jade` binaries on one machine to catch a change that makes the compiler or its programs slower. CI runs `compare.py` on every pull request against the merge base's compiler, and the CPython harnesses are run by hand during performance work.

## Dependencies

- A release build of `jade`: the CPython harnesses run `target/release/jade`, and `compare.py` takes the paths of two `jade` binaries.
- `python3`: every harness, with the standard library only.
- `examples/`: `bench.py` and `bench_full.py` run `examples/functions/recursion/recursion.jde`, and `compare.py` times `jade build` on five slow-building examples.

## Files

- `heavy.jde`, `heavy.py`: a mixed workload of recursive calls, `fib(28)`, `factorial(15)` and `sum_to(500)`.
- `extreme.jde`, `extreme.py`: a long, computation-bound workload, the one suite where mean timings are not swamped by process startup.
- `sort.jde`, `sort.py`: sorting.
- `recursion.py`: the Python twin of `examples/functions/recursion/recursion.jde`.
- `alloc_heavy.jde`: dicts, arrays and strings made and freed in a loop, for `compare.py`.
- `strings.jde`, `objects.jde`: string building and class instances, fields and methods, for `compare.py`, so it reaches support code the recursion workloads never call.
- `bench.py`: quick runs of the light and heavy recursion suites, `jade <file>` against CPython.
- `bench_full.py`: the full suite in three columns, `jade run`, a binary built with `jade build`, and CPython, which produces the tables in `RESULTS.md`.
- `RESULTS.md`: recorded runs, newest first, each under a dated header naming the platform and versions; add a new header for a new run and never edit old numbers.
- `compare.py`: compares a base and a head `jade` on runtime (CPU time of the built `extreme`, `alloc_heavy`, `strings` and `objects` binaries, run alternately) and on `jade build` wall time, each compiler with its own `HOME`. A row fails only when the head is more than 15% slower by median, past a floor of 20 ms for runtime or 50 ms for builds, with a bootstrap 95% interval above one, and again on a rerun.

## Build and test

```sh
cargo build --release
python3 bench/bench_full.py

# compare.py by hand: build the base compiler in its own worktree and target directory
git worktree add /tmp/jade-base origin/main
(cd /tmp/jade-base && cargo build --release -p jade --target-dir /tmp/jade-base-target)
cargo build --release -p jade
python3 bench/compare.py /tmp/jade-base-target/release/jade target/release/jade
```

## Who uses it

- The `perf` job in `.github/workflows/ci.yml`: on pull requests only, runs `compare.py` with the merge base's compiler and the pull request's, and fails on a slowdown.
