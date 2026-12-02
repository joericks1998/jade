# `bench/`: performance measurement

## What this subtree is

These are benchmark programs, most written twice, once in Jade and once in Python, plus the harnesses that time them, a file of results, and `compare.py`, which CI runs to compare a change's compiler against the base branch's.

Comparing against CPython is the point of the paired programs. Jade's compiled backend, and until v1.4.8 its VM, are interesting on their own, but "is this fast" only means something next to a language people already have a feel for.

## Why it exists

Performance work here has been driven by measurement rather than guesswork. The allocation profiling was the clearest case. In v1, the `alloc-profile` Cargo feature swapped the `jade` binary's global allocator for one that recorded a size-class histogram. The numbers showed that collection churn dominated allocation-heavy code, and that finding produced both the segregated free-list pool in v1's runtime and its escape analysis. `alloc_heavy.jde` is the workload that exercised it.

Phase 6 of `design/v2-static-values.md` removed all of that: the runtime, the pool, the escape analysis, and the profiler. A v2 binary allocates through the C library's `malloc` and frees by reference count, with the retain and release code emitted per program by `src/codegen/memory/rc.rs`. `alloc_heavy.jde` is still a fair test of allocation-heavy code; there is just no profiler built into `jade` to read it with.

## What each file does

*Workloads*, each with a Jade version and a Python version so the two compare directly:

- `heavy.jde` and `heavy.py` are a general mixed workload.
- `extreme.jde` and `extreme.py` are long-running and dominated by computation. This is the one where mean timings mean something, rather than being swamped by startup.
- `sort.jde` and `sort.py` cover sorting.
- `alloc_heavy.jde` covers allocation churn. It was the workload for v1's allocator work. Since 2.0 a dict holds one kind of value, so the mixed record it once built is three dicts, of ints, strings and arrays, and the loop runs 2,000,000 times rather than 100,000 so that a native binary takes long enough to time.
- `strings.jde` covers building, joining and splitting strings and growing arrays, and `objects.jde` covers class instances, fields and methods. They have no Python twin: they exist so that `compare.py` reaches the support code the recursion workloads never call.
- `recursion.py` is the Python side of a recursion workload.

*Harnesses:*

- `bench.py` does quick runs. It times `jade <file>`, which is shorthand for `jade run <file>`, against CPython.
- `bench_full.py` runs the full suite in three columns: `jade run`, which it still labels the bytecode VM, a binary compiled ahead of time with `jade build`, and CPython. It produces the table in `RESULTS.md`.

Since v2, `jade run` builds the program before running it, so every `jade run` timing in both harnesses now includes a compile and link step.

- `compare.py` takes two `jade` binaries, a base and a head, and compares them on the same machine in one run. See the next section.

*`RESULTS.md`* holds the recorded runs, newest first, each under its own dated header naming the platform and versions that produced it. There are two runs in it: a 1.1.33 run on an M4, which is the first measurement of the current in-process build path, and the original 1.0.9 snapshot.

The 1.0.9 "Jade LLVM" column predates native compilation moving out to a build daemon and back again. Treat it as history rather than a baseline, and do not read a difference against it as a regression.

The 1.1.33 run is where the allocation work shows up. On sort, the VM went from 9.93 times slower than Python to 1.09 times faster, which is roughly a 13-fold speedup, while every other VM timing held steady. That is v1's pool allocator and escape analysis landing exactly where `alloc_heavy.jde` predicted they would. Both runs measured v1's runtime, so neither says anything about a v2 binary.

## The performance check in CI

A benchmark result only means something next to another one taken on the same machine at the same time. A shared CI runner can be markedly slower one hour than the next, so a stored baseline would flag noise as a regression and miss a real one. The `perf` job therefore builds two compilers on one runner, the pull request's and its merge base's, and runs `compare.py` on them. Nothing is stored between runs; the base compiler's build is cached only to save the time it takes.

`compare.py` measures two things. The first is how fast the compiled programs run: each runtime workload (`extreme`, `alloc_heavy`, `strings` and `objects`) is built by both compilers, the two binaries must print the same thing, and then they run alternately, A then B, then B then A, so that a burst of load on the machine lands on both sides. It times their CPU time, user plus system, rather than wall time, because a single-threaded program's CPU time does not grow when the runner preempts it. `heavy` and `sort` are not in it, because they finish in a millisecond and would measure only process startup.

The second is how long `jade build` takes, in wall time, on the slowest-building examples that need no network, model or cargo. Each compiler gets its own `HOME`: two compilers of the same version would otherwise share `~/.jade/lib` and link each other's std library objects. Most rows build with a warm cache, as a programmer does on every edit, and one row builds from an empty cache each time, which times the std library's own code generation.

A row fails only when the head is more than 15% slower by its median, the difference is more than a floor of 20 ms for runtime or 50 ms for builds, and a bootstrap 95% interval for the ratio lies wholly above one. A row that fails is measured again from scratch with twice the runs, and the job fails only if the rerun's median is again past both limits and the interval over both measurements together still lies above one. Run against itself on a quiet machine, the compiler's medians differ by about 3% at most; on a machine loaded to every core by other work, by up to 10%. So 15% sits above the worst noise seen while still catching a change anyone would notice. The floors stop a few milliseconds of jitter on a short row from counting, whatever the percentage. Every run prints the table, and writes it to the job summary in CI, so a smaller slowdown is visible without failing anything.

To run it by hand, build the base compiler in its own worktree and target directory, and compare:

```sh
git worktree add /tmp/jade-base origin/main
(cd /tmp/jade-base && cargo build --release -p jade --target-dir /tmp/jade-base-target)
cargo build --release -p jade
python3 bench/compare.py /tmp/jade-base-target/release/jade target/release/jade
```

Passing the same binary twice measures the machine's own noise.

## Who uses it

*Depends on:* a built `jade` binary and `python3`.

*Used by:* the `perf` job, on pull requests only, which runs `compare.py`. The other harnesses are run by hand during performance work, and CI does not run them.

## Gotchas

For short suites, the `min` column is the honest one, because process startup and dynamic linking dominate the timing. Only on `extreme` does computation dominate enough for `mean` to be reliable.

`compare.py` says nothing about Python and nothing about absolute speed. Its numbers are a ratio between two compilers on one machine; do not copy them into `RESULTS.md`.

The native column measures a binary that was compiled beforehand. It does not include compilation time, and for a fair comparison it usually should not. Say which you mean when you quote a number.

Re-running the suite means adding a fresh dated header to `RESULTS.md`, naming the platform and version. Never edit numbers in place under an old header.

## Running them

```sh
cargo build --release
python3 bench/bench_full.py
```
