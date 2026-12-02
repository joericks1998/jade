#!/usr/bin/env python3
"""
A/B performance comparison of two `jade` compilers, for CI and by hand.

    python3 bench/compare.py BASE_JADE HEAD_JADE [options]

It measures two things with both compilers on the same machine, in the same
run:

  runtime  Each benchmark in RUNTIME is built once by each compiler, and the two
           binaries are run alternately, A B, B A, A B, ..., so that whatever the
           machine is doing at the time lands on both sides about equally.
  build    Each program in BUILD is built by each compiler, alternately, and
           the `jade build` is timed. The first build per side is untimed: it
           fills that compiler's std library cache, so the timed builds are the
           warm ones a programmer sees on every edit. The "cold" rows instead
           start each build from an empty cache, which is the time the std
           library's own code generation takes.

Each compiler gets its own HOME, so their caches never mix: two compilers of
the same version would otherwise share ~/.jade/lib and link each other's
objects.

A row is a regression only when all three hold:

  - the head's median is more than --threshold slower than the base's,
  - the difference is more than the row's noise floor in absolute time, and
  - a bootstrap 95% interval for the ratio of medians lies wholly above 1.

A row that trips is measured again from scratch with twice the runs, and the
job fails only if the rerun's median is again past the threshold and the
floor, and the interval over both measurements together lies above 1. Pooling
the samples for the interval means a real slowdown on a noisy machine is not
let off for a wide interval, while the rerun's own median means one burst in
the first measurement cannot carry it. Shared CI machines have
bursts of noise that a single measurement cannot tell from a real change;
asking for the result twice costs little, because it only happens on a row
that already looks bad.

The table always prints, and is appended to $GITHUB_STEP_SUMMARY when that is
set. Exit status: 0 no regression, 1 a confirmed regression, 2 an error, such
as a benchmark that fails to build or prints different output under the two
compilers.

Uses only the Python standard library.
"""

import argparse
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Runtime benchmarks: each runs for a few hundred milliseconds, long enough that
# process startup is a small part of it. heavy.jde and sort.jde finish in about
# a millisecond and would only measure startup, so they are not here.
RUNTIME = [
    "bench/extreme.jde",      # calls and integer arithmetic
    "bench/alloc_heavy.jde",  # dicts, arrays and strings made and freed
    "bench/strings.jde",      # string building, split, join, push
    "bench/objects.jde",      # class instances, fields and methods
]

# Build-time programs: the examples that take longest to build, warm, apart
# from those that need the network, a model or cargo, so a build is the
# compiler's work alone. A program that uses dovata::promptkit is left out on
# purpose: its build depends on what the machine has installed.
BUILD = [
    "examples/uhttp/local/local.jde",
    "examples/dicts/to_dict/to_dict.jde",
    "examples/fs/edges/edges.jde",
    "examples/sh/spawn/spawn.jde",
    "examples/strings/edge_cases/edge_cases.jde",
]

# Programs built from an empty std library cache each time.
COLD_BUILD = [
    "examples/uhttp/local/local.jde",
]


# ── Measuring ────────────────────────────────────────────────────────────────


class Child:
    @staticmethod
    def run(cmd, env, cwd):
        """Runs `cmd`, returning (wall seconds, cpu seconds, stdout bytes).

        CPU time is the child's user plus system time, from wait4. For a
        single-threaded benchmark it is the work done, and it does not grow
        when the machine preempts the process, so it is steadier than wall
        time on a shared runner. For `jade build`, which compiles on several
        threads, wall time is the one a programmer waits for.

        Output goes to unnamed files rather than pipes: wait4 must reap the
        child itself, so nothing may be left for a pipe to block on.
        """
        with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
            t0 = time.perf_counter()
            p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=fo, stderr=fe)
            _, status, ru = os.wait4(p.pid, 0)
            wall = time.perf_counter() - t0
            p.returncode = os.waitstatus_to_exitcode(status)
            fo.seek(0)
            fe.seek(0)
            out, err = fo.read(), fe.read()
        if p.returncode != 0:
            raise RuntimeError(
                f"{' '.join(map(str, cmd))} exited {p.returncode}:\n"
                f"{err.decode(errors='replace')}"
            )
        return wall, ru.ru_utime + ru.ru_stime, out


class Side:
    """One compiler, with its own HOME so its caches are its own."""

    def __init__(self, name, jade, work):
        self.name = name
        self.jade = str(Path(jade).resolve())
        self.dir = work / name
        self.home = self.dir / "home"
        self.home.mkdir(parents=True)
        self.env = dict(os.environ, HOME=str(self.home))

    def build(self, src, out, home=None):
        env = self.env if home is None else dict(self.env, HOME=str(home))
        return Child.run([self.jade, "build", str(ROOT / src), "-o", str(out)], env, ROOT)


def interleave(n, a, b):
    """Calls a() and b() n times each, alternating which goes first, and
    returns their samples as two lists of (wall, cpu)."""
    sa, sb = [], []
    for i in range(n):
        if i % 2 == 0:
            sa.append(a())
            sb.append(b())
        else:
            sb.append(b())
            sa.append(a())
    return sa, sb


# ── Statistics ───────────────────────────────────────────────────────────────


def bootstrap_ratio(a, b, iters=2000, seed=1):
    """A 95% percentile-bootstrap interval for median(b) / median(a)."""
    rng = random.Random(seed)
    ratios = []
    for _ in range(iters):
        ra = statistics.median(rng.choices(a, k=len(a)))
        rb = statistics.median(rng.choices(b, k=len(b)))
        ratios.append(rb / ra)
    ratios.sort()
    return ratios[int(0.025 * iters)], ratios[int(0.975 * iters) - 1]


def spread(xs):
    """Interquartile range over the median, a robust relative spread."""
    q = statistics.quantiles(xs, n=4)
    return (q[2] - q[0]) / statistics.median(xs)


def judge(a, b, threshold, floor):
    ma, mb = statistics.median(a), statistics.median(b)
    lo, hi = bootstrap_ratio(a, b)
    ratio = mb / ma
    delta = mb - ma
    if ratio > 1 + threshold and delta > floor and lo > 1:
        verdict = "slower"
    elif ratio < 1 / (1 + threshold) and -delta > floor and hi < 1:
        verdict = "faster"
    else:
        verdict = "same"
    return dict(
        base=ma, head=mb, ratio=ratio, lo=lo, hi=hi, verdict=verdict,
        spread_base=spread(a), spread_head=spread(b),
    )


# ── Benchmarks ───────────────────────────────────────────────────────────────


class Row:
    def __init__(self, kind, name, metric, floor, measure):
        self.kind = kind
        self.name = name
        self.metric = metric  # 0 wall, 1 cpu
        self.floor = floor
        self.measure = measure  # (runs) -> (samples a, samples b)
        self.result = None
        self.confirmed = None

    def run(self, runs):
        sa, sb = self.measure(runs)
        return [s[self.metric] for s in sa], [s[self.metric] for s in sb]


def runtime_row(base, head, src, floor):
    stem = Path(src).stem
    bins = []
    outs = []
    for side in (base, head):
        exe = side.dir / f"run-{stem}"
        side.build(src, exe)
        bins.append(exe)
        # One untimed run per side, which also checks both print the same.
        outs.append(Child.run([str(exe)], side.env, side.dir)[2])
    if outs[0] != outs[1]:
        raise RuntimeError(f"{src} prints different output under the two compilers")

    def measure(runs):
        return interleave(
            runs,
            lambda: Child.run([str(bins[0])], base.env, base.dir),
            lambda: Child.run([str(bins[1])], head.env, head.dir),
        )

    return Row("runtime", src, 1, floor, measure)


def build_row(base, head, src, floor):
    stem = Path(src).stem
    for side in (base, head):
        side.build(src, side.dir / f"build-{stem}")  # warms the cache, untimed

    def measure(runs):
        return interleave(
            runs,
            lambda: base.build(src, base.dir / f"build-{stem}"),
            lambda: head.build(src, head.dir / f"build-{stem}"),
        )

    return Row("build", src, 0, floor, measure)


def cold_build_row(base, head, src, floor):
    stem = Path(src).stem

    def once(side):
        home = Path(tempfile.mkdtemp(dir=side.dir, prefix="cold-"))
        try:
            return side.build(src, side.dir / f"cold-{stem}", home=home)
        finally:
            shutil.rmtree(home, ignore_errors=True)

    def measure(runs):
        return interleave(runs, lambda: once(base), lambda: once(head))

    return Row("cold build", src, 0, floor, measure)


# ── Reporting ────────────────────────────────────────────────────────────────


def fmt_time(s):
    return f"{s * 1000:.0f} ms" if s >= 0.1 else f"{s * 1000:.1f} ms"


def table(rows, args):
    lines = [
        "| kind | program | base | head | change | 95% interval | spread base / head | verdict |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        r = row.result
        verdict = r["verdict"]
        if row.confirmed is not None:
            c = row.confirmed
            again = (
                f"rerun {(c['rerun']['ratio'] - 1) * 100:+.1f}%, both runs' interval "
                f"{(c['pooled']['lo'] - 1) * 100:+.1f}% .. {(c['pooled']['hi'] - 1) * 100:+.1f}%"
            )
            if c["slower"]:
                verdict = f"**SLOWER**, confirmed ({again})"
            else:
                verdict = f"slower once, not confirmed ({again})"
        metric = "cpu" if row.metric == 1 else "wall"
        lines.append(
            f"| {row.kind} ({metric}) | `{row.name}` | {fmt_time(r['base'])} | {fmt_time(r['head'])} "
            f"| {(r['ratio'] - 1) * 100:+.1f}% | {(r['lo'] - 1) * 100:+.1f}% .. {(r['hi'] - 1) * 100:+.1f}% "
            f"| {r['spread_base'] * 100:.1f}% / {r['spread_head'] * 100:.1f}% | {verdict} |"
        )
    notes = (
        f"\nMedians of {args.runs} interleaved runs per side. A row fails only when the head is more "
        f"than {args.threshold * 100:.0f}% slower, by more than {args.floor_ms:.0f} ms "
        f"({args.build_floor_ms:.0f} ms for builds), with the whole 95% interval above zero, "
        f"and then again on a rerun with {args.runs * 2} runs. Spread is the interquartile range "
        f"over the median: the run-to-run noise on this machine."
    )
    return "\n".join(lines) + "\n" + notes + "\n"


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="the base branch's jade binary (A)")
    ap.add_argument("head", help="the change's jade binary (B)")
    ap.add_argument("--runs", type=int, default=15, help="interleaved runs per side (default 15)")
    ap.add_argument("--threshold", type=float, default=0.15,
                    help="relative slowdown that counts, as a fraction (default 0.15)")
    ap.add_argument("--floor-ms", type=float, default=20,
                    help="smallest absolute runtime slowdown that counts (default 20 ms)")
    ap.add_argument("--build-floor-ms", type=float, default=50,
                    help="smallest absolute build slowdown that counts (default 50 ms)")
    ap.add_argument("--only", choices=["runtime", "build"], help="measure only one kind")
    ap.add_argument("--no-cold", action="store_true", help="skip the cold-cache build rows")
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    args = ap.parse_args()

    if args.runs < 5:
        ap.error("--runs must be at least 5 for the medians and intervals to mean anything")

    work = Path(tempfile.mkdtemp(prefix="jade-compare-"))
    try:
        base = Side("base", args.base, work)
        head = Side("head", args.head, work)
        floor = args.floor_ms / 1000
        bfloor = args.build_floor_ms / 1000

        rows = []
        try:
            if args.only in (None, "runtime"):
                for src in RUNTIME:
                    rows.append(runtime_row(base, head, src, floor))
            if args.only in (None, "build"):
                for src in BUILD:
                    rows.append(build_row(base, head, src, bfloor))
                if not args.no_cold:
                    for src in COLD_BUILD:
                        rows.append(cold_build_row(base, head, src, bfloor))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

        failed = False
        for row in rows:
            print(f"measuring {row.kind}: {row.name} ...", file=sys.stderr, flush=True)
            a, b = row.run(args.runs)
            row.result = judge(a, b, args.threshold, row.floor)
            if row.result["verdict"] == "slower":
                # The rerun's own median must be past the threshold and the
                # floor, so one bad burst in the first measurement cannot carry
                # it; the interval is taken over both measurements together,
                # which is more data than either, so a real slowdown under
                # noisy conditions is not let off for a wide interval.
                print("  looks slower; measuring again", file=sys.stderr, flush=True)
                a2, b2 = row.run(args.runs * 2)
                rerun = judge(a2, b2, args.threshold, row.floor)
                pooled = judge(a + a2, b + b2, args.threshold, row.floor)
                ok = (
                    pooled["verdict"] == "slower"
                    and rerun["ratio"] > 1 + args.threshold
                    and rerun["head"] - rerun["base"] > row.floor
                )
                row.confirmed = dict(rerun=rerun, pooled=pooled, slower=ok)
                failed |= ok

        out = table(rows, args)
        print(out)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a") as f:
                f.write("## Performance: base vs head\n\n" + out)
                if failed:
                    f.write("\n**A confirmed regression fails this job.**\n")
        return 1 if failed else 0
    finally:
        if args.keep:
            print(f"scratch kept in {work}", file=sys.stderr)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
