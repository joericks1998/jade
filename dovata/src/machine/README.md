# `dovata/src/machine/`

## Purpose

machine reads the machine dovata runs on: `current()` returns its memory, page size, processor, system version, Metal limits and NVIDIA GPUs as a `Machine`, and `usage(process)` returns how that memory is used right now, with swap, pressure and one program's resident memory, as a `Usage`. The planner never reads hardware, since the Jade compiler may build for another machine, so `Machine::target` is the bridge that describes the current machine as a `target::Target` when the build machine is the one the program runs on. It runs each system's own tools and parses their output, with no `unsafe` code; the parsers build and test on any machine, and with the `machine` cargo feature off `current()` and `usage()` return `MachineError::NotBuilt`.

## Dependencies

- `objc2-metal`, on macOS with the `machine` feature: reads Metal's `recommendedMaxWorkingSetSize` and `maxBufferLength`, which no command-line tool reports.
- On macOS, the tools at their full paths: `/usr/sbin/sysctl`, `/usr/bin/sw_vers`, `/usr/bin/vm_stat`, `/usr/bin/memory_pressure` and `/bin/ps`.
- On Linux, `/proc/meminfo`, `/proc/cpuinfo`, `/proc/pressure/memory` and `/proc/<pid>`, and `getconf` and `uname` from `PATH`.
- `nvidia-smi`, when it is on `PATH`: each NVIDIA GPU's memory, load, temperature and clocks. Without it there are no NVIDIA GPUs; when it is there but fails, that is an error.
- `target/`: `Machine::target` returns a `Target`.

## Files

- `mod.rs`: the types `Machine`, `MetalLimits`, `Gpu`, `Usage`, `MemoryUse`, `Pressure`, `ProcessUse` and `MachineError`, and the pure parsers, one per tool; with tests.
- `probe.rs`: built only with the `machine` feature; runs the tools, reads `/proc`, and passes the output to the parsers.
- `metal.rs`: built only on macOS with the `machine` feature; reads Metal's limits.
- `testdata/`: the tool output the parser tests read: `macos-vm_stat.txt`, `macos-swapusage.txt`, `macos-memory_pressure.txt` and `macos-ps.txt` from macOS, `linux-meminfo.txt` and `linux-pressure-memory.txt` from Linux, and `nvidia-smi.csv`. The Linux and `nvidia-smi` files are written by hand in the tools' formats.

## Build and test

```sh
cargo test -p dovata --lib machine                          # the parsers, and on macOS or Linux two tests that read this machine
cargo test -p dovata --lib --no-default-features machine    # current() and usage() return NotBuilt
cargo run --locked -p dovata --bin dovata -- machine info
cargo run --locked -p dovata --bin dovata -- machine target
```

## Who uses it

- `cli/machine.rs`: the `dovata machine` commands print the machine, its use and its `Target`.
- `cli/plan.rs`: `dovata plan` reads this machine when no target or memory is given.
- `host/server.rs`: plans each model the process adds for this machine.
- `refback/`: its dev command plans a model for this machine's limits.
- `.github/workflows/dovata-ci.yml`: runs `dovata machine info` and `machine target` on each runner, which must answer even with no GPU.
