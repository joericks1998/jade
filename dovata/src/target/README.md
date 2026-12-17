# `dovata/src/target/`

## Purpose

target describes the machine a plan is for, as `Target`: Apple Silicon with its memory budget, largest GPU buffer and page size, CPU only with its RAM and page size, or one NVIDIA GPU with its VRAM and the host memory offloaded experts and the KV cache may go in. The planner never reads hardware, because the Jade compiler may build on one machine for another, so the machine is an input that its callers describe. It sits outside `memplan/` and `machine/` because the planner, the machine probe, the command line and refback all share it, and the planner needs it in builds where the `machine` feature is off.

## Dependencies

- `serde`: `Target`, `ExecSite` and `RegionKind` are written into every plan as JSON.

## Files

- `mod.rs`: `Target` and its builders `apple`, `cpu` and `cuda`; `Target::site`, which gives the `ExecSite` the program runs the ops on; `PROGRAM_VRAM`, the VRAM left free for each program that runs a model; and `RegionKind`, the kinds of memory a plan's regions can be, whose `alloc_align` is 256 bytes for `vram` and `unified`, 64 for `host` and 1 for `mmap`.

## Build and test

```sh
cargo test -p dovata
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets
```

## Who uses it

- `memplan/`: plans for a `Target` and records it in the plan.
- `machine/`: `Machine::target` builds one for the current machine.
- `host/`: plans each model it adds for this machine's `Target`, and sets up each region by its `RegionKind`.
- `cli/`: prints and parses targets for `dovata machine target` and `dovata plan`.
- `refback/`: sets up each region of a plan by its `RegionKind`.
- `compiler/src/infer/plan.rs`: reads a plan's region kinds to find experts held in host memory.
