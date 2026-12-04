# `compiler/src/codegen/sys/`

## Purpose

sys holds the hooks the std library written in Jade, [`src/lib/`](../../lib/README.md), calls through the hidden `__sys` package for what it cannot do in Jade: each hook arrives here as `Op::Sys` and becomes one C library call, one LLVM intrinsic, or one value operation Jade has no spelling for. State tasks share, such as the time-zone lock and the random generator, stays here because library code cannot hold it, and so does every trust check: a hook that brings outside text in taints it, and a hook that runs a command or reads a path refuses tainted text. `SysFn` in `src/mir/mod.rs` is the one place each hook's type is written.

## Dependencies

- `inkwell`: LLVM intrinsics such as `llvm.fptosi.sat` and the float operations.
- The C library: the math library, `clock_gettime`, `nanosleep`, `localtime_r` and `strftime`, `getenv` and `setenv`, `fopen`, `stat` and the directory calls, and `posix_spawn`, pipes and `poll`.
- [`src/mir/`](../../mir/README.md): `SysFn`, the hooks and their types.
- [`../support/`](../support/README.md): building strings and arrays, and the lossy decoder in `bytes.rs`.
- [`../libcache/`](../libcache/README.md): `Cx::state`, for the error-code slot `jade.oserr`, the spin lock and the random generator's state.
- [`../memory/`](../memory/README.md): object offsets.
- [`../tasks/`](../tasks/README.md): `after_fn`, the task behind the `After` hook.

## Files

- `mod.rs`: `sys_op`, which emits every hook and calls into the files below for theirs; the float, int, clock, sleep, time-zone and environment hooks; the error-code slot and the `OsError`, `Strerror`, `Lossy` and `KeysInOrder` hooks; `refuse_tainted` and `refuse_tainted_in`; and `is_one_op`, which says whether a hook is one instruction.
- `fs.rs`: the file-system hooks behind `fs.jde`: reading, which refuses a tainted path and taints what it reads unless the call says `trust`, writing and opening files, `stat`, `unlink`, `rmdir`, `mkdir`, `rename`, `copy_file` and `read_dir`, with each target's `struct stat` and `struct dirent` offsets.
- `process.rs`: the process hooks behind `sh.jde`, `http.jde` and `uhttp.jde`: `shell`, which starts `/bin/sh -c` and refuses a tainted command, `spawn`, which starts curl from `PATH`, the tainted reads `read_all`, `read_chunk` and `drain`, and writing, waiting, readiness, signals and killing a child.
- `random.rs`: v1's `xoshiro256**` generator seeded through splitmix64, under a spin lock, reached through `rand_below` and `rand_seed`.

## Build and test

```sh
cargo test codegen::
./compiler/src/scripts/golden.sh
```

## Who uses it

- `../func/mod.rs`: calls `sys_op` for every `Op::Sys`.
- `../libcache/plan.rs`: asks `is_one_op` whether a hook is one instruction, so the library function around it is copied into its callers rather than cached.
- `../tasks/wait.rs`: `sleep_fn`, for `after`.
- `src/lib/`: every `.jde` package that calls `__sys`.
