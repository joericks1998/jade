# `dovata/src/window/`

## Purpose

window splits one mapped GGUF part file into windows: page-aligned ranges of the file, each no larger than one GPU buffer, with every tensor wholly inside one window. On Apple the program binds each window as a no-copy Metal buffer, whose size `maxBufferLength` limits, and a kernel addresses a tensor as one buffer plus an offset; on the CPU there is no limit, so the planner passes `u64::MAX` and gets one window per file. It is a pure function of offsets and sizes that knows nothing about models or plans, which keeps the planner's job to deciding where things go.

## Dependencies

None outside the standard library.

## Files

- `mod.rs`: `Span`, `Window`, `Error` and `windows`, which packs tensors greedily by file offset, starts each window on a page boundary, keeps it within the limit rounded down to whole pages, and refuses a tensor larger than the limit with `Error::TensorTooLarge`; with tests.

## Build and test

```sh
cargo test -p dovata
cargo clippy -p dovata -p dovata-chat-template -p refback --all-targets
```

## Who uses it

- `memplan/address.rs`: `place_with` calls `windows` for each part file on Apple and CPU targets and makes one `mmap` region per window. CUDA targets copy the weights into memory and have no windows.
