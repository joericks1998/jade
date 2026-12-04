# `dovata/src/arena/`

## Purpose

arena packs the short-lived tensors of one forward step into one shared memory region, giving the same bytes to tensors that are never alive at the same time, so scratch memory stays near the size of the few largest tensors alive at once. It is a pure function of sizes, alignments and lifetimes that knows nothing about models or targets; the planner in `memplan/` decides which tensors are short-lived and what their lifetimes are. It places the largest tensor first, each at the lowest aligned offset that overlaps no tensor alive with it, and breaks ties by first use and then by name, so the same tensors always get the same offsets that the compiler bakes into a program.

## Files

- `mod.rs`: `Request`, a tensor's size, alignment and first and last op; `Placement`, each tensor's offset and the region's size; `assign`, which packs; and `check`, which confirms every offset is aligned and no two live tensors share a byte. Its tests cover shared offsets, overlapping lifetimes, gaps, alignment, input order and a caught overlap.

## Build and test

```sh
cargo test -p dovata                                # from the repo root
cargo test -p dovata --lib --no-default-features    # with every capability compiled out
```

## Who uses it

- `memplan/address.rs`: `place_with` runs `assign` and `check` on every per-step tensor of a plan and makes one region from the result; `cuda_state_bytes` uses `assign` to size the scratch a model needs in VRAM.
