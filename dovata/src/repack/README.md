# `dovata/src/repack/`

## Purpose

repack defines `q4_K_r` and `q6_K_r`, rearrangements of ggml's q4_K and q6_K weight rows that the compiler's NVIDIA kernels read in fewer, aligned loads, and the lossless conversion of one row into either layout and back. dovata repacks a q4_K or q6_K weight as it copies the weight into memory for a CUDA target, and the plan names the layout by the ids `Q4_K_R` and `Q6_K_R`, which are not ggml types, so the compiler knows which rows it reads.

## Files

- `mod.rs`: the type ids; `repacked`, the layout a ggml type becomes or `None`; `rows_of`, a row's bytes before and after; `repack_row`, `q4k_to_r` and `q6k_to_r`, which repack one row; `r_to_q4k` and `r_to_q6k`, the inverses; and `q6k_r_row_bytes` and `q6k_r_parts`, the size of a `q6_K_r` row padded to 16 bytes and where its low nibbles, high bits, scales and factors start. A `q4_K_r` row is the same size as a q4_K row. Its tests repack random rows both ways and check where one value's bits land.

## Build and test

```sh
cargo test -p dovata -p dovata-chat-template -p refback
```

## Who uses it

- `memplan/address.rs`: gives a CUDA plan's q4_K and q6_K weights their repacked layout and row size, unless a view reads the weight or its rows are not a multiple of 256 values.
- `host/server.rs`: repacks those weights row by row as it loads them.
- `cli/host.rs`: `dovata check` repacks each file row the same way to compare it with what dovata loaded.
- `compiler/src/infer/plan.rs`: sizes `q6_K_r` rows with `q6k_r_row_bytes`.
- `compiler/src/codegen/infer/nvidia/`: the kernels that read both layouts, and their tests, which repack test weights with `repack_row` and turn them back with `r_to_q4k` and `r_to_q6k`.
