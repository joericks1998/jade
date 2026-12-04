# `examples/random/`

## Purpose

The fixture for `std::random`, which pins every value a seeded program draws, since programs rely on a seed giving the same values every time. Since 2.0.8 ranges, `float`, `choice` and `shuffle` are written in Jade, while the generator, `xoshiro256**` seeded through `splitmix64`, stays behind two hooks under a lock, since tasks share it; the `.expected` was recorded from the Rust version before the move.

## Dependencies

- `jade`: checks, builds and runs the fixture.
- `compiler/src/lib/random.jde` and `compiler/src/codegen/sys/random.rs`: the `std::random` source and the generator's hooks, under test.

## Files

- `seeded/seeded.jde`, `seeded.expected`: seeds the generator and prints ints over small, whole and odd-sized ranges, floats, `choice` and `shuffle` over arrays of each kind, the sequence starting again on a second seed, and the refusals of `min > max` and an empty array.

## Build and test

```sh
./target/debug/jade run examples/random/seeded/seeded.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: holds the fixture to `seeded.expected`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
