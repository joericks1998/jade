# `examples/numbers/`

## Purpose

The fixtures for Jade's numbers: the int's range and the `integer overflow` arithmetic past it raises, the sized number types of 2.0.4, hex literals, how a float prints, and `std::math`. The rules for the sized types are in `design/v2-number-types.md`, and since 2.0.8 `std::math` is written in Jade, each one-instruction function a call to an LLVM intrinsic.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/codegen/support/sized.rs`: the sized arithmetic and its checks, under test.
- `compiler/src/lib/math.jde`: the `std::math` source, under test.

## Files

- `int_bounds/int_bounds.jde`, `int_bounds.expected`: the ends of the int range.
- `overflow/overflow.jde`, `overflow.expected`: the `integer overflow` arithmetic past them raises.
- `sized/sized.jde`, `sized.expected`: `byte`, `short`, `ushort`, `int32`, `uint32`, `ulong` and `float32`.
- `sized_raises/sized_raises.jde`, `sized_raises.expected`: what raises with the sized types.
- `sized_literal_error.jde`, `sized_literal_error.stderr`: refuses a literal that does not fit its type.
- `sized_mix_error.jde`, `sized_mix_error.stderr`: refuses two sized types on one operator.
- `sized_variable_error.jde`, `sized_variable_error.stderr`: refuses a type function on a variable of another type, naming the converter.
- `hex/hex.jde`, `hex.expected`: hex literals.
- `hex_digit_error.jde`, `hex_digit_error.stderr`: refuses a bad hex digit where it is written.
- `float_display/float_display.jde`, `float_display.expected`: how a float prints at every magnitude.
- `math_functions/math_functions.jde`, `math_functions.expected`: every `std::math` function and constant on ordinary inputs.
- `math_edges/math_edges.jde`, `math_edges.expected`: `std::math` on NaN, the infinities, the sign of zero, ints at the ends of their range, and the errors `abs` and `pow` raise.

## Build and test

```sh
./target/debug/jade run examples/numbers/sized/sized.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
