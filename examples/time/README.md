# `examples/time/`

## Purpose

The fixtures for `std::time`: the wall and monotonic clocks, sleeping, and conversion between a timestamp and UTC calendar fields, asked only questions with fixed answers so nothing printed depends on when it runs. Since 2.0.8 the package is written in Jade, with the clocks, sleeping and the time zone behind hooks, and both fixtures print what the Rust version printed.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/lib/time.jde`: the `std::time` source under test.

## Files

- `calendar/calendar.jde`, `calendar.expected`: the clocks, then `utc`, `parts` and `stamp` on fixed timestamps, with month and day carries and the leap days of 2000, 2024 and 2100.
- `calendar_edges/calendar_edges.jde`, `calendar_edges.expected`: leap years across four centuries and before year 0, timestamps before 1970, which floor, the largest and smallest timestamps, fields far out of range, and sums past the int range, which saturate.

## Build and test

```sh
./target/debug/jade run examples/time/calendar/calendar.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: holds each fixture to its `.expected`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
