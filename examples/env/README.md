# `examples/env/`

## Purpose

The fixture for `std::env`: environment variables, the program's arguments and its working directory, and which of them are trusted. A variable's value is tainted, so `sh.exec` refuses it, while the arguments and the working directory are the program's own. The `.expected` was recorded from the Rust version before 2.0.8 moved the package into Jade.

## Dependencies

- `jade`: checks, builds and runs the fixture.
- `compiler/src/lib/env.jde`: the `std::env` source under test.
- A POSIX shell: the fixture runs itself as a child through the shell to choose its own arguments and environment.

## Files

- `vars/vars.jde`, `vars.expected`: reads an unset variable, sets one and sees a command started afterwards inherit it, reads the arguments and the working directory, reads a value that is not UTF-8 as nil, and checks the trust rules.

## Build and test

```sh
./target/debug/jade run examples/env/vars/vars.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: holds the fixture to `vars.expected`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
