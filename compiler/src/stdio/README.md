# `compiler/src/stdio/`

## Purpose

stdio makes the `jade` binary end with exit code 0 when the program reading its stdout closes the pipe, as in `jade run app.jde | head -3`, where a plain `print!` would panic on the `EPIPE` error. It leaves `SIGPIPE` ignored, as Rust sets it, so a closed socket elsewhere in the compiler still surfaces as an ordinary `io::Error`, and handles a broken pipe only at the stdout boundary.

## Files

- `mod.rs`: `write_str`, `flush` and `write_str_flush`, which write to stdout and exit quietly on a broken pipe; and `install_broken_pipe_hook`, a panic hook that exits quietly when a panic's message names a broken pipe, which covers every `print!` and `println!` in the CLI, and passes any other panic to the default hook.
- `tests.rs`: checks that writing to a live stdout neither panics nor exits, and that the hook's message match accepts the print macros' broken pipe message and no other panic.

## Build and test

```sh
cargo test
```

## Who uses it

- `src/main.rs`: calls `install_broken_pipe_hook` before it parses the command line.
- `src/build/mod.rs`: writes the MIR, LLVM IR or assembly that `jade build --emit` asks for to stdout with `write_str` and `flush`.
