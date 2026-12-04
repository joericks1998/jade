# `examples/uhttp/`

## Purpose

The fixtures for `std::uhttp`, HTTP/1.1 over a Unix domain socket by running `curl`, written in Jade over `std::http` since 2.0.8. `basic/` and `stream/` are written against the Docker Engine API at `/var/run/docker.sock`, so `golden.sh` skips them and only `jade check` holds them to the language. `local/` drives the same request path and `uhttp.stream` against a stand-in for curl that the fixture writes into `/tmp` and puts first on `PATH`, so it needs neither a daemon nor the network, and its `.expected` was recorded from the Rust version before the move.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/lib/uhttp.jde`, `http.jde` and `compiler/src/codegen/sys/process.rs`: the package source and the hooks that start, read and stop curl, under test.
- `curl` and a running Docker daemon: only `basic/` and `stream/`.

## Files

- `basic/basic.jde`: each kind of request, a JSON body read with `toDict`, and `bytes` bodies; it has no `.expected`.
- `stream/stream.jde`: follows a stream that stays open, calling a handler once a line and stopping when it returns `false`; it has no `.expected`.
- `local/local.jde`, `local.expected`: the command line each call builds from a `unix://<socket>:<path>` target, headers, a body on standard input, every failure's message, streamed lines, stopping curl when the handler returns `false` or raises, and that a body and a streamed line are tainted.

## Build and test

```sh
./target/debug/jade run examples/uhttp/local/local.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: runs `local/` and skips `basic/` and `stream/`, as `skip-list.sh` says.
- `bench/compare.py`: times `jade build` on `local/local.jde`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
