# `examples/http/`

## Purpose

The fixtures for `std::http`, HTTP requests made by running `curl`. `local/` drives the whole request path against a stand-in for curl that the fixture writes into `/tmp` and puts first on `PATH`, so it needs no network and pins each method's command line, how a reply and its status are read, every transport failure's message, and that a body is tainted. Since 2.0.8 the package is written in Jade, and `local.expected` was recorded from the Rust version before the move.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- `compiler/src/lib/http.jde` and `compiler/src/codegen/sys/process.rs`: the `std::http` source and the hooks that start curl and read its output, under test.
- `curl` and the network: only `basic/`, which calls `httpbin.org`.

## Files

- `basic/basic.jde`: each kind of request against `httpbin.org`, reading each status, with headers on one; it has no `.expected`, since its output depends on the network.
- `local/local.jde`, `local.expected`: the same request path against the stand-in curl.

## Build and test

```sh
./target/debug/jade run examples/http/local/local.jde
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
```

## Who uses it

- `compiler/src/scripts/golden.sh`: runs `local/` and skips `basic/`, as `skip-list.sh` says.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
