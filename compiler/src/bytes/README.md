# `compiler/src/bytes/`

## Purpose

bytes holds the names of the `bytes` type's methods, `len`, `decode` and `slice`, and of the `std::bytes` package, whose functions `zeros`, `from_ints` and `concat` build a blob, and nothing that runs. A blob has the string layout, `{ rc, len, trust, bytes…, 0 }`, so it carries trust as a string does, but it holds any octets, NULs and invalid UTF-8 included, and `b[i] = v` changes it in place. [`src/codegen/support/bytes.rs`](../codegen/support/README.md) emits every method and package function into the program that uses it.

## Dependencies

- [`src/builtins/`](../builtins/README.md): `Package`, the shape of its entry.

## Files

- `mod.rs`: `BYTES_METHODS`, the three methods, and `BYTES_PKG`, the package entry with its three functions.

## Build and test

```sh
cargo test codegen::
./target/debug/jade run examples/bytes/construct/construct.jde
./target/debug/jade run examples/bytes/buffer/buffer.jde
./compiler/src/scripts/golden.sh
```

## Who uses it

- [`src/builtins/`](../builtins/README.md): lists `BYTES_PKG` in `PACKAGES` and `BYTES_METHODS` in `primitive_method_tables`.
- `src/type_inferer/infer/builtins.rs`: reads `BYTES_METHODS` to know which methods a `bytes` value has, and types each call.
- `src/mir/lower/packages.rs` and `src/mir/lower/ops.rs`: lower each call to an `Op::Bytes*` operation.
- [`src/codegen/support/bytes.rs`](../codegen/support/README.md): emits the code, including `jade.bytes.set` for `b[i] = v`, and holds every failure's message.
