# `compiler/src/codegen/memory/`

## Purpose

memory decides how each value sits in memory and when a heap value is freed. Jade has no garbage collector: every string, bytes, array, dict, class object and future is a heap object that starts with an `i64` reference count, MIR writes each `retain` and `release` out as an instruction, and this folder turns them into LLVM, with a release function generated per type because the last release frees what the object holds. A count below zero marks an immortal object, such as a string literal, which retain and release skip.

## Dependencies

- `inkwell`: the LLVM types and builder calls.
- [`../libcache/`](../libcache/README.md): `shared_fn`, since releasing a class object reads the program's classes, so a library object calls the program's `jade.release.struct`.
- [`../tasks/`](../tasks/README.md): `tasks::FREE`, the offset of a future's free function.
- [`src/mir/`](../../mir/README.md): `Ty` and `is_heap`.

## Files

- `mod.rs`: declares `layout` and `rc`.
- `layout.rs`: maps each Jade type to the LLVM type that holds it, names the byte offsets inside heap objects, such as `LEN`, `ARR_DATA` and `TYPE_ID`, and reads and makes optionals; `DROPPED` is the bit in a class object's type id word that says its destructors have run, and every type id read masks it off.
- `rc.rs`: `retain`, an atomic add of one to the count, the same for every heap object, and `release`, which calls `jade.release.<type>`; a class object's release runs its destructors while holding a reference, and switches on the type id to the class's own `jade.destroy.<name>`.

## Build and test

```sh
cargo test codegen::
```

## Who uses it

- `../func/`: writes a retain or release for every MIR instruction that asks for one.
- `../support/`, `../sys/`, `../tasks/`, `../infer/`, `../rustpkg.rs` and `../libcache/shared.rs`: count references the same way when they build or drop a value, and read heap objects' fields at `layout.rs`'s offsets.
