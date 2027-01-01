# `compiler/src/lib/`

## Purpose

lib is the std library written in Jade: each `.jde` file is a std package, embedded in the compiler with `include_str!` and compiled into any program that uses it, in a namespace of its own, so a function nobody calls is never checked or compiled. Every std package lives here except the value types' own, `string`, `array`, `dict` and `bytes`, which codegen writes; what Jade cannot do on its own, such as reading a clock or starting a process, a module asks of the hidden `__sys` package, whose hooks [`src/codegen/sys/`](../codegen/sys/README.md) emits. The Rust module is `crate::stdlib`, since a module named `lib` beside `lib.rs` would collide with the crate root, and its `LIBRARIES` table also lists the dovata library's packages in [`src/dovata/`](../dovata/README.md).

## Dependencies

- [`src/frontend/`](../frontend/README.md): the lexer and parser, to read each module.
- [`src/type_inferer/`](../type_inferer/README.md): `resolve::resolve_library`, the per-file pass in library mode.
- `src/mir/`: `SysFn`, which gives each `__sys` hook its type.
- [`src/codegen/sys/`](../codegen/sys/README.md): the code each `__sys` hook compiles to.
- curl, on `PATH` when a program runs: `http.jde` and `uhttp.jde` start it for every request.
- `/bin/sh`, when a program runs: `sh.jde` starts commands with it.

## Files

- `mod.rs`: `Library` and the `LIBRARIES` table, whose order gives each package its namespace id, and the lookups `find`, `by_name`, `by_id`, `owner`, `display`, `folds`, `public_fns`, `public_names` (the `pub` functions, top-level values and grammars a program reaches, such as `dovata::grammarkit`'s `int`), `statements` and `dedupe`.
- `path.jde`: `std::path`, a path as text, following Rust's `std::path::Path` on Unix; only `abs` asks the system for the working directory.
- `time.jde`: `std::time` and its `TimeParts` class: the two clocks, `sleep`, `after`, `local`, and calendar arithmetic with `days_from_civil` and `civil_from_days`.
- `math.jde`: `std::math`; a one-instruction function calls its hook, and `pow` of two ints, `clamp`, `sign`, `min`, `max`, `abs` and the rounding functions are written out.
- `env.jde`: `std::env`, one hook a function: a variable's value tainted, the arguments and the working directory trusted.
- `fs.jde`: `std::fs`, each function calling its hook and turning a failure into an `I/O error` message built from `__sys.os_error` and `__sys.strerror`; `open` makes a `File` for `print(x, to = f)`.
- `io.jde`: `std::io`, the `File` class `print` writes to, and `io.stdout` and `io.stderr`.
- `sh.jde`: `std::sh` and its `ShOutput` class, each function starting the shell through the `shell` hook, which refuses a tainted command.
- `random.jde`: `std::random` over the `rand_below` and `rand_seed` hooks; `int`, `float`, `choice` and `shuffle` are Jade.
- `http.jde`: `std::http`, its `HttpResponse` and `HttpBytesResponse` classes, and `_fetch`, the curl transport `uhttp.jde` shares.
- `uhttp.jde`: `std::uhttp`, requests over a Unix socket through `http.jde`, and `stream`, which calls a handler once per line of curl's output.
- `tests.rs`: checks that each module compiles alone, the public functions and their order, what each `dovata::grammarkit` grammar takes, that only library code reaches private functions, the namespace ids, `dedupe`, and that every hook's name maps back to it.

## Build and test

```sh
cargo test stdlib::
./target/debug/jade run examples/path/components/components.jde
./target/debug/jade run examples/uhttp/local/local.jde                            # a stand-in for curl, no network
./target/debug/jade build examples/numbers/math_edges/math_edges.jde --emit mir   # the library's instances
```

## Who uses it

- `src/mir/imports.rs`: `find`, `by_id` and `folds`, to load each module a program uses and namespace it.
- `src/builtins/mod.rs`: `find` and `by_name`, behind `is_std_package`, `std_global_name` and `std_functions`, which `type_inferer/resolve.rs` and `project/imports.rs` use.
- `src/type_inferer/`: `by_name`, `owner`, `display` and `is_library_name`, to recognize library code and name its functions in messages; `SYS` for the `__sys` package.
- `src/mir/`: `display` in the task check, `SYS`, and `Func::library` for library functions.
- `src/infer/rewrite.rs` and `src/build/mod.rs`: `dedupe` and `owner`, when the prelude and the library modules are merged into the program.
- `src/codegen/libcache/`: compiles each library instance once per machine and caches it.
