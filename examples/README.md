# `examples/`: the language fixture suite

## What this subtree is

Every `.jde` file here is a test fixture, not a demo. CI type-checks all of them on every pull request, and builds and runs most of them, comparing each binary's output with the output recorded beside it. Together they are the closest thing Jade has to a specification of its own surface.

They are also where a language change should start. The established workflow is simple: *write the `.jde` fixture first, then make the Rust match it*. Working in that order tends to surface design problems before you have built on top of them.

## How the naming works

Two rules, both enforced by CI:

- `<name>.jde` must *pass* `jade check`.
- `<name>_error.jde` must *fail* `jade check`. These document programs the language deliberately rejects, so one that quietly starts passing is also a CI failure.

Since 2.0.24 a rejected fixture must also fail *with the message it documents*. Its `jade check` output is recorded beside it as `<name>.stderr`, and `compiler/src/scripts/errors.sh` compares the two. Exiting non-zero was never enough: a compiler panic, or an unrelated error on another line, failed the check just as well as the right refusal did, and the message is what the fixture is for. A new `_error` fixture needs its `.stderr` written with `errors.sh --bless`, and checked by reading it. A panic fails every fixture, `_error` or not, and is never reported as pending.

Each runnable fixture also has a `<name>.expected` beside it: what it printed on v1.4.8, recorded from a run where the VM and the compiled backend agreed. v2 removes the VM, so there is no second engine to diff against, and `compiler/src/scripts/golden.sh` compares each built binary to that file instead. A fixture that should exit non-zero records its status in `<name>.expected-exit`. A new fixture needs its `.expected` written by hand, and checked by reading it.

v2 turned a set of runtime type errors into compile errors, since every value's type is known when the program is checked. The fixtures that raised and caught one of those kept their other cases, and each error moved into a `*_error.jde` beside its category: `arithmatic/bitwise_non_int_error`, `arrays/mixed_error`, `async/join_non_future_error`, `bytes/write_non_int_error`, `bytes/construct_types_error`, `collections/dict_contains_error`, `collections/int_len_error`, `collections/method_type_guard_error`, `collections/self_reference_error`, `dicts/dot_access_error`, `exceptions/catch_parent_reads_child_error`, `functions/value_arity_error`, `functions/return_paths_error` and `streams/yield_mixed_error`. Each names the rule it pins in its opening comment.

2.0.1 removed closures and bound methods (`design/v2-classes.md`). `closures/closures.jde` shows what replaced them, named functions and the pipe, with the output it always had. `closures/closure_error` and `classes/method_value_error` pin the two refusals, and `structs/bound_method` is gone.

2.0.1 also replaced `struct` and `extend` with `class`, so `structs/` is now `classes/` and every example declares classes, marking `@public` only what code outside the class uses. `classes/visibility/` shows private members, what a child class may see, and a constructor, with `private_field_error` and `constructor_required_error` beside it. `classes/outside_methods/` defines methods declared in another file's class, with `undeclared_method_error` and `undefined_method_error` beside it. `classes/type_decorators/`, `diamond/`, `parent_calls/`, `is_test/` and `second_parent/` cover the rest of the class design, each with its refusals beside it. `classes/destructors/` runs only on the static backend, so the default gate skips it.

2.0.7 removed `std::json` and its `Json` value (`design/v2-simplify.md`, part 2), so `json/` is gone. `dicts/to_dict/` shows `toDict(text)` and `toString(d)`: a dict's value type comes from how the program uses it and is `str` otherwise. `json/parse` became `dicts/malformed/`, and `dicts/json_removed_error` and `dicts/to_dict_type_error` pin the two refusals. A string inside an array or a dict now prints quoted, as JSON writes it, so the recorded output of `collections/edge_cases`, `collections/join_and_lines`, `collections/method_type_guard`, `collections/two_spellings`, `ffi/rust_values` and `strings/write` changed in that one way. [`dicts/README.md`](dicts/README.md) lists the dict fixtures.

2.0.8 moved `std::path`, `std::time` and `std::math` from the backend into Jade source (`compiler/src/lib/`). Every fixture that uses them prints what it printed before, and three new ones were checked against the backend versions: `path/components/` for path edge cases, `time/calendar_edges/` for leap years, dates before 1970 and the ends of the int range, and `numbers/math_edges/` for NaN, the infinities and the sign of zero. `path/segment_type_error` pins how a type error inside library code reads, and `imports/std_hooks_error` that a program cannot name the hook package `__sys`.

The same release moved `std::env`, `std::fs`, `std::sh`, `std::random`, `std::http` and `std::uhttp` into Jade too. Seven new fixtures were recorded from the backend versions before the move and pin what they printed: `fs/edges/` for every `std::fs` failure's message and its trust rules, `fs/stdio/` for the standard streams, `env/vars/` for variables, arguments and which are trusted, `sh/capture/` for what `exec` trims and every failure's text, `random/seeded/` for a seeded program's draws, and `http/local/` and `uhttp/local/` for the request path and `uhttp.stream`, run against a stand-in for curl the fixture writes, so they need no network and `golden.sh` runs them. `fs/stdio/` and `env/vars/` run themselves as a child, through the shell, to choose their own input, arguments and environment.

2.0.10 requires an `if`, `elif` or `while` condition in parentheses, `if (x > 0) {`, and every fixture was rewritten to that form; each prints what it printed before. `control_flow/conditions/` shows the forms, with `bare_if_error`, `bare_elif_error`, `bare_while_error` and `partial_parens_error` beside it. [`control_flow/README.md`](control_flow/README.md) lists the control flow fixtures.

A third rule applies to the whole tree: it stays formatted, and CI runs `jade fmt --check` over every fixture to hold it there. That is as much a test of the formatter as of the fixtures. `jade fmt` is the one command nothing else here exercises, and by v1.1.34 it had rotted badly enough to reindent the inside of multi-line strings, changing what a program printed. Run `jade fmt` on a new fixture before committing it. Four spaces per level. Since 2.0.10 the formatter also adds the parentheses a bare condition needs, so the check skips the four `*_error.jde` fixtures in `control_flow/conditions/`, which hold bare conditions on purpose. `jade fmt examples` would add theirs too, and they would then pass `jade check`, which CI refuses; restore them with `git checkout` if that happens.

## What is in here

There is one directory per language area, and one subdirectory inside it per case:

`arithmatic/` (arithmetic, bitwise, unary) · `arrays/` · `assignment/` · `async/` · `bytes/` · `classes/` · `closures/` · `collections/` · `control_flow/` · `decorators/` · `dicts/` · `env/` · `exceptions/` · `ffi/` · `for_loop/` · `fs/` · `functions/` · `http/` · `imports/` · `interfaces/` · `llm/` · `llvm/` · `numbers/` · `path/` · `pipe/` · `random/` · `sh/` · `streams/` · `strings/` · `time/` · `trust/` · `uhttp/`

`ffi/` holds the Rust package fixtures added in 2.0.5, each a project of its own, since only a project has dependencies: `rust_values/` calls one Rust function for each kind of value that crosses, `rust_zlib/` reaches zlib, a C library, through `libz-sys`, and the rest pin the errors a user meets. [`ffi/README.md`](ffi/README.md) lists them. Building them runs cargo.

`async/max_tasks/` pins the v1.4.6 concurrency limit. It reads the default, clamps at both ends, and then times the same eight sleeping tasks at a limit of four and of sixteen, so a run that widened or narrowed the fan-out fails on the wave count rather than passing quietly. Its last case is a task awaiting another at `set_max_tasks(1)`, which is what a parked task keeping its slot would deadlock on.

`exceptions/raise_through_frames/` pins the v1.4.3 unwinding cleanup: a raise that passes through frames holding locals, a catch that keeps its own, and a rethrow of an unmatched type. Nothing there is visible in the output, which is the point — what it pins is that the values are still correct after the frames let go of what they held.

Five fixtures pin the v1.4.3 async work, and each fails on a build from before it. `async/deep_nesting/` nests `await` 2,000 deep, where a binary used to hang at about 512. `async/fn_values/` holds an `async fn` in a local, an array, a dict, and a `map`, none of which compiled at all. `async/imported/` awaits an `async fn` from a module, which failed on both engines. `streams/raise_midstream/` raises out of a `yield`ing function, which gave the caller the wrong buffer compiled. And `async/shared_state/` gained three error fixtures for the task-safety holes: a callback, a user method, and the spawner's own writes.

Three fixtures pin the v1.3.3 fixes, and each one fails on a build from before those fixes. `trust/sh_sinks/` feeds a shell command's own output back into all three `sh` functions, and `sh.output` used to run it. `dicts/dot_access/` reads dict entries with a dot, which raised "value has no fields" when compiled and worked when interpreted. `async/nested_async_error.jde` nests an `async fn`, which used to parse and then fail at run time on a variable the inner function could not see.

`decorators/` covers `@dec` on a `let` and on a `prompt`, both of which the parser rewrites into a call. In `prompt_tags/`, the wrapper prints what it built, because there is otherwise nothing to assert against. A prompt renders as `<prompt>`, so a fixture cannot observe its text any other way. Decorators on `fn`, `struct`, and `extend` are older, and unit tests in `compiler/src/frontend/tests.rs` exercise those rather than fixtures here.

`llm/` is worth calling out. Those fixtures do real prompt dereferences. Until v1.4.8 they gave the same answer every time in CI, because the parity script installed a stand-in inference provider that answered with a canned reply. An example supplied its own reply as a `responses.txt` beside the `.jde`, and got the default without one. Pointing the parity gate at these turned up a VM muting bug and an AOT segfault immediately. v2 dropped the provider packages, so `compiler/src/scripts/golden.sh` skips every example that dereferences a prompt until the compiler emits inference itself.

`exceptions/error_values/` pins the *shape* of a caught error: a `RuntimeError` struct with a `message` field, matched by a typed catch. The compiled backend used to raise the bare message string, so `e.message` worked when interpreted and raised when compiled. The fixture checks messages by substring rather than by equality, because the interpreter added a `[line:col]` prefix and a compiled binary has no source position at run time. That was the one difference between the two engines that remained on purpose.

`functions/values/` covers what a call site does *not* know. Calling a name the compiler can see resolves to one function, so it can check the arguments and fill the ones the call left off; calling a *value* cannot, because the site has no idea which function the value holds. A compiled binary used to guess from the arguments it had, which dropped extras, read missing ones out of uninitialised memory, and never filled a default. The fixture calls the same function directly and through a value, with and without its default, and also covers a built-in as a value, a bound method through `map`, and how each kind of callable prints. It reads arity messages with `.contains` rather than `==`, for the `[line:col]` reason above.

`control_flow/break_continue/` and `exceptions/break_from_catch/` cover the two halves of `break`, added in v1.3.6. The first is the ordinary shape: leaving a `for`, leaving a `while (true)`, and leaving only the innermost of two nested loops. The second is the one with a trap in it: leaving through a `catch` arm, and leaving from the `try` body itself. Both have to pop the handler the jump escapes, so both end by raising again and catching it, which fails loudly if a stale frame was left installed.

Three more fixtures pin the AOT memory bugs fixed in v1.1.34, and each one *fails on the backend from before those fixes*. That is what makes them worth keeping.

`dicts/nested_get/` reads a module-level dict of dicts through `.get()` until a missing retain double-frees the inner dict. `collections/method_type_guard/` calls primitive methods on receivers of the wrong kind, which used to segfault rather than raise. `exceptions/return_inside_try/` returns out of a `try`, which leaked a handler frame pointing at dead stack. Before the fix, that fixture does not crash, it *spins forever*, so run it under a timeout if you ever test against an old binary.

All three are ordinary golden examples. The gate special-cases none of them.

`imports/missing_error/` names a module that does not exist. It is the fixture for the gap v1.1.33 closed. `jade check` used to accept it and let it fail at run time instead, because import resolution was not a compile stage. The `*_error` convention now covers imports too, because the harness in `cli/check.rs` checks a fixture *by path* rather than by source text. A `use` cannot be resolved without knowing which file asked for it.

`imports/project_lib/` is the other odd one. It carries its own `jade.toml`, which makes it a project inside the fixture tree, and that is deliberate.

The gate runs every example from the repository root. So a fixture whose imports depend on *its own* project root is the only way to catch a build reading that root from the wrong place. The two engines disagreed about it until v1.1.31, with the VM reading it from the shell's directory and the AOT path reading it from the source file's.

Its importing file sits under `app/`, so the target directory is out of relative-path reach and the `[lib]` entry is genuinely exercised.

## Who uses it

*Used by:* `.github/workflows/ci.yml`, which runs `jade check` over every fixture and `jade fmt --check` over the tree. `compiler/src/scripts/golden.sh` builds each fixture, runs the binary, and compares its output with the `.expected` file beside it. The `docs/` site draws on several of them for its examples.

*Depends on:* only the `jade` binary. Fixtures never import from the Rust tree.

## Gotchas

*The `jade check` gate type-checks fixtures and never runs them.* That is what lets them depend on a network or an API key at run time. The tradeoff is that a fixture can type-check happily while printing something its own comments contradict. When the *behavior* matters, record it in the fixture's `.expected` file, which `compiler/src/scripts/golden.sh` holds the built binary to. Until v1.4.8 the helpers for a Rust test of behavior were `run_src` and `run_src_with_mock` in `compiler/src/vm/tests.rs`, and they went with the VM.

`compiler/src/scripts/golden.sh` keeps a skip list for examples it does not run: the three that need the network or a Docker socket, `http/basic`, `uhttp/basic` and `uhttp/stream`, the `_error` fixtures, and the 14 that dereference a prompt. Check it before assuming an example is covered.

## Running them

```sh
./target/debug/jade check examples/classes/prompt_fields/prompt_fields.jde
./target/debug/jade run   examples/strings/fstrings/fstrings.jde
./compiler/src/scripts/golden.sh
```
