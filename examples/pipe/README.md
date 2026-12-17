# `examples/pipe/`

## Purpose

The fixtures for `|>`, which since 2.0.4 calls each stage once per piece of a value as it arrives, while a call, `f(x)`, waits for all of it: a generator gives each value as it is yielded, a held stream its values in order, a prompt's reply its text a piece at a time, and anything else is one piece. They also pin `pipe fn` and `async pipe fn` stages, handles, several sources on one pipe, taps, and the typed dereference written as a call around the reply, `toInt(?p)`. `design/v2-pipes.md` and `design/v2-pipe-fns-and-processes.md` have the rules.

## Dependencies

- `jade`: checks, builds and runs the fixtures.
- The scripted model: answers the prompts in `deref_chain/` and `deref_in_print/` from their `.replies` files.

## Files

- `pipe.jde`, `pipe.expected`: plain values, each one piece, piped into a function, a chain, a stage with arguments, and `print`.
- `per_piece/per_piece.jde`, `per_piece.expected`: generators and streams, with output that shows each value going through every stage before the next is made, and a raise in a stage passing the generator's own `try`.
- `early_end/early_end.jde`, `early_end.expected`: a stage that returns or breaks early, and what the stages before it hold being freed there.
- `handles/handles.jde`, `handles.expected`: an `async pipe fn` running ahead on its own thread, read through `?h`, with a raise arriving at the consumer and `h.stop()`.
- `returned_handle/returned_handle.jde`, `returned_handle.expected`: a plain function that returns a pipe's output, read with `?`.
- `multi_source/multi_source.jde`, `multi_source.expected`: several sources on one pipe, `?a, ?b |> f`, read by an `async pipe fn` with one parameter per source.
- `multi_source/arity_error.jde`, `arity_error.stderr`: refuses a stage with fewer parameters than sources.
- `taps/taps.jde`, `taps.expected`: a tap, `|> ?x`, appending each piece to a str or writing it to a File and passing it on.
- `taps/tap_int_error.jde`, `tap_int_error.stderr`: refuses a tap into an int.
- `taps/tap_last_error.jde`, `tap_last_error.stderr`: refuses a tap with nothing after it.
- `deref_chain/deref_chain.jde`, `deref_chain.expected`, `deref_chain.replies`: `toInt(?p) |> double`; `responses.txt` is the reply file of v1's stand-in provider.
- `deref_in_print/deref_in_print.jde`, `deref_in_print.expected`, `deref_in_print.replies`: `print(toInt(?p))`; `responses.txt` as above.
- `bad_stage_error.jde`, `bad_stage_error.stderr`: refuses piping into an int.
- `whole_reply_stage_error.jde`, `whole_reply_stage_error.stderr`: refuses the old spelling `?p |> toInt`, naming `toInt(?p)`.
- `deref_type_check_error.jde`, `deref_type_check_error.stderr`: refuses `int(?p)`, a type check on a reply, which is a str.

## Build and test

```sh
./target/debug/jade run examples/pipe/per_piece/per_piece.jde
./target/debug/jade check examples/pipe/whole_reply_stage_error.jde   # must fail
./compiler/src/scripts/golden.sh   # each example's output matches its .expected file
./compiler/src/scripts/errors.sh   # each rejected program keeps its recorded error
```

## Who uses it

- `compiler/src/scripts/golden.sh` and `errors.sh`: hold each fixture to its `.expected` or `.stderr`.
- CI and `cargo test`: check, format-check and fuzz every fixture, as [`examples/README.md`](../README.md) lists.
