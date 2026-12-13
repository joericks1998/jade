# Grammars constrain sampling on the GPU

Status: built, 2026-12-06, on branch `grammar-constraints`: phases 1 to 7; phase 8
is later. Joe made the decisions marked as his; the others are defaults, listed at
the end so they can be overruled. "What changed in the building" lists where the
code went another way than the plan below.

## The problem

Jade's goal is that a model call is as reliable as any other line of code, and a
grammar is how that holds: the model cannot write a token the shape rules out. In
1.x the provider did the sampling, so a grammar rode along in the request. Jade 2.0
compiles inference into the program, and grammars did not come with it:

- `Grammar.new(...)` and `g(?p)` stop at MIR with "not compiled yet"
  (`compiler/src/mir/lower/mod.rs`).
- `toInt(?p)` and its kin let the model write freely, then read the first number out
  of the reply (`compiler/src/infer/prelude.jde`, `first_number`).
- The token pick, `jade.infer.argmax` in `compiler/src/codegen/infer/next.rs`, runs on
  the host. On NVIDIA every step copies all `n_vocab` logits of every row back over
  PCIe to find one id.

The frontend shape is also left over from 1.x. `Grammar` is a global with special
cases in `core/`, `resolve.rs`, `check.rs` and `mir/lower/ops.rs`; `Grammar.new` takes
an anchor and a stop string that only the 1.x streaming design used; and its result
is a runtime value, `Ty::Grammar`, found by tracking `let` names, so a grammar passed
into a function is no longer seen as one.

## The language

### A grammar is a declared type, from a compiled object (Joe)

```
use std::gbnf

grammar YesNo = gbnf.compile("\"yes\" | \"no\"")
```

- A string is never a grammar. The right side of a declaration must be a compiled
  grammar object, the way a regex is compiled before it is used, and for now
  `gbnf.compile` is the only thing that makes one. Later masking standards, such as
  Jade's own, become other compile functions; the declaration stays the same.
- `gbnf.compile` takes a string literal. The type checker parses the GBNF, so a bad
  grammar is a build error with a line and column inside the literal. A value that
  is not a literal is a build error. (Joe: non-literal grammars may be refused for
  now.)
- `std::gbnf` builds only what does not depend on a model: the byte automaton. The
  token tables come from it later, once per model the grammar is used with, since
  they depend on that model's vocabulary.
- `YesNo` is a name in scope like a class, so it works the same inside a function.

### `dovata::grammarkit` holds predefined grammars (Joe)

```
use dovata::grammarkit

?p |> grammarkit.int |> print
toInt(?p |> grammarkit.int)    // constrained, then read as an int
```

`grammarkit` is written in Jade, in `compiler/src/dovata/grammarkit.jde`, with the same
declarations a program uses: `grammar int = gbnf.compile("...")`, and likewise
`float`, `bool` and `char` to start. More, such as JSON values, can follow.

### Types do not constrain by themselves (Joe)

`toInt(?p)` stays as it is today: the model writes freely and the first number is
read out of the reply. Constraining is always written in the code, as a grammar
stage. `toInt(?p |> grammarkit.int)` does both, since a call waits for the whole
stream.

`Grammar`, `Grammar.new`, `Ty::Grammar`, `NameKind::Grammar` and `grammar_expr` are
removed. `Grammar.new(...)` becomes a build error naming `gbnf.compile` and the
declaration, and `grammar G = "..."` with a bare string is a build error naming
`gbnf.compile`.

### A grammar is a pipe stage (Joe)

```
?p |> YesNo |> print       // each piece as the model writes it, constrained
let a = ?p |> YesNo        // a stream of str pieces
print(?p |> YesNo)         // the whole constrained reply, once
YesNo(?p)                  // build error: write ?p |> YesNo
```

This reverses part of `v2-pipes.md` decision 4, which moved grammars to `g(?p)`. A
grammar is not a function run on each piece: it shapes the source, so every piece the
model writes already fits it, and stages after it see those pieces as they arrive.
Types stay call form, `toInt(?p)` and `City(?p)`, since they turn the whole reply into
one value.

- A grammar must come straight after `?p`. Anywhere else in a pipe it is a build
  error, since there is no sampling to constrain.
- If the reply reaches `max_tokens()` before the grammar can end, the stream raises
  `PromptOverflow` after its last piece.

### Thinking is not constrained (Joe)

With thinking on, `kit` 2, the model thinks first with no grammar. The grammar starts
at the token that ends the thinking, and constrains only the answer after it. Thinking
pieces still stream to the stages as they do today.

## The compiler

### From GBNF to token tables

Two steps, split where the model comes in:

1. *`std::gbnf`, while checking:* parse the GBNF into rules, then build an NFA over
   bytes and a DFA from it. A rule that refers to itself is unrolled to a fixed
   depth, so the result is always a DFA. The default depth is listed at the end.
   This needs no model, so `jade check` reports every grammar error.
2. *`compiler/src/infer/grammar.rs`, once the plan is read:* build the token tables
   from the DFA and the plan's `pieces`: for each DFA state, a bitmask of
   the tokens whose bytes the DFA can read from that state, and for each allowed token
   the state it ends in. An accepting state also allows the plan's `stops`.
   *Changed in 2.0.29:* an accepting state, but for a grammar's first, allows every token, and a
   pick the DFA does not read ends the reply. A bare prompt's reply ran on otherwise, since the
   model wants a line break there and not its end token.

The bitmask is `n_vocab` bits a state, 19 KB for a 152k vocabulary. The transitions
are sparse, one entry per allowed token, sorted by token id.

### On the GPU

The mask is applied in a kernel, not on the host (Joe):

- *A pick kernel* replaces `jade.infer.argmax`. It reads a row of logits and a mask
  row, and writes one token id per row: an argmax over the allowed tokens. With no
  grammar the mask row is all ones, so one kernel covers every reply.
- *The state travels with the inputs.* A one-token step replays a captured CUDA graph,
  so nothing per token may change the kernels' parameters. The host writes each row's
  grammar state into the step's inputs beside its token id; the inputs' copy is
  already in the graph.
- *The host advances the state.* It gets the token id back, looks up the next state in
  the transition table, and writes it with the next step's inputs. Only one id a row
  crosses PCIe, where today all the logits do.
- *The tables live in VRAM,* uploaded with the plan the first time a prompt runs.
- *Batching:* each member keeps its own state, one per row (`batch.rs`).
- *Metal:* `kernels.metal` gets the same pick kernel, since the two backends compute
  the same values op for op. Unified memory means no copy saved there; it keeps one
  design.

### The prelude

`reply_pieces` takes a grammar id. It passes the state to `__infer.next` with each
step and advances it from the token it gets back. For `kit` 2 the state stays "no
grammar" until the reply closes its thinking, then moves to the grammar's start. The
closing tag is already in the turn format dovata keeps, `__infer.data(15)`.

## Phases

1. *Inspect first.* Record the x86 assembly of `jade.infer.argmax` and the PTX and
   SASS of the kernels it sits after, as AGENTS.md asks, so later phases compare
   against a baseline.
2. *The declaration and `std::gbnf`.* Parse `grammar Name = gbnf.compile("...")`,
   parse the GBNF and build its DFA while checking, make `?p |> Name` the only
   spelling, remove `Grammar` and its special cases, and give the old forms build
   errors that name the new ones. Update the VS Code grammar and the docs.
3. *The token tables,* in `compiler/src/infer/grammar.rs`, with unit tests for the DFA
   and the tables.
4. *The pick kernel* on NVIDIA, with the state in the inputs and the tables in VRAM;
   then Metal. Inspect the PTX and SASS again.
5. *The prelude* streams constrained pieces, with thinking left free.
6. *`dovata::grammarkit`* with `int`, `float`, `bool` and `char`.
7. *Classes:* `grammarkit.json(City)` turns a class into a grammar for JSON with the
   class's fields, so `?p |> grammarkit.json(City)` streams JSON that `City(...)` can
   read. (Joe)
8. *Later:* fully recursive grammars, which need a stack while sampling.

## Testing

- Unit tests for the GBNF parser, the DFA and the token tables, including tokens that
  cross a rule boundary and multi-byte characters split across tokens.
- `examples/` cases on the scripted model. Its logits are one-hot, so a scripted reply
  that breaks the grammar is masked and the lowest allowed id wins, which gives a
  fixed, checkable reply. `golden.sh` and `errors.sh` cover the old spellings' errors.
- Fuzzing: the new examples seed both fuzzers, and the GBNF parser is fuzzed directly.
- On a real GPU, the 3090: replies match llama.cpp's `--grammar` on the same model and
  grammar.

## Left out for now

- A grammar checking text the program already has, as in `@YesNo let a = text`. A
  grammar is only a stage after `?p`. (Joe)

## Defaults chosen here

- A rule that refers to itself is unrolled to depth 8.
- A grammar applies only straight after `?p`.
- `PromptOverflow` is raised after the stream's last piece, not before the first.
- The pick kernel replaces `argmax` for every reply, grammar or not, so there is one
  token pick.

## What changed in the building

- *No table of edges.* The plan kept, for each state, the state every allowed token
  ends in. For a permissive state that is about 1.2 MB, so instead the host walks a
  token's bytes through the byte DFA when it advances the state, which is a few
  table reads a token.
- *Masks are kept once.* States with the same allowed tokens share one mask row, so a
  program pays 19 KB a distinct mask, not a state.
- *A free row has a mask too.* `k_pick` reads one row after the grammars' that allows
  every token for a row with no state, so the kernel has one branch-free loop. A
  first version with two loops was merged by LLVM into one that still read mask
  words for free rows, past the end of a program's buffer when it had no grammars.
- *The masks go up on the steps' stream.* A plain copy from pageable memory may
  return before it lands, and the steps' stream does not wait for it.
- *Metal's `k_pick` is one SIMD group per row,* as its `k_soft_max` reads a row,
  since Apple runs no batch steps. It was written and its codegen checked on Linux
  (the IR verifies, the kernel matched a plain argmax in a 32-lane simulation), but
  it has not run on a Mac yet: run `examples/grammar/` on Apple's GPU before merging.
  The scripted model keeps the host's masked pick.
- *Names:* `grammar` is a keyword, so the prelude's parameter is `grammar_id` and the
  `__infer` operation is `grammars`.
- *A converter around the stage* reads the whole constrained reply through the
  prelude's `reply_text`, which leaves out the end-of-turn marker a kit's stream
  ends with.
- *`grammarkit.json(City)`* takes one positional argument, the one stage that does,
  since a grammar is never called with the stream. It is also a declaration's right
  side. The rewrite builds it from the class's fields after the merge. `City(?p)`
  itself is not compiled yet, so the JSON is read as text for now.
- *Only staged grammars get tables.* A grammar no stage names, such as grammarkit's
  that a program leaves unused, gets no id and no token tables.
