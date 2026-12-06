# Grammars constrain sampling on the GPU

Status: proposed, 2026-12-06. Joe made the decisions marked as his; the others are
defaults, listed at the end so they can be overruled.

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

### A grammar is a declared type (Joe)

```
grammar YesNo = "\"yes\" | \"no\""
```

- The body is a GBNF string literal. The type checker parses it, so a bad grammar is
  a build error with a line and column inside the literal.
- `YesNo` is a name in scope like a class, so it works the same inside a function.
- A grammar built from a value that is not a literal does not exist in this design,
  so there is nothing to reject at run time. (Joe: phase 5 may refuse non-literal
  grammars; the declaration makes that the only form.)

`Grammar`, `Grammar.new`, `Ty::Grammar`, `NameKind::Grammar` and `grammar_expr` are
removed. `Grammar.new(...)` becomes a build error naming the declaration.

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

A new `compiler/src/infer/grammar.rs`, run at build time once the plan is read:

1. *Parse* the GBNF into rules.
2. *Build a byte automaton:* an NFA over bytes, then a DFA. A rule that refers to
   itself is unrolled to a fixed depth, so the result is always a DFA. The default
   depth is listed at the end.
3. *Build the token tables* from the plan's `pieces`: for each DFA state, a bitmask of
   the tokens whose bytes the DFA can read from that state, and for each allowed token
   the state it ends in. An accepting state also allows the plan's `stops`.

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
grammar" until the token that ends the thinking, then moves to the grammar's start.

## Phases

1. *Inspect first.* Record the x86 assembly of `jade.infer.argmax` and the PTX and
   SASS of the kernels it sits after, as AGENTS.md asks, so later phases compare
   against a baseline.
2. *The declaration.* Parse `grammar Name = "..."`, check the GBNF, make `?p |> Name`
   the only spelling, remove `Grammar` and its special cases, and give the old forms
   build errors that name the new ones. Update the VS Code grammar and the docs.
3. *The automaton and the tables,* in `compiler/src/infer/grammar.rs`, with unit tests
   for each step.
4. *The pick kernel* on NVIDIA, with the state in the inputs and the tables in VRAM;
   then Metal. Inspect the PTX and SASS again.
5. *The prelude* streams constrained pieces, with thinking left free.
6. *Typed replies use grammars:* `toInt(?p)`, `toFloat`, `toBool` and `toChar` each get
   a built-in grammar, and `first_number` and its kin become plain conversions.
7. *Classes:* `City(?p)` builds a JSON grammar from the class's fields.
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

## Defaults chosen here

- A rule that refers to itself is unrolled to depth 8.
- A grammar applies only straight after `?p`.
- `PromptOverflow` is raised after the stream's last piece, not before the first.
- The pick kernel replaces `argmax` for every reply, grammar or not, so there is one
  token pick.

## Open questions

- Can `YesNo` also be used as a type, as in `let a: YesNo = ...`, for a str checked
  against the grammar? This design only uses it as a stage.
- How does dovata's turn format give the token that ends thinking for each model?
