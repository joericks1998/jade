# Pipe functions, processes, one `print`, promptkit, and several models

Status: decided 2026-12-02, being built for jade 2.0.23 in one PR. Joe made the
decisions marked as his; the rest are defaults chosen while designing, listed at the
end so they can be overruled.

## Why

Three things came up together while planning chat templates for dovata:

- A chat template has to wrap every prompt, and Jade already has prompt decorators,
  but nothing says which functions are meant to be decorators or pipe stages: any
  function goes after `@` or `|>`, and a pipe stage could only map one piece to one
  piece, so a stage that hides some tokens (a mask) had nowhere to put "nothing".
- Output was split between `print`, `write` and `fs.write`/`fs.append`, with no way to
  print to stderr.
- A long-running producer (a file being tailed, a child process, a signal) is the same
  shape as a model's reply, and the language had no model for processes at all.

## Three kinds of function

Joe: "make keywords to prefix these functions so users know what they are (like
async)".

```jade
fn f(x) { ... }                 // an ordinary function
decorator fn tagged(body, tag = "note") { ... }
pipe fn mask(src, think = false) { for piece in src { ... yield piece } }
pipe fn numbers(n = 3) { ... yield i }      // a source: no stream parameter
async pipe fn tail(path = "") { ... }       // a source on its own task
async fn fetch(q) { ... }
```

`decorator` and `pipe` are keywords only in front of `fn` (and `pipe` after `async`),
so existing names `pipe` and `decorator` keep working.

### `decorator fn`

Joe: a decorator is "any function that only has one non keyword argument".

- Exactly one parameter without a default: the decorated value. Every other parameter
  has a default, and a caller names it: `@tagged(tag = "p")`.
- Only a `decorator fn` goes after `@`. Built-in decorators: the type names (`@int`,
  `@float`, ...) and `@public` on class members.
- A decorator's own arguments are keyword arguments. `@fence("p")` is refused with the
  fix, `@fence(tag = "p")`.
- It is still an ordinary function to call: `tagged(x, tag = "p")`.

### `pipe fn`

Joe: a pipe stage is a function with one non-keyword argument "and contain at least
one path to yielding an output"; strict: only a `pipe fn` follows `|>`.

- *A stage* has exactly one parameter without a default, the stream coming in, and
  reads it in one `for` loop: `for piece in src { ... }`. It yields what goes on, any
  number of values per piece, none included. Locals keep their values from piece to
  piece, so a stage can hold state ("inside `<think>`") without globals.
- *A source* has no parameter without a default. `numbers(n = 3)` heads a pipe.
- *A sink* is a stage that never yields; it may only be the last stage. `print` is the
  built-in sink.
- Only a `pipe fn` follows `|>`. `x |> shout` with a plain `fn shout` is refused with
  the fix. A stage's own arguments are keyword arguments: `x |> f(n = 3)`.
- `yield` is only legal in a `pipe fn`. A plain `fn` that yields is refused with the
  fix, `pipe fn`.
- Called as an ordinary function, `mask(xs)`, a pipe fn runs to the end and gives what
  it yielded as a stream, as a generator always has.

A stage reads its stream in one `for` loop at the top level of its body, and uses the
stream for nothing else. That is what lets the compiler fuse a chain into one loop
(below); a stage that needs the stream another way says so with an error.

### `async pipe fn`

Joe: "it is a pipe function but it should also be async ... handlers in C act as both".

- Calling one starts it on its own task at once, as an `async fn` call does, and gives
  a *handle*. The task runs ahead of its consumer into a bounded buffer and blocks when
  the buffer is full.
- `?h |> stages` attaches to the running output. One consumer at a time: a second `?`
  while one is attached raises `PipeBusy`. After the producer ends, `?h` gives nothing.
- A raise inside the producer is re-raised at the consumer's `?`, where the consumer
  reaches it.
- It is a source: an `async pipe fn` takes no stream parameter. (Default; a stage on its
  own task can come later.)
- The no-shared-mutation rule for tasks applies to it unchanged.
- Long-running producers do not count against `max_tasks()`.
- `h.stop()` cancels it: the producer's next `yield` raises `Cancelled` inside it, so its
  own `try` can clean up. Every producer still running when the program exits is
  cancelled the same way.

## `?` heads a pipe

Joe: "this can only occur at the beginning of a pipe, and you can ? any variable that
has been defined as a pipe functions output, and in particular any long running
process".

| `?x` where `x` is | does |
|---|---|
| a prompt | sends it to its model; streams the reply |
| a `let` bound to a pipe, `let s = numbers() \|> double` | runs that pipe now, fresh each time |
| a call to a source, `?numbers(n = 5)` | runs it |
| a handle from an `async pipe fn`, `sh.spawn` or `signals` | attaches to the running output |
| a stream already held | gives its values |

- `?x` at the head reads `x`. After `|>`, `?x` is a *tap* (below), which writes.
- A pipe with no stages is fine: `let r = ?p` waits for the whole reply, as today.
- *A `let` defers a pipe.* `let s = numbers() |> double` runs nothing; `?s` runs it,
  fused with whatever follows. A deferred pipe is used in the function that binds it;
  read any other way (printed, passed, returned) it runs to the end at that point and
  is its stream.
- A pipe written as a statement, `numbers() |> print`, runs, with or without `?`.

## Taps: `|> ?x`

Joe: "we write our output to buffer s first, then hide tokens and print. This syntax
will allow us to write and mask to multiple buffers and passthroughs in one line ...
?x does not drain the buffer at the same time".

```jade
let raw = ""
let clean = ""
?p |> ?raw |> promptkit.mask |> ?clean |> print
```

- Each piece is appended to `x` and passed on unchanged. `x` is written, never read,
  while the pipe runs, so nothing downstream loses a piece; after it, `raw` holds the
  whole raw reply and `clean` the masked one.
- `x` is a `str` variable, appended to (so `x = ""` first to start fresh), or a `File`
  from `fs.open`, written to: `?p |> ?log |> promptkit.mask |> print`.
- A tap passes pieces on, so it can't end a pipe: `?p |> ?x` alone is refused.
- A tap is `?x` alone: `|> ?int(x)` and the like are refused.
- A tap writes its variable, so a tap inside an `async fn` can't name a global.

## How a chain compiles

`?src |> f |> g |> print` compiles into one loop nest in the function that writes it,
with no threads, closures or buffers between stages: the source's body is lowered with
each `yield v` replaced by `f`'s loop body run on `v`, whose own yields run `g`'s, whose
yields run `print`'s. A tap is an append between two of them. Each stage keeps its own variables and its own `try` blocks (a
raise in `g` is not caught by a `try` in `src`); a `break` or `return` in a stage ends
that stage's input, and whatever upstream was doing is dropped. A pipe fn that pipes
itself is refused.

A handle's source is a loop over its buffer; a held stream's is a loop over its values.

## Processes and signals

- `sh.spawn(cmd)` starts a child process and gives a handle: `?proc |> print` streams its
  standard output, a line a piece. Every child is in the program's process group with
  `PR_SET_PDEATHSIG` on Linux, is reaped when it exits, and is sent SIGTERM, then SIGKILL
  after a second, by `proc.stop()` or when the program exits. A non-zero exit raises
  `ProcessFailed` at the consumer's `?` after the last line. Its output is tainted.
- `signals("INT", "TERM")` gives a handle whose pieces are the names of signals as they
  arrive. While a handle for a signal exists, the signal's default action (ending the
  program) is replaced by the handle; `stop()` puts it back. Built on a self-pipe, so it
  works on Linux and macOS.

## One `print`, like C

Joe: "everything should go through print if going to either command line IO, file IO,
etc.. I want one big print function with a bunch of flags"; "print should be a little
like c, where you can optionally change the buffer you are printing to".

```jade
print(x)                                   // io.stdout, then a newline
print(x, end = "")
print(err, to = io.stderr)
let log = fs.open("run.log", append = true)
print(line, to = log)
?p |> promptkit.mask |> print(to = log)    // a stream: each piece, then `end` once
log.close()
```

| flag | default | |
|---|---|---|
| `end` | `"\n"` | what follows the value; for a stream, what follows the last piece |
| `to` | `io.stdout` | `io.stdout`, `io.stderr`, or a `File` from `fs.open` |
| `flush` | `false` | write the destination's buffer out now |

- `io.stdout` is line-buffered on a terminal and block-buffered otherwise, `io.stderr`
  unbuffered, a `File` block-buffered, as C's are. Every buffer is flushed at exit and
  before the program reads standard input.
- As the last stage, `print` writes every piece as it arrives and flushes each one.
- `write` is removed, and so are `fs.write` and `fs.append`; `fs.write_bytes` and
  `fs.append_bytes` stay, for bytes. Each removed name is a compile error naming the fix.
- `fs.open(path, append = false)` follows `fs.write`'s trust rules: a tainted path is
  refused.

## promptkit

Joe: a "frontend language feature/package through dovata to decorate a prompt
definition with the chat template"; the system prompt is a decorator of its own; the
model is passed, and the same name decides the template and where the prompt goes.

```jade
use dovata::promptkit

let qwen = promptkit.model("qwen3-14b")

@promptkit.system_prompt(model = qwen)
prompt rules = "Be brief."

@promptkit.user(model = qwen)
prompt ask = "Explain PCIe lanes."

?(rules + ask) |> promptkit.mask |> print
```

- *At `dovata add`* dovata renders the model's Jinja template with marker messages and
  keeps a *turn format* in the plan: the BOS text, each role's prefix and suffix, the
  assistant's opening with thinking on and off, the end-of-turn text, the thinking
  tags, and what the template adds when a prompt has no system turn (SmolLM2's default
  system prompt). Checked on Qwen3 0.6B, Qwen3 30B-A3B and SmolLM2 360M. The Jinja
  environment moved from dovata-chat-template into dovata (feature `template`), which
  dovata-chat-template now uses. It renders a sample three-turn conversation both ways; a template that does not
  reduce to fixed pieces is recorded as such, and `promptkit` refuses that model at build
  with the reason.
- *At build* the compiler writes each model's turn format into the program. A
  decorator's work at run time is joining strings.
- `promptkit.model(name)` takes a literal; the model is part of the prompt's type, so
  `?` goes to that model, and joining prompts for two models is a compile error.
- `?` on a promptkit prompt adds the assistant's opening, thinking off unless the call
  says `think = true`: `@promptkit.user(model = qwen, think = true)`.
- `promptkit.turn(text, role = "user", model = qwen)` builds turns in a loop, for a whole
  conversation.
- *The reply is raw.* `?p` gives everything the model wrote, the thinking section and its
  tags and the end-of-turn marker included, and `?p |> print` streams every token.
- *`promptkit.mask(tokens = false, think = false)`* (Joe: masks "just shield the
  specific tokens from printing"; the sampling distribution does not change) is a `pipe
  fn` that drops the model's special tokens and the thinking section; `true` passes
  that part through. It reads the tags of the model the pipe's prompt went to. With a
  tap before it, one pipe keeps the raw reply and prints the clean one.
- A literal system prompt decorated with `system_prompt` is pinned in that model's KV
  cache, as a literal prompt start is today.

### As built

- `dovata::promptkit` is Jade (`compiler/src/dovata/promptkit.jde`): `model`, `decorator
  fn system_prompt`, `decorator fn user`, `turn`, `pipe fn mask`. The turn format's
  strings reach it through `__infer.data(3)` to `data(16)`, which the backend writes from
  the plan (`InferPlan.turns`).
- The checker types the builders (`check.rs`, `promptkit_call`): `promptkit.model("x")`
  is `Ty::Model("x")`; `user`, `system_prompt` and `turn` give `Ty::Prompt(Some(Kit {
  model, think }))`. `think =` must be a literal. `+` joins prompts for one model
  (thinking on if either side has it) and text into a prompt; two models, or a promptkit
  prompt and an undecorated one, is an error.
- The rewrite passes `__infer.kit(p)`, which MIR writes from `p`'s type (0 plain, 1
  thinking off, 2 on), to the prelude, whose `open_prompt` adds the BOS, the template's
  default system turn when the prompt has none, and the opening; a promptkit reply ends
  with the end-of-turn text when the model stopped on its own.
- `@pkg.name` is accepted as a decorator name, as `@pkg::name` was.
- Every model a program names must be held by dovata with a turn format; the build
  says which is not.
- Checked on Qwen3 0.6B: `?(rules + ask) |> ?raw |> promptkit.mask |> print` prints the
  answer and `raw` ends with `<|im_end|>`; with `think = true`, `raw` holds the
  `<think>` section and `mask(think = true)` shows it.

## Several models in one program

- Every model a program names with `promptkit.model` gets its own runtime: its plan, KV
  state, tokenizer, turn format, instance lock and, on NVIDIA, its kernels, in one GPU
  context.
- An undecorated prompt goes to the `jade.toml` model. A program that names models and
  has no `jade.toml` model refuses an undecorated `?p` at build.
- `dovata::kv` and `dovata::experts` take `model = m`; with one model they work as now.
- Each model's memory is what dovata already holds for it; one program holding two adds
  one GPU context, not two.

### Several models, as built

- *Routing.* After the first check, `rewrite::route` reads each dereference's prompt
  type: a promptkit prompt's call into the prelude goes to the prelude's copy for its
  model, namespaced `PRELUDE_ID - 1 - i`, whose `__infer.f` calls become
  `__infer@<model>.f`; `promptkit.mask` in that pipe gets `model =` the same model. The
  program's own copy is dropped when no dereference is left for it, and the program is
  checked again. A dereference that sees prompts for two models (a function's
  parameter) is a build error. Each copy pins its own model's shared start.
- *MIR.* `Op::Infer(f, model)`: `None` the program's own model, `Some(name)` a named
  one, `Some("*")` the slides a handler asks for, which are shared. `dovata::kv`,
  `dovata::experts` and promptkit's builders pass their `model` argument last to
  `__infer.kv`/`__infer.data`; MIR routes by its type, `Ty::Model(name)`.
- *Build.* `model_plans` reads the program's own plan when something runs on it, and
  each named model's (`from_dovata(Some(name))`).
- *Codegen.* `Cx.model` says which model's code is being written; `Cx::scoped` appends
  `.m<i>` to every `jade.infer.*` and `jade.cu.*` name for model `i > 0` (the reply
  length and slides stay shared), so each model gets its own globals, lock, kernels
  module and CUDA graph. `cuDevicePrimaryCtxRetain` gives every model the same primary
  context, so they share one GPU context. `jade.infer.init` runs once per model.
- Checked with qwen3-0.6b and smollm2-360m in one program: each answers in its own
  chat format with its own KV cache; an undecorated prompt goes to the jade.toml
  model beside a promptkit one.
- Known gaps: slides are shared across models but each model's runtime has its own
  lock, so two tasks sliding two models' caches at once could interleave; `kv.handle`
  handlers serve every model.

## What stops working

| Before | Now |
|---|---|
| `@f` with a plain `fn f` | `decorator fn f` |
| `@fence("p")` | `@fence(tag = "p")` |
| `x \|> f` with a plain `fn f` | `pipe fn f(src) { for x in src { yield ... } }` |
| `x \|> add(3)` | `x \|> add(n = 3)` |
| `fn g() { yield 1 }` | `pipe fn g() { yield 1 }` |
| `write(x)`, `?p \|> write` | `print(x, end = "")`, `?p \|> print` |
| `fs.write(p, s)`, `fs.append(p, s)` | `print(s, to = fs.open(p), end = "")`, with `append = true` |
| a pipe's value over one piece is the last stage's result | a pipe's value is a stream |

## Defaults chosen while designing

1. `decorator` and `pipe` are keywords only before `fn`.
2. A stage reads its stream in one top-level `for` loop and nowhere else.
3. An `async pipe fn` is a source only.
4. A `let` defers a pipe within its own function; read any other way it runs then.
5. Long-running producers are outside `max_tasks()`.
6. `?` on a promptkit prompt adds the assistant's opening; thinking off by default.
7. `fs.write`/`fs.append` removed; byte versions kept.
8. `print`'s `flush` defaults to false; a sink `print` flushes each piece.
9. A tap's target is a `str` (appended) or a `File`; it can't end a pipe.
