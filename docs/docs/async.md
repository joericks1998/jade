---
id: async
title: Async / Await
sidebar_label: Async / Await
---

Jade runs LLM calls concurrently through `async fn` definitions and `await` expressions. Several prompt dereferences can be in flight at once, so a program that sends several independent prompts finishes sooner.

## Overview

By default, a `?p` dereference waits until the model responds. Waiting on each of many independent prompts, one after another, wastes time. `async fn` lets you say that a function's body can be put off until later. The call returns a *future* right away, and the body runs alongside the rest of the program. You only ask for the result when you `await` it.

Async functions go to a real task runtime. Several async calls run at once, so waits on the model or the network overlap instead of stacking up end to end.

:::note
`?p` already waits for the model on its own. In a plain `fn` it blocks the thread, and in an `async fn` it suspends only that task. Either way, `?p` produces the reply, not a future. Do not write `await ?p`, which is a compile error reading `'await' needs a future, got str`. `await` is for the value an `async fn` call returns. See [LLM Integration](llm) for the full rule.
:::

## Defining an `async fn`

Put `async` in front of `fn` to mark a function as asynchronous. The rest of the syntax matches a regular function.

```jade
async fn <name>(<params>) {
    <body>
    return <expr>
}
```

Calling an `async fn` does *not* run its body right away. It returns a *future*, which stands for a computation still in progress. The body starts running in the background at once.

```jade
async fn fetch(q) {
    prompt p = q
    return ?p
}

// Both calls start at once, and the bodies run concurrently.
let a = fetch("What is the capital of France?")
let b = fetch("What is the capital of Germany?")

// await waits here, but only until each result is ready.
print(await a)   // Paris
print(await b)   // Berlin
```

:::warning
Declare `async fn` at the top level. Nesting one is a compile error reading `function definitions cannot be nested`, exactly as it is for `fn`. Before v1.3.3 it parsed and then failed at run time, because the inner function cannot see the outer one's parameters.
:::

## The `await` Expression

`await` is a prefix expression. It waits until the future finishes, then produces the future's value.

```jade
let result = await <expr>
```

`<expr>` must produce a future, which means the return value of an `async fn` call. `await 5` fails at compile time with `'await' needs a future, got int`, and so does `await x` on a parameter that a call passes something other than a future. Awaiting a future that has finished gives its value again, as often as you ask.

### Prompts inside an async function

A `?p` dereference inside an `async fn` suspends only that task while it waits for the model. Other tasks keep running. No `await` is involved.

```jade
async fn summarize(text) {
    prompt p = "Summarize in one sentence: " + text
    return ?p
}
```

Prompts on the same model that run at once share its steps: each step generates a token of every reply in flight, reading the model's weights once for all of them, so a fan-out of eight prompts finishes in a fraction of eight times one. See [dovata](dovata).

### Awaiting at the top level

`await` can also appear at the top level, to collect results from async calls you started earlier.

```jade
let t1 = summarize("The quick brown fox...")
let t2 = summarize("Four score and seven years...")

let s1 = await t1
let s2 = await t2
print(s1)
print(s2)
```

## Concurrency Model

Jade's async model follows one simple rule. Calling an `async fn` starts the work, and `await` collects the result. Keeping the two steps separate is what lets the work overlap.

- *Call phase.* The `async fn` body goes to the task runtime, and the call expression returns a future right away.
- *Concurrent phase.* The caller keeps running, starting more async calls or computing other values, while the async bodies work in the background.
- *Await phase.* `await future` pauses the caller until that one task finishes, then gives back its value.

## How many tasks run at once

A task is a real operating system thread, so something has to bound how many exist. That bound is one number, and a program can read it and change it.

```jade
print(max_tasks())        // 32, the default

set_max_tasks(8)
print(max_tasks())        // 8
```

The default is 32 on every machine. A task usually spends its time waiting on a model or a socket rather than using a core, so the number is not tied to how many cores you have, and a fan-out takes the same number of waves on a laptop as on a build server.

`set_max_tasks` answers with the value that actually took effect, because a request outside `1` to `512` is clamped rather than refused.

```jade
print(set_max_tasks(9999))   // 512
print(set_max_tasks(0))      // 1
```

Raising the limit is worth it when your tasks mostly wait. Sixteen requests against a slow server finish in one wave at the default and in two waves at `set_max_tasks(8)`. Lowering it is worth it when a service you call cannot take the load, which is what the number is really for.

A task that is waiting inside `await` does not count against the limit, so a task that awaits another cannot deadlock against it even at `set_max_tasks(1)`.

## No shared mutation

Tasks in Jade run on a *shared heap*, so two tasks can see the same array or the same struct. That makes passing data around cheap, and it also makes a data race possible. The compiler refuses the race outright.

*A task may not mutate anything it did not create.* Jade checks the rule at compile time, before your program runs. Here is what it covers:

| What a task does | Verdict |
|------------------|---------|
| Assigns to a top-level variable | Rejected |
| Assigns to a field of a class instance passed in | Rejected |
| Assigns into an array or dict passed in | Rejected |
| Calls a mutating method (`push`, `pop`, `insert`, `remove`, `clear`, `sort`, `reverse`, `extend`, `set`, `update`) on a collection passed in | Rejected |
| Reads anything | Fine |
| Mutates something it allocated itself | Fine |

The check follows calls, so hiding the mutation inside an ordinary helper does not get around it.

```jade
let counter = 0

async fn bump() {
    counter = counter + 1
    return counter
}

let r = join(bump(), bump())
```

That program does not compile. The error names the task, the offending line, and the fix:

```
compile error: [3:5] async function 'bump' writes to the global `counter`
  tasks run concurrently on a shared heap, so this is a data race
  help: pass the value in as a parameter and return the result instead
```

Take the help line literally, because it describes the whole design. Values go in as parameters and results come back through the future. The answer then no longer depends on which task happened to run first.

```jade
async fn bump(n) {
    return n + 1
}

let results = join(bump(0), bump(10), bump(100))
print(results[0])   // 1
print(results[1])   // 11
print(results[2])   // 101
```

A task may freely mutate anything it allocated itself, because nothing else can see it:

```jade
async fn build(n) {
    let out = []
    out.push(n)
    out.push(n * 2)
    return out
}

print(await build(3))   // [3, 6]
```

## Common Patterns

### Fan out: send several prompts, then collect every result

```jade
async fn ask(q) {
    prompt p = q
    return ?p
}

let r1 = ask("Name a red fruit.")
let r2 = ask("Name a blue fruit.")
let r3 = ask("Name a green fruit.")

print(await r1)
print(await r2)
print(await r3)
```

All three prompts are sent before the program reaches any `await`. It then waits for each one in the order you collect them, but the LLM calls themselves run in parallel.

### Collecting many results with `join`

`join` waits for several futures at once and returns their results as an array, in argument order. Every task is already running by the time you call `join`, so `join` collects results rather than starting work.

```jade
async fn square(n) {
    return n * n
}

let squares = join(square(2), square(3), square(4))
print(squares[0])   // 4
print(squares[1])   // 9
print(squares[2])   // 16
```

`join` takes any number of futures. A future passed to `join` can still be awaited afterwards, and gives the same value.

If one task raises, `join` passes that exception on to the call site. The other tasks are *not* cancelled, and they run to completion.

```jade
class TaskError {
    @public message
}

async fn safe(n) { return n }
async fn fail()  { raise TaskError { message: "task failed" } }

try {
    let results = join(safe(1), fail(), safe(3))
} catch TaskError e {
    print(e.message)   // task failed
}
```

`join(..., settle = true)` raises nothing and gives one result per task instead, with fields `ok`, `value` and `error`, so the tasks that worked are not lost with the one that failed:

```jade
let results = join(safe(1), fail(), safe(3), settle = true)
for r in results {
    if (r["ok"]) {
        print(r["value"])          // 1, then 3
    } else {
        let err = r["error"]
        if (err != nil) {
            print(err.message)     // task failed
        }
    }
}
```

### Waiting without blocking

`f.ready()` says whether a future has finished, without waiting for it. `wait([a, b])` blocks until one of the futures it is given has finished and returns the lowest index of a finished one. `time.after(secs)` is a future that finishes after `secs` seconds, so a deadline is one more member of the list. `f.cancel()` stops the waiting, not the work: a later `await f` raises `awaiting a cancelled task`. A task that should stop early checks `cancelled()` itself.

```jade
use std::time

async fn slow(secs, label) {
    time.sleep(secs)
    return label
}

let job = slow(5.0, "never")
print(wait([job, time.after(0.1)]))   // 1: the deadline came first
job.cancel()
try {
    await job
} catch e {
    print(e.message)                  // awaiting a cancelled task
}
```

### Async with typed dereference

```jade
async fn count_words(sentence) {
    prompt p = "How many words in: " + sentence + "? Reply with only the number."
    return toInt(?p)
}

let n = count_words("The quick brown fox")
print(await n)   // integer word count
```

A typed dereference such as `toInt(?p)` or `toBool(?p)` works inside an async function.

### Passing futures to functions

A future is a first-class value. You can pass it to another function, store it in a variable, or return it from a function.

```jade
async fn get(q) {
    prompt p = q
    return ?p
}

fn print_result(future) {
    print(await future)
}

let f = get("What year did WWII end?")
print_result(f)
```

A future can also live in an array, and you do not have to `await` in the order the tasks started:

```jade
async fn work(n) {
    return n * 2
}

let fs = [work(1), work(2), work(3)]
print(await fs[2])   // 6
print(await fs[0])   // 2
```

Printing a future is allowed. It shows as `<future>`, because it has no meaningful text form until it finishes.

## Error Reference

| Error | When | Cause |
|-------|------|-------|
| `'await' needs a future, got …` | Compile time | `await` applied to a value that is not a future, including `await ?p` |
| `SharedMutation` | Compile time | An `async fn` mutates state it did not create. See [No shared mutation](#no-shared-mutation). |
| `max_tasks() takes 0 arguments, got …`, `set_max_tasks() takes 1 argument, got …` | Compile time | `max_tasks()` was given an argument, or `set_max_tasks` was given none or more than one |
| `awaiting a cancelled task` | Runtime | `await` on a future after its `cancel()` |
| `the model's reply holds no number: …` | Runtime | Inside an async task, `toInt(?p)` or `toFloat(?p)` got a reply with no number in it. The same rule applies in synchronous code. See [LLM Integration](llm.md#typed-dereference) |

An exception raised inside an async function travels out through `await`, and ordinary `try` and `catch` handle it:

```jade
class TaskError {
    @public message
}

async fn risky(n) {
    if (n < 0) {
        raise TaskError { message: "negative input" }
    }
    return n * 10
}

try {
    let r = await risky(-1)
} catch TaskError e {
    print(e.message)   // negative input
}
```

## Related Pages

- [Functions](functions) covers regular `fn` syntax, closures, and first-class functions.
- [LLM Integration](llm) covers `prompt` declarations, the `?` dereference, typed coercion, and configuration.
- [Exceptions](exceptions) covers how runtime errors surface and how to handle them.
