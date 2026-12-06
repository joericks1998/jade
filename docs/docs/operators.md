---
id: operators
title: Operators
sidebar_label: Operators
---

## Arithmetic

| Operator | Name | Example | Result |
|----------|------|---------|--------|
| `+` | Addition | `3 + 4` | `7` |
| `-` | Subtraction | `10 - 3` | `7` |
| `*` | Multiplication | `3 * 4` | `12` |
| `/` | Division | `10 / 4` | `2` |
| `%` | Remainder | `10 % 3` | `1` |
| `-` | Unary negation | `-5` | `-5` |

Two ints divide to an int, truncated toward zero, so `10 / 4` is `2` and `-7 / 2` is `-3`. If either side is a float, the result is a float, so `10 / 4.0` is `2.5`.

`%` takes its sign from the left operand, the same as C. So `-7 % 2` is `-1` and `7 % -2` is `1`.

Integer arithmetic is checked. A result outside the 64-bit `int` range raises `integer overflow` rather than wrapping around.

## Bitwise

| Operator | Name | Example | Result |
|----------|------|---------|--------|
| `&` | Bitwise AND | `6 & 3` | `2` |
| `\|` | Bitwise OR | `5 \| 2` | `7` |
| `^` | Bitwise XOR | `7 ^ 3` | `4` |
| `~` | Bitwise NOT (unary) | `~0` | `-1` |
| `<<` | Left shift | `1 << 4` | `16` |
| `>>` | Right shift | `64 >> 2` | `16` |

## Logical

| Operator | Name | Example | Result |
|----------|------|---------|--------|
| `&&` or `and` | Logical AND (short-circuit) | `true && false` | `false` |
| `\|\|` or `or` | Logical OR (short-circuit) | `false \|\| true` | `true` |
| `!` or `not` | Logical NOT (unary) | `!true` | `false` |

`&&` and `||` short-circuit. If the left operand already decides the answer, the right operand is never evaluated. Both operands must be `bool`, and mixing types is a type error.

The word forms are exact aliases of the symbols, not separate operators. `a and b` and `a && b` compile to the same thing and bind at the same level. Pick one style and stay with it.

## Comparison

| Operator | Name | Example | Result |
|----------|------|---------|--------|
| `==` | Equal | `3 == 3` | `true` |
| `!=` | Not equal | `3 != 4` | `true` |
| `<` | Less than | `1 < 2` | `true` |
| `>` | Greater than | `2 > 1` | `true` |
| `<=` | Less than or equal | `2 <= 2` | `true` |
| `>=` | Greater than or equal | `3 >= 2` | `true` |

Equality, meaning `==` and `!=`, requires both operands to be the same type. Mixing `int` and `float` is a type error that `jade check` catches. The one exception is `char` against `str`, explained in [Types](types#the-one-exception-char-and-str).

Ordering, meaning `<`, `>`, `<=`, and `>=`, works on five combinations: two ints, two floats, an int against a float, two bools where `false` sorts below `true`, and two strings compared character by character. Anything else is a type error.

Comparisons do not chain. `1 < 2 < 3` groups as `(1 < 2) < 3`, which compares a `bool` to an `int` and fails. Write `1 < 2 && 2 < 3` instead.

## Membership

| Operator | Name | Example | Result |
|----------|------|---------|--------|
| `in` | Contains | `2 in [1, 2]` | `true` |
| `not in` | Does not contain | `3 not in [1, 2]` | `true` |

`in` works on three kinds of value. On an array it asks whether any element equals the value. On a string it asks whether the text is a substring. On a dict it asks whether the text is a key, never a value. It always produces a `bool`. The value must have the elements' type, or the keys' type for a dict: `"x" in [1, 2]` is a type error.

```jade
print(2 in [1, 2, 3])            // true
print("ell" in "hello")          // true
print("name" in {"name": 1})     // true
print("x" not in {"name": 1})    // true
```

## Pipe

| Operator | Name | Description |
|----------|------|-------------|
| `\|>` | Pipe | Send each piece of the left-hand value through the `pipe fn` on the right, as each piece arrives |

A pipe listens to a value as it arrives. `x |> f` runs `f` on each piece of `x` as it comes. A call such as `f(x)` waits for all of `x` and calls `f` once.

Only a [`pipe fn`](functions.md#three-kinds-of-function) goes after `|>`. A stage takes the stream coming in as its one parameter without a default, reads it in one `for` loop, and yields what goes on. Its own arguments are keyword arguments, because the stream is its one positional argument: write `x |> add(n = 3)`, not `x |> add(3)`.

```jade
pipe fn double(src) {
    for x in src {
        yield x * 2
    }
}

pipe fn add(src, n = 0) {
    for x in src {
        yield x + n
    }
}

print(5 |> double)             // [10]
print(3 |> double |> double)   // [12], left to right
print(5 |> add(n = 3))         // [8]
"hello" |> print               // hello
(2 + 3) |> double |> print     // 10
```

A pipe's value is a stream of what its last stage yielded, so `5 |> double` is `[10]`, not `10`. `print` is the built-in sink: as the last stage it writes each piece as it arrives, with nothing between pieces, then its `end` once.

### Sources, stages and sinks

| Kind | What it is | Where it goes |
|------|------------|---------------|
| Source | A `pipe fn` with no parameter without a default, such as `pipe fn numbers(n = 3)` | At the head: `numbers(n = 5) \|> print` |
| Stage | A `pipe fn` with one parameter without a default, the stream | After `\|>` |
| Sink | A stage that never yields, and `print` | Last. Nothing can follow it |

A stage may yield any number of values per piece, none included, and its locals keep their values from piece to piece. A source can't follow `|>`, and an `async pipe fn` is a source, except as the first stage of a pipe with [several sources](#several-sources).

### What a piece is

| Source | Its pieces |
|--------|------------|
| A call to a `pipe fn` source | Each value, at the moment it is yielded |
| A stream already held, such as a variable | Each value, one after another |
| A prompt dereference, `?p` | The reply's text, a piece at a time, as the model writes it |
| A handle, `?h` | Each value its producer yields, as it arrives. See [Handles](#handles-async-pipe-fn) |
| Anything else, arrays included | The whole value, once |

A chain is one pipe: each piece goes through every stage before the next piece is made.

```jade
pipe fn numbers() {
    print("making 1")
    yield 1
    print("making 2")
    yield 2
}

numbers() |> double |> print(end = " done\n")   // making 1, 2, making 2, 4 done
print(numbers())                                // making 1, making 2, [1, 2]
?p |> print                                     // the reply, as the model writes it
```

A pipe written as a statement runs to the end. A stage's arguments are worked out when the pipe runs. A raise in a stage stops the pipe, and the source with it. The source's own `try` does not catch the raise; it arrives where the pipe is written. A `break` or `return` in a stage ends that stage's input, and the source stops there.

### A chain is one loop

`src |> f |> g |> print` compiles into one loop nest in the function that writes it, with no threads, closures or buffers between stages. The source's body runs with each `yield v` replaced by `f`'s loop body run on `v`, whose own yields run `g`'s, and so on. Each stage keeps its own variables and its own `try` blocks.

That is why a stage reads its stream in one `for` loop at the top level of its body and uses it nowhere else. A stage that reads it twice, or passes it on, is refused. A `pipe fn` that pipes itself is refused too.

### `?` heads a pipe

`?x` at the head of a pipe reads `x`:

| `?x` where `x` is | does |
|---|---|
| a prompt | sends it to its model and streams the reply |
| a `let` bound to a pipe, `let s = numbers() \|> double` | runs that pipe now, fresh each time |
| a call to a source, `?numbers(n = 5)` | runs it |
| a handle from an `async pipe fn`, `sh.spawn` or `sh.signals` | attaches to the running output |
| a stream already held | gives its values |

A pipe with no stages is fine: `let r = ?p` waits for the whole reply. A `for` loop reads a handle too, `for x in h`, taking each value as the producer sends it; `break` lets go early, and what the producer raised is raised when the loop ends. A pipe written as a statement, `numbers() |> print`, runs with or without `?`.

*A `let` defers a pipe.* `let s = numbers() |> double` runs nothing. `?s` runs it, fused with whatever follows, and each `?s` runs it again. Read any other way, printed, passed or returned, it runs to the end at that point and is its stream.

```jade
let doubled = numbers() |> double
print("nothing made yet")
?doubled |> add(n = 10) |> print   // making 1, 12, making 2, 14
print(doubled)                     // making 1, making 2, [2, 4]
```

### Taps: `|> ?x`

After `|>`, `?x` is a *tap*. Each piece is appended to `x` and passed on unchanged, so one pipe can keep the raw stream and go on to filter it.

```jade
pipe fn words() {
    yield "a"
    yield "<x>"
    yield "b"
}

pipe fn hide(src) {
    for w in src {
        if (w != "<x>") { yield w }
    }
}

let raw = ""
let clean = ""
words() |> ?raw |> hide |> ?clean |> print
// raw holds "a<x>b", clean holds "ab"
```

- `x` is a `str` variable, appended to, so set it to `""` first to start fresh. It may also be a `File` from [`fs.open`](stdlib.md#stdfs), and each piece is written to it.
- `x` is written, never read, while the pipe runs, so nothing downstream loses a piece.
- A tap passes pieces on, so it can't end a pipe. `words() |> ?raw` alone is refused.
- A tap is `?x` alone. `|> ?int(x)` and the like are refused.
- A tap writes its variable, so a tap inside an `async fn` can't name a global.

### Handles: `async pipe fn`

Calling an `async pipe fn` starts it on its own thread at once and gives a *handle*. The producer runs ahead into a bounded buffer and waits when the buffer is full. `?h` attaches to its output. An `async pipe fn` is always a source, so its parameters are ordinary arguments: `count(4)`.

```jade
async pipe fn count(to) {
    let i = 1
    while (i <= to) {
        yield i
        i = i + 1
    }
}

pipe fn first(src, n = 1) {
    let k = 0
    for x in src {
        yield x
        k = k + 1
        if (k == n) { break }
    }
}

let h = count(4)
?h |> add(n = 10) |> print   // 11121314
?h |> print                  // nothing: the producer has finished

let big = count(1000000)
?big |> first(n = 3) |> print   // 123
print(big.running())            // true
big.stop()

print(?count(3))                // [1, 2, 3]: with no stages, `?` waits for everything
```

- One consumer at a time. A second `?h` while one is attached raises `PipeBusy`. After the producer ends, `?h` gives nothing.
- A raise inside the producer is raised again at the consumer's `?`, after the values before it.
- `h.running()` says whether the producer is still going. `h.stop()` cancels it: its next `yield` raises `Cancelled` inside it, so its own `try` can clean up. Every producer still running when the program exits is stopped the same way.
- A stage that stops early, with `break`, lets go of the handle. The producer keeps running until it ends or is stopped.
- Long-running producers do not count against `max_tasks()`, and the rule against writing shared state from a task applies to them unchanged.

[`sh.spawn`](stdlib.md#stdsh) and `sh.signals` give handles the same way.

### Several sources

Several sources can head one pipe: `?a, ?b |> f`. Each source is a prompt or a handle. The first stage must be an `async pipe fn` with one positional parameter per source, and each arrives as a handle, which it reads with ordinary `for` loops in whatever order it likes. Each source runs on a thread of its own, so two prompts' replies stream at once, even on the same model. Keyword arguments configure the stage and are never sources.

```jade
async pipe fn count(to) {
    let i = 1
    while (i <= to) {
        yield i
        i = i + 1
    }
}

async pipe fn pair(a, b, sep = "-") {
    for x in a {
        yield f"a{x}{sep}"
    }
    for y in b {
        yield f"b{y}{sep}"
    }
}

let low = count(2)
let high = count(3)
?low, ?high |> pair(sep = " ") |> print   // a1 a2 b1 b2 b3
```

### What a stage can't be

Anything after `|>` other than a `pipe fn` stage, `print` or a tap is refused when the program is checked, and the error names the fix. A plain `fn` is refused with `declare it pipe fn double(src)`, and `5 |> 3` names what it found.

To shape a whole reply, call the converter or class around the dereference instead of piping it: `toInt(?p)`, `City(?p)`. Piping one straight after `?p`, as in `?p |> toInt`, would run it on each piece of the reply, so the build refuses it and names the call to write. See [LLM Integration](llm.md#typed-dereference).

A grammar is the other way round: it shapes how the model writes, so it is a stage, straight after `?p`, as in `?p |> YesNo |> print`, and never a call. See [Constraining with a Grammar](llm.md#constraining-with-a-grammar).

```jade
prompt p = "What is 21 + 21? Respond with only the number."

toInt(?p) |> double |> print    // ask for an int, then double it
```

Pipes are left-associative and bind more loosely than every other operator. So the whole expression to the left of `|>` is worked out first.

## Precedence

Operators bind from tightest to loosest in this order:

1. Unary: `~`, `!`, `-`
2. Multiplicative: `*`, `/`, `%`
3. Additive: `+`, `-`
4. Shifts: `<<`, `>>`
5. Bitwise AND: `&`
6. Bitwise XOR: `^`
7. Bitwise OR: `|`
8. Comparison and membership: `==`, `!=`, `<`, `>`, `<=`, `>=`, `in`, `not in`
9. Logical AND: `&&` / `and`
10. Logical OR: `||` / `or`
11. Pipe: `|>`, the loosest of all. The entire left expression becomes the piped value.

Note that comparison binds *more loosely* than the bitwise operators, which is the opposite of C. So `1 << 2 & 15` groups as `(1 << 2) & 15`, and `a & b == c` groups as `(a & b) == c`.

```jade
let x = 2 + 3 * 4
let y = 1 << 2 & 15
let z = 1 < 2 && 3 > 0
```

## When an operator fails

Operator failures divide into two groups by when Jade finds them. The split matters, because only one group can be caught with `try`.

*Caught by `jade check`, before anything runs.* These are type errors. The program never starts, so it produces no output at all.

- Mismatched operands: `1 + true`, `1.0 & 2`
- Cross-type equality: `1 == 1.0`
- Non-bool logic: `1 && true`
- A pipe stage that is not a `pipe fn`: `5 |> 3`, or a plain `fn`
- A positional stage argument: `x |> add(3)`

*Raised while the program runs.* These depend on values rather than types, so the checker cannot see them coming. You can catch each one with `try` and `catch`.

- Division by zero: `x / 0`
- Remainder by zero: `x % 0`
- Invalid shift amount, negative or ≥ 64: `1 << 64`
- Integer overflow: a result outside the 64-bit `int` range
- Index out of bounds: `[1, 2][5]`
- A missing dict key: `d["nope"]`

