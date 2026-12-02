---
id: functions
title: Functions
sidebar_label: Functions
---

You define a Jade function with `fn`. It takes zero or more parameters and returns a value in one of two ways: an explicit `return` statement, or an implicit return of the last bare expression in the body. Functions are first-class values, so you can pass one to another function or assign it to a variable.

## Overview

A function is a named, reusable block of statements. Write the `fn` keyword, then a name, then a parameter list in parentheses, then a body in braces. Calling a function runs its body in a new scope and produces a value.

There are two ways to return a value from a function:

- *Explicit return.* `return <expr>` exits at once and produces that value.
- *Implicit return.* If the last statement in the body is a bare expression, with no `return` keyword, Jade returns that expression's value for you.

If the body ends with neither a `return` statement nor a final bare expression, the function returns `nil`. A bare `return` with no expression also produces `nil`.

A function can also carry a keyword in front of `fn` that says what it is for: `decorator fn` for a function that goes after `@`, `pipe fn` for one that goes after `|>` or yields, and `async pipe fn` for a producer on its own thread. See [Three kinds of function](#three-kinds-of-function).

Functions are first-class values in Jade. A function definition binds the name to a `fn` value in the current scope, the same way `let` binds a name to an integer or a float. You can store that value in a variable, pass it as an argument, and call it through any expression that produces a function.

## Syntax

### Function Definition

```jade
fn <name>(<param>, <param>, ...) {
    <body statements>
    return <expr>
}
```

- `<name>` is an identifier naming the function. It binds the name in the enclosing scope.
- `<param>` is a parameter name, and you can list several separated by commas. Each becomes a local variable inside the body. A parameter may carry a default, written `<param> = <expr>`, which makes it optional at the call site.
- `<body statements>` is any sequence of statements. If the last one is a bare expression, its value is returned implicitly.
- `return <expr>` exits at once and produces the given value. A bare `return` produces `nil`.

### Function Call

```jade
<expr>(<arg>, <arg>, ...)
```

- `<expr>` is any expression that produces a function value.
- `<arg>` is an argument expression. Jade evaluates the arguments left to right, in the caller's scope.

## Basic Examples

### A function with two parameters

```jade
fn add(a, b) {
    return a + b
}

let sum = add(3, 4)
```

### Implicit return of the last expression

```jade
fn double(x) {
    x * 2
}

print(double(5))  // 10
```

The last statement is the bare expression `x * 2`. It is not a `let`, an `if`, or any other statement, so Jade returns its value. Writing `return x * 2` would mean the same thing.

### A function with no parameters

```jade
fn get_answer() {
    return 42
}

let answer = get_answer()
```

Write the empty parameter list `()` even when the function takes nothing.

### Default parameter values

A caller can leave out a parameter that has a default. Jade uses the default expression in its place.

```jade
fn greet(name, greeting = "Hello") {
    return greeting + ", " + name
}

print(greet("Joe"))         // Hello, Joe
print(greet("Joe", "Hi"))   // Hi, Joe
```

Parameters without a default stay required. Leaving one out is still an `ArityMismatch`.

### Chaining calls

```jade
fn square(x) {
    return x * x
}

let chained = add(square(2), square(3))
```

Calls nest freely. `square(2)` gives `4`, `square(3)` gives `9`, and `add(4, 9)` returns `13`.

## Advanced Examples

### Recursion, with factorial

```jade
fn factorial(n) {
    if (n == 0) {
        return 1
    }
    return n * factorial(n - 1)
}

let f5 = factorial(5)
```

A function can call itself. `factorial(5)` computes `5 * 4 * 3 * 2 * 1`, which is `120`. Mutual recursion works too, because Jade binds both definitions before either one is called.

### First-class and higher-order functions

```jade
fn double(x) {
    return x * 2
}

fn apply(f, x) {
    return f(x)
}

fn compose(f, g, x) {
    return f(g(x))
}

let f = double
let a = f(5)
let b = apply(double, 6)
let d = compose(double, double, 3)
```

Assigning `double` to `f` lets you call `f(5)`. `apply` takes a function as its first argument and calls it with the second. `compose(double, double, 3)` returns `12`.

### Fibonacci, with two recursive calls

```jade
fn fib(n) {
    if (n <= 1) {
        return n
    }
    return fib(n - 1) + fib(n - 2)
}

let fib10 = fib(10)
```

`fib(10)` returns `55`.

## Error Conditions

*When* Jade finds a failure matters, because only the runtime ones can be handled with `try` and `catch`. A compile-time error means `jade check` rejects the file, and nothing runs at all.

### Found at compile time

`jade check` reports these. They cannot be caught.

| Error | Trigger | Example |
|-------|---------|---------|
| `NotCallable` | Calling a non-function value | `let x = 5` then `let y = x(1)` |
| `UndefinedVariable` | Referencing a name not in scope | `fn f() { return z }` where `z` is not defined |
| `NestedFunction` | Defining a `fn` or `async fn` inside another function, or inside a closure body | `fn outer() { fn inner() { return 1 } return 2 }` |
| `ReturnOutsideFunction` | Using `return` at the top level | `return 1` |
| `YieldOutsideFunction` | Using `yield` at the top level | `yield 1` |
| `YieldAndReturn` | A function that yields also returns a value | `pipe fn g() { yield 1  return 2 }` |
| Yield in a plain `fn` | Only a `pipe fn` yields. The error names the fix, `pipe fn g(...)` | `fn g() { yield 1 }` |
| Function kind rules | A `decorator fn` or `pipe fn` that breaks its rules. See [Three kinds of function](#three-kinds-of-function) | `decorator fn d(a, b) { ... }` |

### Found at runtime

These happen while the program runs, so a `try` and `catch` can handle them.

| Error | Trigger | Example |
|-------|---------|---------|
| `ArityMismatch` | Wrong number of arguments | `fn add(a, b) { return a + b }` then `add(1)` |
| `UndefinedVariable` | A closure reads a name that was not a top-level variable | A closure written inside a function, reading that function's parameter. See the closure warning below |

:::note
Neither `fn` nor `async fn` may nest. Declare both at the top level. Until v1.3.3 the rule covered only `fn`, so a nested `async fn` parsed and ran. It then failed at run time when it tried to read the enclosing function's parameters, which it cannot see.
:::

## Built-in Functions

Jade has a small set of global built-in functions that are always in scope.

| Function | Signature | Description |
|----------|-----------|-------------|
| `print` | `print(value, end = "\n", to = io.stdout, flush = false)` | Writes `value`, then `end`, to standard output or the `File` given as `to`. Accepts any type. See [print](stdlib.md#print). |
| `len` | `len(value)` | Returns the length of a `str` (in characters), `array`, `dict`, `bytes`, stream, or `char` (always 1). |
| `input` | `input()` or `input(prompt)` | Reads one line from stdin and returns it as a `str`. With a `prompt`, it first prints that to stdout with no newline. Returns `""` at end of input. |
| `join` | `join(future, future, ...)` | Waits for several async calls at once and returns their results as an array, in argument order. See [Async / Await](async). |

```jade
// print, with and without the newline
print("hello")             // hello\n
print("hello", end = "")   // hello  (no newline)

// len on different types
let s = "jade"
print(len(s))        // 4

let arr = [1, 2, 3]
print(len(arr))      // 3

// input reads from stdin
let name = input("Enter your name: ")
print("Hello, " + name)

// input with no prompt
let line = input()
```

## Closures

A closure is an anonymous function written inline as `|params| body`. It captures a snapshot of the variables visible where you wrote it, so it can still read them when it is called later from somewhere else.

### Syntax

```jade
|<param>, <param>, ...| <expr>      // single-expression body
|<param>, <param>, ...| { <stmts> } // block body
|| <expr>                            // zero-parameter closure
```

### Basic examples

```jade
// Single-expression body, which returns the expression
let double = |x| x * 2
print(double(5))   // 10

// Multiple parameters
let add = |x, y| x + y
print(add(3, 4))   // 7

// Zero parameters
let greet = || "hello"
print(greet())   // hello
```

### Capturing outer variables

A closure captures a snapshot of the *top-level* variables that exist when you create it. It carries its own copy, so it can still read them after the surrounding code has moved on.

```jade
let multiplier = 3
let triple = |x| x * multiplier
print(triple(5))   // 15
```

:::warning
*A closure captures top-level variables only.* It cannot see the locals or the parameters of a function it was written inside. Reading one is an error at the moment the closure runs:

```jade
fn make_adder(n) {
    return |x| x + n     // 'n' is a parameter of make_adder
}
let add5 = make_adder(5)
print(add5(10))          // runtime error: undefined variable 'n'
```

So the closure-factory pattern does not work in Jade today. Pass the value in as an argument instead:

```jade
fn add(n, x) {
    return n + x
}
print(add(5, 10))   // 15
```
:::

### Block body

```jade
let abs_val = |x| {
    if (x < 0) {
        return -x
    }
    return x
}
print(abs_val(-7))   // 7
print(abs_val(4))    // 4
```

### Closures as arguments

Closures are first-class values, so you can pass one to a higher-order function:

```jade
fn apply(f, x) {
    return f(x)
}

let result = apply(|x| x * x, 6)   // 36
```

:::note
Jade reads `|` as the start of a closure only when it appears at the start of an expression. Everywhere else it stays the bitwise OR operator. The no-parameter form uses `||`, which never collides with logical OR, because logical OR only appears between two operands and never at the start of an expression.
:::

## Streams: functions that yield

A function whose body contains `yield` is a `pipe fn`, and called as an ordinary function it returns a *stream* instead of a single value. Every `yield` adds to the stream, the body runs all the way through, and the caller receives the finished result. Only a `pipe fn` may yield: a plain `fn` that yields is refused, and the error names the fix.

A `pipe fn` with no stream parameter is a *source*, so its parameters have defaults. A caller may still pass them, by position or by name.

```jade
pipe fn doubles(n = 0) {
    let i = 0
    while (i < n) {
        yield i * 2
        i = i + 1
    }
}

let s = doubles(4)
print(s)   // [0, 2, 4, 6]
```

### A stream is a buffer

That one fact answers most questions about streams. A stream holds all its values at once, so:

- `len(s)` gives the count.
- `s[0]` indexes it.
- `for x in s { … }` walks it, and walking it twice gives the same values twice. There is no "already consumed" error to learn.
- `print(s)` shows the contents.

```jade
let s = doubles(4)
print(len(s))   // 4
print(s[0])     // 0
print(s[3])     // 6

for x in s {
    print(x)
}
for x in s {
    print(x)    // same four values again
}
```

### Stopping early

A bare `return` stops a generator early. It carries no value.

```jade
pipe fn upto(limit = 0) {
    let i = 0
    while (true) {
        if (i >= limit) {
            return
        }
        yield i
        i = i + 1
    }
}

print(upto(3))   // [0, 1, 2]
```

:::warning
*A function that yields cannot also return a value.* Writing `return x` inside a generator asks it to be a stream producer and a plain function at the same time, which is a compile error:

```
a function that yields cannot also return a value — it produces a stream,
not a single value (a bare 'return' to stop early is fine)
```
:::

### Mixed types

Yields of different types widen into a mixed stream rather than failing, the same rule a mixed array literal follows.

```jade
pipe fn mixed() {
    yield 1
    yield "two"
}

print(mixed())   // [1, two]
```

:::note
`yield` needs a `pipe fn` to belong to. Jade rejects it at the top level for the same reason it rejects a top-level `return`: there is no stream for the value to join. In a plain `fn` it is refused with the fix, `pipe fn`.
:::

## Three kinds of function

A keyword in front of `fn` says what a function is for. `decorator` and `pipe` are keywords only there, so a variable or function named `pipe` or `decorator` still works.

```jade
fn f(x) { ... }                                        // an ordinary function
decorator fn tagged(body, tag = "note") { ... }        // goes after @
pipe fn mask(src, think = false) { for piece in src { ... } }   // a stage: goes after |>
pipe fn numbers(n = 3) { ... yield i }                 // a source: heads a pipe
async pipe fn tail(path) { ... }                       // a source on its own thread
async fn fetch(q) { ... }
```

Each is still an ordinary function to call: `tagged(x, tag = "p")` and `numbers(n = 5)` work like any call.

### `decorator fn`

A decorator has exactly one parameter without a default, the value it decorates. Every other parameter has a default.

```jade
decorator fn tagged(body, tag = "note") {
    return f"<{tag}>{body}</{tag}>"
}

@tagged(tag = "p")
let para = "hello"
print(para)                           // <p>hello</p>
print(tagged("called", tag = "b"))    // <b>called</b>
```

- Only a `decorator fn` goes after `@`. The built-in decorators are the type names and converters, `@int`, `@float`, `@toInt` and the rest, and `@public` on class members.
- A decorator's own arguments are keyword arguments. `@tagged("p")` is refused with the fix, `@tagged(tag = "p")`.
- A decorator can't be `async` and can't yield.

### `pipe fn`

A `pipe fn` yields, and is what goes in a [pipe](operators.md#pipe). It comes in three shapes:

- *A stage* has exactly one parameter without a default, the stream coming in, and reads it in one `for` loop at the top level of its body: `for piece in src { ... }`. It yields what goes on, any number of values per piece, none included. Its locals keep their values from piece to piece, so a stage can keep state without globals.
- *A source* has no parameter without a default. It heads a pipe: `numbers(n = 5) |> print`.
- *A sink* is a stage that never yields. It can only be the last stage. `print` is the built-in sink.

```jade
pipe fn count(to = 3) {
    let i = 1
    while (i <= to) {
        yield i
        i = i + 1
    }
}

pipe fn running_total(src) {
    let total = 0
    for x in src {
        total = total + x
        yield total
    }
}

pipe fn odd_only(src) {
    for x in src {
        if (x % 2 == 1) {
            yield x
        }
    }
}

pipe fn show(src, label = "") {
    for x in src {
        print(f"{label}{x}")
    }
}

count(to = 5) |> running_total |> odd_only |> show(label = "odd total: ")
// odd total: 1
// odd total: 3
// odd total: 15

print(count())                   // [1, 2, 3]
print(running_total([1, 2, 3]))  // [1, 3, 6]
```

- Only a `pipe fn` follows `|>`. A plain `fn` there is refused with the fix.
- A stage's own arguments are keyword arguments: `x |> show(label = "> ")`.
- A stage reads its stream in that one `for` loop and uses it nowhere else, which is what lets a chain compile into one loop. Reading it twice is refused.
- Called as an ordinary function, a `pipe fn` runs to the end and gives what it yielded as a stream.

### `async pipe fn`

Calling an `async pipe fn` starts it on its own thread at once, as an `async fn` call does, and gives a *handle*. `?h |> stages` attaches to its output. It is always a source, so its parameters are ordinary arguments, defaults or not. See [Handles](operators.md#handles-async-pipe-fn) for `?h`, `h.stop()`, `h.running()` and `PipeBusy`.

```jade
async pipe fn count(to) {
    let i = 1
    while (i <= to) {
        yield i
        i = i + 1
    }
}

let h = count(4)
?h |> print   // 1234
```

An `async pipe fn` that yields nothing is refused, since it has nothing to give a pipe.

A `for` loop reads a handle too, as the one consumer `?h` would be: `for x in h { ... }` takes each value as the producer sends it, `break` lets go of the handle early, and what the producer raised is raised at the loop's end.

#### Several sources

Several sources can head one pipe: `?a, ?b |> f`. Each source is a `?`, a prompt or a handle, and `f` must be an `async pipe fn` with exactly one positional parameter per source, since it reads them on a thread of its own. Each parameter arrives as a handle, which the body reads with an ordinary `for` loop, in whatever order it likes. A prompt's reply streams on a thread of its own, even when both prompts use the same model.

```jade
async pipe fn both(a, b, label = "") {
    for x in a {
        yield f"{label}A: {x}"
    }
    for y in b {
        yield f"{label}B: {y}"
    }
}

prompt color = "Name a color."
prompt fruit = "Name a fruit."
?color, ?fruit |> both(label = "> ") |> print
```

Keyword arguments configure the stage and are never sources, so `both(label = "> ")` still takes two. A body that reads all of `a` before `b`, as this one does, reads them one after the other; the producers still run at once, each up to its buffer. Several sources may head a pipe where a statement, a `let` or an assignment takes its value. In a call's arguments, `f(?a, ?b)` is two whole replies, as it always was.

### When the rules are broken

`jade check` refuses each of these, and the message names the fix.

| Program | Error |
|---------|-------|
| `fn g() { yield 1 }` | `'g' yields, so it is a pipe function: declare it pipe fn g(...)` |
| `fn double(x) { ... }` then `5 \|> double` | `'\|>' needs a pipe fn on its right, and 'double' is a plain fn: declare it pipe fn double(src) ...` |
| `fn shout(s) { ... }` then `@shout` | `'@shout' needs a decorator fn, and 'shout' is a plain fn: declare it decorator fn shout(value, ...)` |
| `@fence("p")` | `a decorator's own arguments are keyword arguments ...: write @fence(name = ...)` |
| `x \|> add(3)` | `a pipe stage's own arguments are keyword arguments ...: write add(name = ...)` |
| `decorator fn d(a, b) { ... }` | `decorator fn 'd' takes exactly one parameter without a default, the value it decorates ...` |
| `pipe fn p(a, b) { ... }` | `pipe fn 'p' takes at most one parameter without a default, the stream coming in ...` |
| a stage that reads its stream twice | `pipe fn 'twice' reads its stream 'src' in one for {piece} in src loop at the top of its body and uses it nowhere else ...` |
| `5 \|> show \|> double`, where `show` never yields | `'show' is a sink, which yields nothing, so it has to be the last stage` |
| `5 \|> numbers`, where `numbers` is a source | `'numbers' is a source, so it heads a pipe ...` |

## Decorators

A decorator is a `decorator fn` applied to a declaration. Write it on the line above, with a leading `@`. Decorators work on `fn`, `async fn`, `let`, and `prompt`.

On a `let`, `@f let x = v` means exactly `let x = f(v)`. The point is not to save characters. The wrapping sits above the declaration instead of around it, which keeps the value itself easy to read.

```jade
decorator fn shout(s) {
    return s.upper()
}

@shout
let greeting = "hello"

print(greeting)   // HELLO
```

### Decorators with arguments

A decorator may take its own arguments. Each has a default, and you name it after `@`. The decorated value goes in first, and the arguments you wrote follow it by name.

```jade
decorator fn fence(s, tag = "div") {
    return f"<{tag}>{s}</{tag}>"
}

@fence(tag = "note")
let body = "keep it short"

print(body)   // <note>keep it short</note>
```

### Stacking

Decorators stack. *The one written first is applied first*, so you write the outermost wrapper last. That is the reverse of Python's rule.

```jade
decorator fn a(s) { return s + "-a" }
decorator fn b(s) { return s + "-b" }

@a
@b
let x = "v"

print(x)   // v-a-b
```

### On a function

`@f fn g() { … }` defines `g`, then rebinds the name to `f(g)`. The decorator receives the function itself.

```jade
let registry = []

decorator fn register(f) {
    registry.push(f)
    return f
}

@register
fn inc(n) {
    return n + 1
}

print(len(registry))   // 1
print(inc(41))         // 42
```

:::note
A `fn` decorator that *wraps* the function, meaning it returns a closure that calls the original, does not work today. A closure cannot capture the decorator's own parameter. See the closure warning above. Decorators that register, tag, or inspect a function and hand it back unchanged work fine.
:::

### One trap

:::warning
*A decorator on a `struct` or an `extend` block is refused.* Both were removed in v1.4.0, because they ran under `jade run` and were skipped under `jade build`, so the two engines disagreed about what a program did. Call the function where you build the value instead.
:::
