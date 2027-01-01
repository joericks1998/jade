---
id: variables
title: Variables
sidebar_label: Variables
---

Use `const` at file scope and `let` inside functions. A class field with a default can use `let`. Writing `const` inside a class or function is a syntax error.

```jade
const x = 42

fn main() {
    let y = x + 1
    let z = x * y - 10
}
```

Variable names must start with a letter or underscore and may contain letters, digits, and underscores.

## Rules

- A variable can hold any Jade value. See [Types](types) for the full list.
- A variable may be referenced in any expression written after it.
- Referencing an undeclared name is a compile-time error. `jade check` catches it before the program runs, so no part of the program executes.
- Variables declared inside a function body are local to that call and are not visible outside.

## Blocks

A name first introduced inside an `if`, `while`, or `for` block cannot be used after the block ends:

```jade
if (true) {
    let inner = 9
}
print(inner)     // error: undefined variable 'inner'
```

A `let` inside a block that reuses an outer name binds a new variable for that block alone, which may have another type. The outer variable is left as it was:

```jade
let x = 1
if (true) {
    let x = 99
}
print(x)         // 1
```

To change the outer variable from inside a block, assign to it without `let`.

## Statements end at the line break

There is no statement separator to write. A statement ends where its line ends, and Jade fills in the break for you.

Jade rejects a semicolon you type yourself. Writing `let x = 1;` is a lexer error, not a harmless extra. Leave the line ending bare:

```jade
let x = 1
let y = 2
```

A line break inside `(` … `)` or `[` … `]` does not end a statement, so a long call or array can span several lines.

## Reassigning

Assignment without `let` changes a variable that already exists:

```jade
let count = 1
count = count + 1
print(count)        // 2
```

A second `let` on the same name in the same scope also works, and simply rebinds it. In both cases the new value must have the variable's type. Jade infers that type from the first value, and it never changes:

```jade
let value = "text"
value = 7           // refused by the build: type mismatch in assigning to 'value': str and int do not mix
```

## Decorators

A `let` may carry a decorator, which wraps the value in a function call. Only a [`decorator fn`](functions.md#decorator-fn) goes after `@`: one parameter without a default, the value it decorates, and a default for every other.

```jade
decorator fn shout(s) {
    return s.upper()
}

@shout
let greeting = "hello"     // same as: let greeting = shout("hello")

print(greeting)            // HELLO
```

The point is not to save keystrokes. The wrapper sits above the declaration instead of around it, which keeps the value itself easy to read.

A decorator may take its own arguments. They are keyword arguments, and the decorated value goes first:

```jade
decorator fn fence(s, tag = "div") {
    return f"<{tag}>{s}</{tag}>"
}

@fence(tag = "note")
let body = "keep it short"    // same as: let body = fence("keep it short", tag = "note")
```

`@fence("note")` is refused, and the error names the fix, `@fence(tag = ...)`. A plain `fn` after `@` is refused with the fix too, `decorator fn shout(value, ...)`.

Decorators stack, and the one written *first* is applied first:

```jade
@shout
@fence(tag = "p")
let loud = "hello"            // fence(shout("hello"), tag = "p")  →  <p>HELLO</p>
```

That is the same order `fn` decorators use, and the reverse of Python's.

A decorator from another package is named with a dot, or with `::` like an import:

```jade
@style.tagged
let body = "keep it short"

@promptkit.user(model = qwen)
prompt ask = "Explain PCIe lanes."
```

The same syntax works on a `prompt` declaration, which is where decorators are most useful. See [Prompts and Inference](llm.md#decorating-a-prompt).

## A `let` of a pipe is deferred

A `let` bound to a pipe runs nothing. The pipe runs when `?` heads a pipe with it, fresh each time:

```jade
let doubled = numbers() |> double
print("nothing made yet")
?doubled |> add(n = 10) |> print   // runs numbers() now
```

Read any other way, printed, passed or returned, it runs to the end at that point and is its stream. See [Pipe](operators.md#-heads-a-pipe).
