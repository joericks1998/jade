---
id: quickstart
title: Quick Start
sidebar_label: Quick Start
---

Create a file named `hello.jde`:

```jade
let x = 10
let y = 32
let answer = x + y
print(answer)
```

Run it:

```bash
jade run hello.jde
```

Output:

```
42
```

`jade run` also accepts the name of a script defined in `jade.toml`. With no argument at all, it runs the current project's entry file. See the [CLI Reference](cli#jade-run).

## A slightly bigger program

Here is `greet.jde`, which uses functions, f-strings, arrays, and a `for` loop:

```jade
fn greet(name) {
    return f"Hello, {name}!"
}

let people = ["Ada", "Grace", "Alan"]

for p in people {
    print(greet(p))
}
```

```bash
jade run greet.jde
```

```
Hello, Ada!
Hello, Grace!
Hello, Alan!
```

To type-check without running:

```bash
jade check greet.jde
```

```
greet.jde: ok
```

## Compiling to a binary

The same file compiles to a native executable. The result runs on its own, with no copy of `jade` installed:

```bash
jade build greet.jde -o greet
./greet
```

```
built: greet
Hello, Ada!
Hello, Grace!
Hello, Alan!
```

`jade run` compiles the same binary and runs it, so a program means the same thing under either one.

## Starting a project

Once a program outgrows a single file, `jade new` sets up a project for you:

```bash
jade new myapp
```

```
created: myapp/
  jade.toml
  main.jde
  .gitignore

Get started:
  cd myapp
  jade run
```

```bash
cd myapp
jade run
```

```
Hello from myapp!
```

`jade run` with no argument runs the entry file named in `jade.toml`. From here on, it is the only run command you need.

## Calling a model

This step is the reason Jade exists. A `prompt` is a value. The `?` operator sends it to the model. `toInt` around it reads an `int` from the reply, and raises if the reply holds none:

```jade
prompt p = "How many moons does Mars have? Reply with just the number."

let n = toInt(?p)
print(n + 1)
```

To show a reply as the model writes it, pipe it into `print`: `?p |> print` writes each piece as it arrives.

The model runs on your own machine, on an NVIDIA GPU under Linux or on an Apple Silicon Mac, from memory the dovata process holds. Before you try this program, install dovata, start it, and add a model:

```bash
curl -fsSL https://jadelang.org/dovata/install.sh | sh
dovata start
dovata add <model>
```

`<model>` is a GGUF file or a Hugging Face link. See [LLM Integration](llm) for the whole picture.
