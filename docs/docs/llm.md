---
id: llm
title: LLM Integration
sidebar_label: LLM Integration
---

Jade treats LLM access as part of the language. A `prompt` declaration names a prompt string. The `?` operator sends that string to the model and returns the response. A converter around the dereference, such as `toInt(?p)`, says what type the response must give, and Jade reads that value out of the reply. A pipe after it, `?p |> f`, sends each piece of the reply through the `pipe fn` `f` as the model writes it. [`dovata::promptkit`](#promptkit-the-models-chat-format) wraps prompts in the model's own chat format.

## Declaring a Prompt

Use the `prompt` keyword to bind a prompt string to a name. The right side is any expression that produces a `str`.

```jade
prompt p = "What is the capital of France?"
```

A `prompt` binding holds the prompt text and does not call the model. The call happens only when you dereference the variable with `?`.

```jade
let question = "What is 2 + 2?"
prompt p = question
```

### A prompt has one owner

A prompt owns its conversation, and the cache the model keeps for it, so it moves rather than copies, as a `String` does in Rust. Binding it to a second name, passing it to a function, returning it, or storing it in an array, dict or object moves it, and using the old name afterwards is a compile error:

```jade
prompt p = "Name a color."
prompt q = p     // p's prompt moves into q
print(?p)        // error: prompt 'p' is used after it moved into q
```

Reading a prompt doesn't move it: `?p` in any form, `p + "more"` (which makes a new prompt), an f-string, or a builtin such as `print(p)`. To keep both, build the second one from the first's text: `prompt q = p + ""`. Giving a moved name a new prompt, `p = prompt "..."`, makes it usable again.

The cache is real: each prompt owns a sequence of KV cache pages, which hold its conversation between replies and are freed with it. Asking `?p` again reads only its reply, even after other prompts ran on the same model, and the usual chat loop extends the same pages in place, reading only the new turn:

```jade
prompt chat = "User: Name a fruit.\nAssistant:"
while (true) {
    let r = ?chat
    print(r)
    chat = chat + r + "\nUser: " + input("> ") + "\nAssistant:"
}
```

Assigning a prompt variable keeps its pages, whatever the new text, and the model keeps only the cells whose tokens still match. A string dereferenced as it is, `?("...")`, has a sequence for that reply alone, which starts from whole pages another holds with the same tokens. See [dovata](dovata.md#what-a-prompt-reads-again-and-what-stays).

The check follows control flow. A prompt moved on one branch of an `if` counts as moved after it, and one moved inside a loop is moved on the loop's next turn. A top-level prompt that a function reads can't move at all, since the function might run after the move.

Only prompts move. Every other value keeps ordinary assignment: strings, arrays, dicts and objects are reference-counted, so `let b = a` never copies their memory.

## Decorating a Prompt

Getting useful work out of a model usually means wrapping the instruction in tags the model recognises. Writing that wrapper around every prompt buries the one part that actually differs between them:

```jade
prompt summarize = "<instructions>\nSummarize the document in one sentence.\n</instructions>"
prompt extract   = "<instructions>\nList every date you find.\n</instructions>"
```

A decorator moves the wrapper above the line, so the prompt still reads as the text it really is. It is a `decorator fn`: one parameter without a default, the text it wraps.

```jade
decorator fn instructions(body) {
    return f"<instructions>\n{body}\n</instructions>"
}

@instructions
prompt summarize = "Summarize the document in one sentence."

@instructions
prompt extract = "List every date you find."
```

`@instructions prompt p = "..."` means exactly `prompt p = instructions("...")`. The decorator wraps the *text*, at the moment the prompt is built, not at the dereference. Two things follow:

- `?p` still means exactly one thing: send this prompt. Nothing hidden happens at the call.
- The framing travels with the value. A prompt handed to another file arrives already framed, instead of being framed again by whoever dereferences it.

Decorators take keyword arguments and stack the same way they do on a `let`, and the first one you write is applied first. See [Variables](variables.md#decorators) for the full rules, and [promptkit](#promptkit-the-models-chat-format) for the decorators that wrap a prompt in the model's chat format.

To see exactly what a decorator produced, print the prompt: `print(p)` shows its text.

## Untyped dereference, written `?p`

Putting `?` in front of a prompt variable sends the prompt to its model and returns the raw response as a `str`.

```jade
prompt p = "Say exactly: Hello from Jade!"
let response = ?p
print(response)
```

Each `?` dereference is an *independent, stateless request*. The language sends that prompt alone, with no conversation history. Carrying context between calls is your program's job, so build the earlier turns into the prompt string yourself.

A prompt and its reply can be as long as the model was trained for, up to 299,520 tokens, or the `--ctx` it was added with. One that is longer stops at once and raises `ContextFull`, one the machine has no memory for raises `OutOfMemory`, or either runs the handler the program installed with [`dovata::kv`](dovata).

```jade
prompt p1 = "My name is Alice. What is 2 + 2?"
let _ = ?p1

// p2 does NOT see p1. Include the context you need in the prompt itself.
prompt p2 = "My name is Alice. What is my name?"
let name = ?p2       // "Alice"
print(name)
```

### Showing a reply as the model writes it

`?p` on its own waits for the whole reply. A pipe instead sends each piece of the reply through its stages as it arrives, and `print` as the last stage writes each piece as it comes, so the reply shows live:

```jade
prompt p = "Tell me a short story."
?p |> print          // each piece, as the model writes it, then a newline
print(?p)            // the whole reply, once it is finished
```

A piece is the text of one token. A character split across two tokens arrives whole, in the piece that finishes it. Each piece is a `str`, and a pipe over a reply gives back a stream of what its last stage yielded:

```jade
pipe fn shout(src) {
    for s in src {
        yield s.upper()
    }
}

?p |> shout |> print       // the reply in capitals, as it is written
let loud = ?p |> shout     // deferred: ?loud runs it
```

A tap, `|> ?x`, keeps the pieces as they go by. It appends each to a `str` variable, or writes it to a `File` from `fs.open`, and passes it on, so one pipe can print the reply and keep it:

```jade
let raw = ""
?p |> ?raw |> print
print(len(raw))
```

See [Operators](operators.md#pipe) for how pipes, taps and `print` as a sink work on any value.

:::note
The model picks its likeliest next token at every step, so the same prompt on the same model gets the same reply every time, whether it runs alone or beside other replies. To get a different answer, change the text. A reply runs until the model ends it. To stop one early, see [Stopping a reply early](#stopping-a-reply-early). A reply with no limit that never ends stops when the conversation fills the model's context, which raises [`ContextFull`](dovata.md#with-no-handler-contextfull-and-outofmemory).
:::

### Stopping a reply early

A reply runs until the model ends it. There is no setting for its length: to stop one early, pipe it into a stage that returns when it has enough. A stage that stops reading stops the model, so no more tokens are written:

```jade
pipe fn first(src, n = 1) {
    let k = 0
    for piece in src {
        yield piece
        k = k + 1
        if (k >= n) {
            return
        }
    }
}

?p |> first(n = 100) |> print             // at most 100 pieces

let start = ""
?p |> first(n = 100) |> ?start |> print   // and keeps them, in `start`
```

The stage decides from the text itself, so it can as well stop at the end of a sentence, or after three lines. A `for` loop over `?p` gets the whole reply first, so a `break` in one does not stop the model.

## Typed dereference

Call a converter such as `toInt` around a prompt dereference to turn the model's response into a Jade value. The model writes its reply freely, and the converter reads the value out of the whole reply. These are the supported targets:

| Call | Reads from the reply | Result |
|------|----------------------|--------|
| `toInt(?p)` | the first number, such as `42` in `The answer is 42.`, cut at its decimal point | `int` value |
| `toFloat(?p)` | the first number, such as `3.14` or `-0.5` | `float` value |
| `toBool(?p)` | the first word starting with `yes` or `true`, or `no` or `false`, in any case | `bool` value |
| `toChar(?p)` | the first character that is not space | `char` value |
| `toString(?p)` | everything | `str` value (always succeeds) |

A type function such as `int` is not a converter. It only checks a value's type, so `int(?p)` is refused, because a reply is a `str`. See [Types](types#type-functions-and-converters).

Nothing constrains what the model generates, so say in the prompt what shape the answer should take, as the examples below do.

```jade
prompt p = "What is 3 + 4? Respond with only the number."
let n = toInt(?p)
print(n + 1)          // 8
```

```jade
prompt p = "Is 5 greater than 3? Respond with only: true or false"
let result = toBool(?p)
if (result) {
    print("correct!")
}
```

A converter goes *around* the dereference, never after it in a pipe. `?p |> toInt` would call `toInt` on each piece of the reply as it arrives, one token's text at a time, so the build refuses it and names `toInt(?p)` as the fix. The same goes for `?p |> int`, `?p |> City` and `?p |> g`.

### Coercing to a class

Naming a class asks the model for JSON and builds an instance from the result. The rule matches a class literal. A field the reply leaves out takes its declared default. A required field the reply leaves out is a coercion failure, not a `nil`.

:::note
The compiled backend does not decode a reply into a class yet, so this program stops at build time with `jade cannot compile a prompt decoded into City yet`.
:::

```jade
class City {
    @public name,
    @public let population = 7,
    @public let country = "unknown"
}

prompt p = "Describe a city as JSON."
let c = City(?p)

print(c.name)         // from the reply
print(c.country)      // "unknown" if the reply left it out
```

### Chaining past the type

A typed dereference is one value, so a pipe after it runs once, on the converted value:

```jade
pipe fn double(src) {
    for x in src {
        yield x * 2
    }
}

prompt p = "What is 21 + 21? Respond with only the number."
toInt(?p) |> double |> print   // 84
```

Order matters here, in a useful way. `toInt(?p) |> double` reads an integer from the whole reply and hands `double` a real int. `?p |> f` runs `f` on each piece of the reply's text as the model writes it.

## promptkit: the model's chat format

A chat model is trained on turns wrapped in its chat template's text: Qwen's `<|im_start|>user\n ... <|im_end|>\n`, Llama 3's headers. `use dovata::promptkit` wraps prompts in that text for you, from decorators.

```jade
use dovata::promptkit

let qwen = promptkit.model("qwen3-0.6b")

@promptkit.system_prompt(model = qwen)
prompt rules = "Be brief."

@promptkit.user(model = qwen)
prompt ask = "What is 17 * 3? Answer with the number."

let raw = ""
?(rules + ask) |> ?raw |> promptkit.mask |> print   // 17 × 3 = 51.
print(raw)                                          // 17 × 3 = 51.<|im_end|>
```

When dovata adds a model it works out the text the model's template wraps each turn in and keeps it in the model's plan. The compiler writes it into the program, so a decorator's work at run time is joining strings. See [`dovata::promptkit`](dovata.md#dovatapromptkit) for how dovata finds it and which models it refuses.

### The model is part of the prompt's type

`promptkit.model(name)` names the model a prompt goes to. The name is a literal, as dovata knows the model, because it is part of the prompt's type: `@promptkit.user(model = qwen) prompt ask = ...` is a `prompt for qwen3-0.6b`. So:

- `?` sends the prompt to that model.
- `+` joins prompts for one model, and text into a prompt. Joining prompts for two models is a compile error, and so is joining a promptkit prompt with an undecorated one:

```
'+' joins a prompt for qwen3-0.6b and one for smollm2-360m; a prompt goes to one model
```

- A model name that is not a literal is refused: `promptkit.model takes the model's name as a literal, as dovata knows it: promptkit.model("qwen3-14b")`.

:::note
A program runs every model it names with `promptkit.model`, each with its own KV cache, and sends an undecorated prompt to its own model, the one `[model] name` in `jade.toml` picks, or else the one dovata added first. See [several models in one program](dovata.md#several-models-in-one-program).
:::

### What `?` adds, and thinking

`?` on a promptkit prompt adds what starts the conversation, the BOS and the template's default system turn when the prompt has none, then the assistant's opening. Thinking is off unless the decorator says `think = true`, which must be a literal:

```jade
@promptkit.user(model = qwen, think = true)
prompt hard = "Is 2027 prime?"
```

When two prompts are joined, thinking is on if either side has it.

### The reply is raw

`?p` on a promptkit prompt gives everything the model wrote: the thinking section and its tags, and the end-of-turn marker when the model stopped on its own. `?p |> print` streams every token of it.

`promptkit.mask` is a `pipe fn` that hides those from what goes on. It drops the model's special tokens and the thinking section, with the whitespace after it. It does not change what the model samples, only what is passed on.

| Call | Passes on |
|------|-----------|
| `promptkit.mask` | the answer only |
| `promptkit.mask(think = true)` | the answer and the thinking section |
| `promptkit.mask(tokens = true)` | the answer and the special tokens |

With a tap before it, one pipe keeps the raw reply and prints the clean one: `?p |> ?raw |> promptkit.mask |> print`. A tap after it keeps the clean one too: `?p |> ?raw |> promptkit.mask |> ?clean |> print`.

### Conversations

`promptkit.turn(text, role = "user", model = qwen)` builds one turn, with `role` `"system"`, `"user"` or `"assistant"`, for building a whole conversation in a loop:

```jade
let history = [["user", "Name a primary color."], ["assistant", "Red."], ["user", "Name another."]]
let convo = promptkit.turn("Answer in one word.", role = "system", model = qwen)
for t in history {
    convo = convo + promptkit.turn(t[1], role = t[0], model = qwen)
}
?convo |> promptkit.mask |> print   // Blue.
```

### A pinned system prompt

A literal system prompt decorated with `promptkit.system_prompt` is pinned in the model's KV cache, as the literal start of every prompt is. See [What a prompt reads again](dovata.md#what-a-prompt-reads-again-and-what-stays).

## Constraining with a Grammar

A grammar decides what the model may write. Declare one by compiling GBNF, the way you would compile a regex, and put it straight after `?p` in a pipe:

```jade
use std::gbnf

grammar YesNo = gbnf.compile("\"yes\" | \"no\"")

prompt p = "Is the sky blue?"
?p |> YesNo |> print               // yes
let answer = toString(?p |> YesNo) // the whole reply, once
```

The model can only pick a token that keeps the reply inside the grammar. The compiler turns the grammar into a token mask for each of its states, once for each model a program uses, and the GPU applies the mask as it picks each token, so nothing outside the grammar is ever sampled. Stages after the grammar get each piece as it is written. A call around `?p |> G`, such as `toString` or `toInt`, gets the whole reply.

- *A grammar is compiled, never a string.* `gbnf.compile` takes one string literal, and the build checks it: a bad grammar is a build error that points inside the literal. `grammar G = "..."` is refused.
- *Declare a grammar at the top level of a file.* It is a name like a class, so a function can use it too.
- *A grammar goes straight after `?p`.* Anywhere else in a pipe, and as a call, `YesNo(?p)`, it is a build error that names the pipe form.
- *Thinking is free.* With `think = true`, the model thinks first with no grammar, and the grammar starts once the thinking ends.
- *A reply that never reaches its grammar raises.* With `think = true`, a model may end its reply while it is still thinking. The stream then raises `PromptOverflow` after its last piece, with the reply so far in `partial`.
- *A rule may refer to itself,* up to 8 levels deep.
- *Types do not constrain by themselves.* `toInt(?p)` lets the model write freely and reads the first number out of the reply; `toInt(?p |> grammarkit.int)` constrains it first.

A constrained reply ends when it is whole and the model wants to write something the grammar does not allow. Asked `"2 + 2 = "`, a model writes `4` and then a line break; with `grammarkit.int` the reply is `4`. Until the reply is whole, the model is kept to the grammar.

A grammar limits what the model can write, not what it wants to. Ask for the shape in the prompt too: a model asked "What is 17 times 23?" wants to write `17 × 23 = 391`, and with a number grammar the reply is `17`. In a chat prompt, "Answer with just the number" gives `391`.

### Predefined grammars: `dovata::grammarkit`

```jade
use dovata::grammarkit

prompt legs = "How many legs does a spider have? Answer with just the number."
print(toInt(?legs |> grammarkit.int))   // 8
```

`grammarkit.int` is a whole number of at most 18 digits, so `toInt` always reads it. `grammarkit.float`, `grammarkit.bool` (`true` or `false`) and `grammarkit.char` (one printable character) are the others.

### JSON with a class's fields: `grammarkit.json(City)`

```jade
use dovata::grammarkit

class City {
    @public name,
    @public @int population,
    @public let coastal = false
}

prompt p = "Tell me about the capital of Norway."
?p |> grammarkit.json(City) |> print
// {"name": "Oslo", "population": 709000, "coastal": true}
```

The JSON holds every field of the class once, in order. A field's type decorator says what its value is: a number for `@int` and its kin or `@float`, `true` or `false` for `@bool`, a one-character string for `@char`, and a string otherwise. With no type, a default's literal says, and a field with neither is a string. A `prompt` field is left out. `grammar CityJson = grammarkit.json(City)` declares it once. Reading the reply into a `City`, `City(?p)`, is not compiled yet, so read the JSON as text for now.

## Dereferencing a Prompt in a Field

The prefix `?` is for bare prompts. A prompt held in a struct field uses one of two postfix forms instead, which put the operator next to the field it actually applies to:

```jade
class Agent {
    @public prompt system = "You are a helpful assistant"
}

let a = Agent {}

let r = a.(?system)                  // explicit
let r = a~>system                    // shorter, and means the same
let n = toInt(a.(?system))           // constraints work as usual
let d = build(cfg).agent.(?system)   // reads left-to-right; no backtracking
```

`obj.(?field)` and `obj~>field` are the same operation. `~>` is simply the shorter spelling, much as C offers `p->x` for `(*p).x`. A converter goes around the whole form: `toInt(a~>system)`.

Plain `.` still works as before. `a.system` reads the field and gives you the prompt value itself, undereferenced.

:::note
`?obj.field` is a *syntax error*. It reads as though `?` applies to `obj`, when it really applies to `system`, so Jade rejects it in favor of the two forms above. `obj.?field` is rejected too, because the parentheses are required.
:::

## Coercion Failure

A typed dereference gets one attempt. If the reply holds no value of the target type, Jade raises a `RuntimeError` at the dereference. The language never re-asks; a program that wants to retry catches the error and asks again.

```jade
prompt p = "Pick a lucky number."
let n = toInt(?p)
print(n)
```

If the model answers "seven, I think", that program stops with:

```
jade: the model's reply holds no number: seven, I think
```

`toBool(?p)` raises `the model's reply is not yes or no: …`, and `toChar(?p)` raises `the model's reply is empty`. Each is an ordinary catchable error, so a program that would rather fall back than stop can wrap the dereference:

```jade
prompt p = "Pick a lucky number."
let n = 0
try {
    n = toInt(?p)
} catch e {
    print("model did not give a number, using 0")
}
```

## Configuration

A program runs its model on the machine itself, on an NVIDIA GPU under x86-64 Linux or on an Apple Silicon Mac. There is no provider, API key or model server. The dovata process holds the model's weights in memory, and the program maps that memory and runs the model's kernels itself:

```sh
dovata start              # start the process that holds models
dovata add <model>        # a GGUF file or a Hugging Face link
dovata status             # what it holds
```

The build reads the model's plan from dovata, so dovata must be running and holding the model when you run `jade build`, `jade run` or `jade test` on a program that dereferences a prompt; otherwise the build stops and says how to install and start it. `[model]` in `jade.toml` picks which model the program runs:

```toml
[model]
name = "qwen3-0.6b"   # the model's name, as `dovata status` lists it
evict = "lru"         # or "none"; see the dovata library
save_prompts = true   # keep long prompts between runs; off unless set
```

With no `name`, it runs the model dovata added first; when dovata holds several, a note on standard error says which. See [The dovata library](dovata) for the KV cache, `evict`, and what `dovata add` takes.

## No `llm` package

There is no `use llm` package in the language. The language keeps the inference *syntax*: declaring a prompt, dereferencing it with `?p`, converting the reply with `toInt(?p)`, and listening to it with `?p |> f`. What a program can reach of the model itself, its KV cache, its experts and its chat format, is in the [dovata library](dovata), `use dovata::kv`, `use dovata::experts` and `use dovata::promptkit`.

## Async Inference

Independent prompts do not have to wait for each other. Calling an `async fn` starts its body and hands back a *future* right away. `await` collects the result later, so the calls overlap.

```jade
async fn ask(q) {
    prompt p = q
    return ?p
}

let a = ask("What is the capital of France?")
let b = ask("What is the capital of Germany?")
print(await a)
print(await b)
```

Both prompts are in flight before the program reaches the first `await`. Replies running at once on one model share its steps: each step generates a token of every reply, reading the model's weights once for all of them. See [The dovata library](dovata.md#what-a-prompt-reads-again-and-what-stays).

Several prompts can also head one pipe, `?a, ?b |> f`, where `f` is an `async pipe fn` with one parameter per source and each reply streams to it on a thread of its own. See [Operators](operators.md#several-sources).

:::warning
Do not put a `?` inside another `?`'s prompt, as in `??p` or `?(?a + " and " + ?b)`. Each `?` heads its own pipe over a reply as the model writes it, and one inside another's operand would wait for whole replies and send them back as a new prompt; it is a parse error. To combine replies, write a pipe fn that takes them. To build a prompt from a reply, name the reply first: `let r = ?p`, then `?(prompt "Summarize: " + r)`.

Do not write `await ?p`. A dereference already waits for the model on its own. In a plain `fn` it blocks the thread, and in an `async fn` it suspends only that task. Either way `?p` produces the reply, not a future. `await ?p` is a compile error reading `'await' needs a future, got str`. `await` is for the value an `async fn` call returns.
:::

`join` waits for several futures at once and gives back their results as an array, in the order you passed them:

```jade
let results = join(ask("capital of France?"), ask("capital of Germany?"))
print(results[0])
print(results[1])
```

See [Async / Await](async) for the full reference.

## Error Reference

| Error | Cause |
|-------|-------|
| `dovata is not running` | A build of a program that dereferences a prompt, with no dovata process. Start it with `dovata start` and add a model |
| `the model's reply holds no number` | A typed dereference whose reply holds no value of the target type, raised as a `RuntimeError`. See [Coercion Failure](#coercion-failure) |
| `ContextFull` | A prompt and its reply are longer than the model was trained for, or than the `--ctx` it was added with. See [dovata](dovata.md#with-no-handler-contextfull-and-outofmemory) |
| `OutOfMemory` | The machine has no memory left for a prompt and its reply. `needed` is the bytes they take |
| `jade cannot compile ... yet` | A dereference into a class, `City(?p)`, which the compiled backend does not run yet |
| grammar errors | A string as a grammar, a `gbnf.compile` argument that is not a literal or does not compile, a grammar anywhere but straight after `?p`, or `Grammar.new`, which 2.0.28 removed. See [Constraining with a Grammar](#constraining-with-a-grammar) |
| `PromptOverflow` | A grammar-constrained reply that ended while the model was still thinking, before its grammar started. `partial` is the reply so far |
| `InvalidPipeStage` | The right side of `\|>` is not a `pipe fn`, `print` or a tap. A plain `fn` is refused with the fix, `pipe fn` |
| `WholeReplyStage` | A converter, type function or class piped straight after `?p`, as in `?p \|> toInt`, which would run on each piece of the reply. Call it around the dereference instead: `toInt(?p)` |
| `PipeBusy` | A second `?h` on a handle while another consumer is attached |
| promptkit errors | A model name that is not a literal, joining prompts for two models, or a model the build can't use. See [promptkit](#promptkit-the-models-chat-format) |
| Prompt used after it moved | A prompt used after it was bound to another name, passed to a function, returned or stored. See [A prompt has one owner](#a-prompt-has-one-owner) |
| `'?' dereferences a prompt, got …` | `?x` where `x` is not a prompt, a compile error |
| `prefix '?' cannot be applied to a field` | `?obj.field`, which the parser rejects in favor of `obj.(?field)` or `obj~>field` |
| `'await' needs a future, got …` | `await` applied to a value that is not a future, a compile error |
