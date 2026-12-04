# AGENTS.md

This file gives coding agents the rules for working in this repository.

## Communication style

Use a warm, friendly and casual tone.

Keep responses short and to the point. You do not need to over-communicate.

Put clarity of thought and logic ahead of technical precision in phrasing. Before you write a sentence, ask whether a smart person outside this field would follow it without reading it twice.

Do not use ambiguous words such as "this" or "that" often.

Always use the simplest verb you can. Use a complex or figurative verb only when you must.

Use only simple punctuation in your responses: periods, commas, apostrophes, colons and semicolons.

Do not use bold in your responses. Use italics or underlines to highlight important points.

## What this project is

Jade is a programming language with one main goal: to make a call to a large language model as reliable as any other line of code. A prompt is a type in Jade, and dereferencing it calls the model. The type you ask for is a contract the compiler enforces, so a program never parses a reply by hand. Jade 2.0 also compiles model inference into the program itself. It is not a library or a wrapper around another language, however: it has its own compiler, written in Rust, with an LLVM backend.

The repository has four main parts:

- *The compiler:* `compiler/` holds `jade`: the lexer, parser, type checker, LLVM backend, package manager and CLI.
- *Model memory:* `dovata/` holds dovata, the process that holds a model's memory, plans where every tensor lives and hands that memory to compiled programs.
- *Rust packages and the editor:* `jade-rs/` holds the crate a Rust library depends on to be called from a Jade program, and `vscode/` holds the VS Code extension for `.jde` files.
- *Tests, docs and release:* `examples/` holds the `.jde` fixtures CI checks, `docs/` holds the jadelang.org site, `design/` holds design documents for work in progress, and `.github/workflows/` holds the pipelines that test and release each part.

*Finding more:*

- Each subfolder has a `README.md` that gives its purpose, its dependencies, its files, how to build and test it, and what uses it.
- Read a folder's `README.md` before you change anything in it.

## Code contribution rules

- *Contributing.* Make sure the code you contribute fits the general principles of the project. If you are not sure a feature belongs in the project, ask the project lead, Joe Ricks, or one of the senior contributors right away.
- *Commits.* Commit often, and put each session's work on a new branch. A history of small commits helps reviewers understand how the implementation came together and why. A single large commit is hard to review, so do not put a large amount of code into one commit.
- *Pull requests.* Complete the template in `.github/pull_request_template.md` for every pull request. The author is the person who prompted you, never an agent.
- *Comments.* Write code comments sparingly, and make each one meaningful. A record of the work you completed belongs in your commit messages, and the risks of a feature belong in its pull request. Write a comment only where another agent or person might find the code hard to understand, such as a complex function, or a function, class or struct whose name could be read more than one way.
- *Documentation.* When you add a feature or change one, update the README documentation to match the changes you made to the code. Do not add new sections to a README. Each README follows `README_TEMPLATE.md` at the repository root, which is structured so that code reviewers can follow it, and a new folder's README starts as a copy of that template.
- *Implementation do's and don'ts.*
  - *Do:*
    - In C++, write a header file for each implementation file.
    - Keep classes and objects as simple as possible.
    - Structure process code, which most features here need, in three parts: handlers, helper functions and `main`.
    - In every handler you write, save `errno` before any other call can overwrite it.
    - Give everything that has a name a clear name, including functions, classes, files and variables. Use the same names in your commit messages, so that the history reads clearly.
    - *Write many tests. Tests are essential to a good implementation.* If you are not sure what to test, ask the repository administrators and owners what test coverage the feature requires.
  - *Don't:*
    - Do not write verbose C++, including `const` qualifiers the code does not need.
    - Do not write more helper functions than you need. They are hard to review and are often unnecessary, so make sure each function does real work in the implementation.
    - Do not write kernel code unless you must. Keep any kernel code that enters the OS inside `oskernel/`.
    - Do not write complex Boolean expressions on a single line. Conditions should be easy to read, so prefer `if`, `else` and `case` statements to inline Boolean logic.
    - Do not use many closures in Rust. They are hard to review and can behave in unexpected ways.
    - Do not cast types in the apps: the program folders, `applibs/` and `appkit/`. A `static_cast`, `qobject_cast`, `reinterpret_cast` or C-style cast to reach an object's real type hides a type the code should already know, so give the object's owner a typed member or accessor instead. Converting a number, such as `int(value)`, is not a cast for this rule. The compositor and the daemons may cast where they need to.

## Repository map

Each folder's `README.md` gives its purpose, its dependencies, its files, how to build and test it, and what uses it. Folders named `tests/` are not shown.

```
jade/
├── AGENTS.md                 these rules
├── README.md                 the overview
├── README_TEMPLATE.md        the outline every folder's README follows
├── Cargo.toml                the workspace; a bare cargo command means the compiler
├── compiler/                 jade, the compiler and the rest of the toolchain
│   ├── src/
│   │   ├── cli/              one module per jade subcommand
│   │   ├── frontend/         the lexer and parser
│   │   ├── typechecker/      the type checker
│   │   ├── mir/              the typed middle layer between the checked program and LLVM
│   │   ├── codegen/          MIR to LLVM IR to object files
│   │   ├── link/             linking object files into a program, with LLD inside
│   │   ├── build/            the driver: one file's tree in, a binary out
│   │   ├── infer/            compiling a prompt dereference into a program that runs a model
│   │   ├── cache/            each file's checked tree, stored by content hash
│   │   ├── project/          jade.toml, the project root and use paths
│   │   ├── pkg/              the package manager
│   │   ├── rustpkg/          building a project's Rust dependencies
│   │   ├── builtins/         the built-in registry
│   │   ├── core/             the globals every program has without an import
│   │   ├── lib/              the std library written in Jade
│   │   ├── dovata/           the dovata library a program imports
│   │   ├── array/            std::array
│   │   ├── bytes/            std::bytes
│   │   ├── dict/             std::dict
│   │   ├── string/           std::string
│   │   ├── future/           std::future
│   │   ├── stdio/            stdout writes that survive a closed pipe
│   │   └── scripts/          the gates CI runs over the built jade binary
│   └── fuzz/                 the fuzz targets and their regressions
├── dovata/                   dovata, the process that holds a model's memory
│   ├── src/
│   │   ├── cli/              the dovata command-line program
│   │   ├── host/             the one process that holds models, and its clients
│   │   ├── machine/          the current machine's memory and GPUs
│   │   ├── target/           the machine a plan is for and its kinds of memory
│   │   ├── memplan/          the planner
│   │   ├── arena/            a step's short-lived tensors in one shared region
│   │   ├── window/           a mapped GGUF file split into GPU-buffer windows
│   │   ├── load/             opening a GGUF model and reading its shape
│   │   ├── gguf/             the GGUF header reader
│   │   ├── hf_hub/           finding a model's files on disk or the Hugging Face Hub
│   │   ├── layout/           the layout file for a model's architecture
│   │   ├── repack/           weight layouts the kernels read better than GGUF's
│   │   ├── quantize/         GGUF file types and quantization checks
│   │   ├── moe/              the ranking of each MoE layer's experts by use
│   │   ├── tokenize/         the tokenizer: text to token ids and back
│   │   ├── template/         the Jinja environment chat templates render in
│   │   ├── chat_template/    dovata-chat-template, the optional chat-template crate
│   │   └── refback/          the test-only reference backend
│   └── docs/                 dovata's own design notes
├── jade-rs/                  the crate a Rust library uses to be called from Jade
│   └── macros/               its proc macro, #[jade::export]
├── vscode/                   the VS Code extension for .jde files
├── examples/                 the .jde fixtures CI checks
├── docs/                     the jadelang.org site
├── design/                   design documents for work in progress
├── bench/                    benchmarks against CPython
├── tools/
│   └── chat/                 a chat REPL over the model dovata holds
└── .github/
    ├── workflows/            CI and releases
    └── pull_request_template.md
```
