/// How deeply the parser will descend before refusing the source.
///
/// Recursive descent costs native stack per nesting level, so this bound is
/// what turns a process abort into a reportable error. It sits far above
/// anything hand-written — a thousand open parentheses is not a program — and
/// far below what the smallest stack this runs on can take.
pub const MAX_NESTING_DEPTH: usize = 1000;

/// The stack every compiler stage runs on.
///
/// The parser, the per-file pass, the checker and code generation all recurse
/// over the source, and a debug build spends roughly 15 KB of stack per nesting
/// level, so the 8 MiB of a main thread runs out well before
/// [`MAX_NESTING_DEPTH`]. `main` runs the whole CLI on a thread of this size
/// instead. Reserving address space costs nothing until it is touched: a
/// 64-bit process does not commit stack pages it never writes.
#[cfg(debug_assertions)]
pub const COMPILER_STACK_SIZE: usize = 3 * 1024 * 1024 * 1024;
#[cfg(not(debug_assertions))]
pub const COMPILER_STACK_SIZE: usize = 256 * 1024 * 1024;

/// A position in source text. Line and column are 1-based (how editors report them).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

/// The one undefined name worth a sentence of its own.
///
/// Jade has no `exit`, and what happens when someone reaches for it is
/// misleading enough to be worth heading off. The name resolves to nothing, so
/// the call does nothing, so the program appears to run its function and then
/// carry on — which reads like broken control flow rather than a name that was
/// never there. An uncaught `raise` at the top level is the whole exit-code
/// mechanism the language has.
///
/// Until phase 6, v1's backend reported the same thing about a program type
/// inference had to stay lenient on, and shared this so the two said it the
/// same way.
pub fn undefined_variable_hint(name: &str) -> &'static str {
    match name {
        "exit" => {
            "\n  Jade has no `exit`. An uncaught `raise` at the top level exits 1, \
             so write `if (code != 0) { raise \"failed\" }`."
        }
        _ => "",
    }
}

/// The article and an example for `ConditionNeedsParens`, so the message
/// shows the fix in the words of the statement that was refused.
fn condition_example(keyword: &str) -> (&'static str, &'static str) {
    match keyword {
        "elif" => ("an", "elif (x == 0) {"),
        "while" => ("a", "while (running) {"),
        _ => ("an", "if (x > 0) {"),
    }
}

/// What a failed field access was reaching into.
///
/// Carried rather than inferred from the type name, because `struct array {}`
/// is a legal declaration — so the name alone cannot tell a user's struct from
/// the built-in array, and guessing produces a confidently wrong message.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FieldOwner {
    /// A declared struct. Has fields; may have `extend` methods.
    Struct,
    /// A dict. Has keys, and the `dict` methods.
    Dict,
    /// Anything else — a str, an array, a number, a function. No fields at all,
    /// so the only thing a name here could have been is a method.
    Value,
}

/// Every error Jade can produce.
#[derive(Debug)]
pub enum JadeError {
    /// Lexer found a character it doesn't recognize.
    UnexpectedChar { ch: char, span: Span },

    /// Parser expected one thing but got something else.
    UnexpectedToken { expected: String, got: String, span: Span },

    /// Parser hit the end of the token stream unexpectedly.
    UnexpectedEof { span: Span },

    /// A stdlib package was asked for a function it does not have.
    UnknownPackageFn { package: String, name: String, available: Vec<String>, span: Span },

    /// Evaluator tried to look up a name that was never declared.
    UndefinedVariable { name: String, span: Span },

    /// Evaluator hit a divide-by-zero.
    DivisionByZero { span: Span },

    /// Evaluator hit a remainder-by-zero.
    RemainderByZero { span: Span },

    /// Evaluator received a negative or out-of-range shift amount.
    InvalidShift { amount: i64, span: Span },

    /// Evaluator applied an operator to an incompatible type.
    TypeError { message: String, span: Span },

    /// Lexer encountered a numeric literal that overflows its target type.
    LiteralOverflow { span: Span },

    /// Lexer encountered a hex literal with no digits, or a letter that is not a
    /// hex digit, such as `0x` or `0x1g`. `reason` says which and names the fix.
    BadHexLiteral { reason: String, span: Span },

    /// Source nests expressions, blocks or f-string slots deeper than the
    /// parser will descend. Recursive descent costs native stack per level, and
    /// running out of it aborts the process rather than raising — so the depth
    /// is bounded and reported here, with a span, like any other parse failure.
    NestingTooDeep { span: Span },

    /// Called a function with the wrong number of arguments.
    ArityMismatch { expected: usize, got: usize, span: Span },

    /// `return` used outside of a function body.
    ReturnOutsideFunction { span: Span },

    /// `yield` outside any function body.
    YieldOutsideFunction { span: Span },

    /// `break` with no enclosing loop.
    BreakOutsideLoop { span: Span },

    /// `continue` with no enclosing loop.
    ContinueOutsideLoop { span: Span },

    /// A function body mixes `yield` with a value-returning `return`. It cannot
    /// be both a stream producer and a plain function.
    YieldAndReturn { span: Span },

    /// `fn` definition found inside another function body.
    NestedFunction { span: Span },

    /// Integer arithmetic overflowed the i64 range.
    IntegerOverflow { span: Span },

    /// Tried to access or mutate a field on a non-struct value.
    NotAStruct { span: Span },

    /// Tried to access a field that does not exist on the struct type.
    UndefinedField { type_name: String, field: String, owner: FieldOwner, span: Span },

    /// Struct literal used an unknown type name.
    UndefinedType { name: String, span: Span },

    /// Struct literal is missing a required field.
    MissingField { field: String, span: Span },

    /// Lexer hit the end of the file without finding a closing `"`.
    UnterminatedString { span: Span },

    /// String index is out of range.
    IndexOutOfBounds { index: i64, len: usize, span: Span },

    /// `struct` was replaced by `class` in 2.0.1.
    StructRemoved { span: Span },

    /// `extend` was removed in 2.0.1; methods live in the class body or are
    /// defined as `fn Type::method(…)`.
    ExtendRemoved { span: Span },

    /// A method listed `self` as a parameter, which 2.0.1 made implicit.
    SelfIsImplicit { span: Span },

    /// A class was defined inside a block or a function.
    ClassNotAtTopLevel { span: Span },

    /// A decorator was written on a class, or on a method's outside definition,
    /// or a member decorator was given arguments.
    MisplacedDecorator { reason: String, span: Span },

    /// A rule of `decorator fn`, `pipe fn` or `async pipe fn` broken: what a
    /// definition of that kind may take or do, or where one may be used
    /// (`design/v2-pipe-fns-and-processes.md`).
    FnKindRule { reason: String, span: Span },

    /// A rule of grammars broken (`design/grammar-constraints.md`): a
    /// declaration whose right side is not a compiled grammar, GBNF that does
    /// not compile, a grammar used anywhere but straight after `?p`, or a
    /// removed spelling, `Grammar.new(...)` or `G(?p)`.
    GrammarRule { reason: String, span: Span },

    /// `|x| expr` used a closure, which 2.0.1 removed. Named functions are
    /// values, and the pipe passes a value as a function's first argument.
    ClosureRemoved { span: Span },

    /// An `if`, `elif` or `while` condition that is not one parenthesized
    /// expression, which 2.0.10 requires: a bare `if x > 0 {`, or parentheses
    /// that close before the condition does, as in `if (a) and (b) {`.
    /// `keyword` is the statement's own keyword, so the fix reads in its words.
    ConditionNeedsParens { keyword: &'static str, span: Span },

    /// Jade 2.0's static backend reached a feature it cannot compile yet. It
    /// lands phase by phase (see `design/v2-static-values.md`), so this names
    /// the feature rather than calling the program wrong.
    NotYetStatic { what: String, span: Span },

    /// `interface Name { … }` used the removed interface form. An interface only
    /// ever checked that a type declared a set of methods, and meant nothing at
    /// run time; inheritance covers what it was reached for.
    InterfaceRemoved { span: Span },

    /// `struct Child(Parent)` names a parent that is not a struct in scope.
    UnknownParent { child: String, parent: String, span: Span },

    /// A field name appears twice across a class and everything it inherits.
    /// `owner` and `other` name where the two declarations came from.
    InheritedFieldClash { field: String, owner: String, other: String, span: Span },

    /// Two parents supply a method of the same name, so nothing decides between
    /// them. A *child* method overriding a parent's is fine; these are siblings.
    InheritedMethodClash { method: String, first: String, second: String, span: Span },

    /// `struct A(B)` and `struct B(A)`, however many steps round.
    InheritanceCycle { chain: Vec<String>, span: Span },

    /// LLM inference call failed (network error, HTTP error, or unexpected API response).
    InferenceError { message: String, span: Span },

    /// No inference backend is available when a `?` dereference is attempted:
    /// no provider package is configured and no local daemon is running.
    NoInferenceBackend { span: Span },

    /// `?` applied to a variable that holds a non-prompt value.
    NotAPrompt { name: String, span: Span },

    /// Typed dereference `?p |> Type` exhausted its retry budget without producing a valid value.
    PromptOverflow { name: String, attempts: usize, span: Span },

    /// The right side of `|>` is not a function.
    InvalidPipeStage { got: String, span: Span },

    /// `?p |> toInt`, `?p |> City` or `?p |> g`: a stage that only makes sense
    /// on the whole reply, piped where it would run on each piece. `fix` is the
    /// spelling that applies it to the whole reply, such as `toInt(?p)`.
    WholeReplyStage { stage: String, fix: String, span: Span },

    /// Prefix `?` was applied to a field access (`?obj.field`).  Prefix `?` is for
    /// bare prompts only; dereferencing a prompt held in a field uses a postfix form.
    PrefixDerefOnField { field: String, span: Span },

    /// A `?` inside another's operand, `??p` or `?(?a + ?b)`: it would send
    /// whole replies back to the model as a new prompt.
    DoubleDeref { span: Span },

    /// A prompt used after it moved: a prompt has one owner (`typechecker/movecheck.rs`).
    MovedPrompt { name: String, span: Span, detail: String },

    /// Dict lookup used a key that does not exist.
    KeyNotFound { key: String, span: Span },

    /// A struct literal supplies the same field name more than once.
    DuplicateField { field: String, span: Span },

    /// `use "path"` used the removed quoted-string import form. Imports name a
    /// module (`use utils`, `use sub::helper`, `use std::math`), never a file path.
    QuotedImport { path: String, span: Span },

    /// `use foo as bar` used the removed `as` alias. An import binds its module's
    /// last path segment automatically (`use sub::helper` binds `helper`).
    ImportAlias { span: Span },

    /// `use "path"` could not find the referenced file.
    ImportNotFound { path: String, span: Span },

    /// A `use` names a std package that was removed: `use std::json`, since
    /// 2.0.7. `package` is how the program wrote it, `version` the release
    /// that removed it, and `fix` what replaced it.
    RemovedPackage { package: String, version: String, fix: String, span: Span },

    /// A program names something a Rust package does not export: no function
    /// or struct of that name is marked `#[jade::export]` in the crate. The
    /// package's library describes everything it exports, so the answer is
    /// there to be read when the program is checked.
    UnknownFfiSymbol {
        /// The name the import bound, as written before the dot.
        module: String,
        symbol: String,
        /// The closest declared symbol, when one is close enough to suggest.
        suggestion: Option<String>,
        span: Span,
    },

    /// A program names something a source package keeps to itself: the
    /// package lists its `[package] exports`, and the name is not one of them.
    NotExported { package: String, name: String, span: Span },

    /// A spawned function mutates state its spawner can still reach. Tasks run
    /// concurrently on a shared heap with no lock on collection payloads, so
    /// this is a data race; see `mir::taskcheck`.
    SharedMutation { task: String, what: String, span: Span },

    /// `use "path"` would create a cycle: `a` imports `b` which imports `a`.
    CircularImport { path: String, span: Span },

    /// An exception raised by `raise` that was not caught by any enclosing `try/catch`.
    /// `message` is the string representation of the raised value, captured at raise-site.
    Exception { message: String, span: Span },

    /// `await` applied to a value that is not a Future.
    NotAFuture { span: Span },

    /// The same Future was awaited more than once.
    DoubleAwait { span: Span },

    /// Awaiting something the caller already cancelled. Cancelling stops the
    /// waiting, not the work, so the result may well exist — the caller said it
    /// had stopped waiting for it, and does not get it.
    TaskCancelled { span: Span },

    /// A spawned async task panicked (tokio JoinError).
    AsyncPanic { message: String, span: Span },

    /// A filesystem I/O operation failed.
    IoError { message: String, span: Span },

    /// An error that originated inside an imported file.
    /// Wraps the inner error and records the import path for traceback display.
    InFile { file: String, cause: Box<JadeError> },

    /// A call chain recursed past the call-depth limit. Raised instead of
    /// letting the native stack simply run out, which used to abort the process
    /// with an uncatchable Rust panic (`thread 'main' has overflowed its
    /// stack`) at a depth of roughly 700-750. v1's VM and runtime raised it; a
    /// v2 binary raises a `RuntimeError` with the same words, from the depth
    /// check `src/codegen/func/mod.rs` puts at the top of every function.
    RecursionLimitExceeded { span: Span },
}

impl std::fmt::Display for JadeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JadeError::UnexpectedChar { ch, span } => write!(
                f,
                "[{}:{}] syntax error: unexpected character {:?}",
                span.line, span.col, ch
            ),
            JadeError::UnexpectedToken { expected, got, span } => write!(
                f,
                "[{}:{}] syntax error: expected {}, found {}",
                span.line, span.col, expected, got
            ),
            JadeError::UnexpectedEof { span } => write!(
                f,
                "[{}:{}] syntax error: unexpected end of file — did you forget a closing `}}`?",
                span.line, span.col
            ),
            JadeError::UnknownPackageFn { package, name, available, span } => {
                // Listing what the package *does* have is the whole value here:
                // there is no registry to go and read, the set is small, and the
                // mistake is nearly always a name from another language.
                write!(
                    f,
                    "[{}:{}] {} has no function '{}'\n  It provides: {}.",
                    span.line,
                    span.col,
                    package,
                    name,
                    available.join(", ")
                )
            }
            JadeError::UndefinedVariable { name, span } => {
                write!(
                    f,
                    "[{}:{}] undefined variable '{}'{}",
                    span.line,
                    span.col,
                    name,
                    undefined_variable_hint(name)
                )
            }
            JadeError::DivisionByZero { span } => {
                write!(f, "[{}:{}] division by zero", span.line, span.col)
            }
            JadeError::RemainderByZero { span } => {
                write!(f, "[{}:{}] remainder by zero", span.line, span.col)
            }
            JadeError::InvalidShift { amount, span } => {
                write!(f, "[{}:{}] invalid shift amount {}", span.line, span.col, amount)
            }
            JadeError::TypeError { message, span } => {
                write!(f, "[{}:{}] type error: {}", span.line, span.col, message)
            }
            JadeError::BadHexLiteral { reason, span } => {
                write!(f, "[{}:{}] syntax error: {}", span.line, span.col, reason)
            }
            JadeError::LiteralOverflow { span } => {
                write!(f, "[{}:{}] numeric literal overflows its type", span.line, span.col)
            }
            JadeError::NestingTooDeep { span } => write!(
                f,
                "[{}:{}] expression or block nested too deeply (limit {})",
                span.line, span.col, MAX_NESTING_DEPTH
            ),
            JadeError::ArityMismatch { expected, got, span } => write!(
                f,
                "[{}:{}] wrong number of arguments: expected {}, got {}",
                span.line, span.col, expected, got
            ),
            JadeError::YieldOutsideFunction { span } => write!(
                f,
                "[{}:{}] 'yield' outside a function — it appends to the stream a function produces, so there must be one",
                span.line, span.col
            ),
            JadeError::YieldAndReturn { span } => write!(
                f,
                "[{}:{}] a function that yields cannot also return a value — it produces a stream, not a single value (a bare 'return' to stop early is fine)",
                span.line, span.col
            ),
            JadeError::ReturnOutsideFunction { span } => {
                write!(f, "[{}:{}] 'return' used outside of a function", span.line, span.col)
            }
            JadeError::BreakOutsideLoop { span } => write!(
                f,
                "[{}:{}] 'break' outside a loop — it leaves the innermost 'for' or 'while', so there must be one (a loop outside the enclosing function does not count)",
                span.line, span.col
            ),
            JadeError::ContinueOutsideLoop { span } => write!(
                f,
                "[{}:{}] 'continue' outside a loop — it starts the innermost 'for' or 'while' on its next iteration, so there must be one (a loop outside the enclosing function does not count)",
                span.line, span.col
            ),
            JadeError::NestedFunction { span } => {
                write!(f, "[{}:{}] function definitions cannot be nested", span.line, span.col)
            }
            JadeError::IntegerOverflow { span } => {
                write!(f, "[{}:{}] integer overflow", span.line, span.col)
            }
            JadeError::NotAStruct { span } => {
                write!(
                    f,
                    "[{}:{}] value is not a class value, so it has no fields",
                    span.line, span.col
                )
            }
            // Said "struct" for everything until v1.3.21, so a missing method
            // on an array reported `struct 'array' has no field 'map'` — three
            // wrong words about a value that is not a struct and has no fields.
            JadeError::UndefinedField { type_name, field, owner, span } => match owner {
                FieldOwner::Struct => write!(
                    f,
                    "[{}:{}] class '{}' has no field '{}'",
                    span.line, span.col, type_name, field
                ),
                FieldOwner::Dict => {
                    write!(f, "[{}:{}] dict has no key or method '{}'", span.line, span.col, field)
                }
                FieldOwner::Value => {
                    write!(
                        f,
                        "[{}:{}] {} has no method '{}'",
                        span.line, span.col, type_name, field
                    )
                }
            },
            JadeError::UndefinedType { name, span } => {
                write!(f, "[{}:{}] undefined class '{}'", span.line, span.col, name)
            }
            JadeError::MissingField { field, span } => write!(
                f,
                "[{}:{}] missing required field '{}' in class literal",
                span.line, span.col, field
            ),
            JadeError::UnterminatedString { span } => {
                write!(f, "[{}:{}] unterminated string literal", span.line, span.col)
            }
            JadeError::IndexOutOfBounds { index, len, span } => write!(
                f,
                "[{}:{}] index {} out of bounds (length {})",
                span.line, span.col, index, len
            ),
            JadeError::StructRemoved { span } => write!(
                f,
                "[{}:{}] `struct` became `class` in 2.0.1; write `class Name {{ … }}`, with its methods inside it or defined as `fn Name::method(…)`",
                span.line, span.col
            ),
            JadeError::ExtendRemoved { span } => write!(
                f,
                "[{}:{}] `extend` was removed in 2.0.1; move these methods into the class body, or declare each in the class as `fn method(…)` and define it as `fn Type::method(…) {{ … }}`",
                span.line, span.col
            ),
            JadeError::SelfIsImplicit { span } => write!(
                f,
                "[{}:{}] `self` is implicit in 2.0.1; remove it from the parameter list, and it is still available in the method",
                span.line, span.col
            ),
            JadeError::ClassNotAtTopLevel { span } => {
                write!(f, "[{}:{}] define classes at the top level of a file", span.line, span.col)
            }
            JadeError::MisplacedDecorator { reason, span }
            | JadeError::FnKindRule { reason, span }
            | JadeError::GrammarRule { reason, span } => {
                write!(f, "[{}:{}] {}", span.line, span.col, reason)
            }
            JadeError::ClosureRemoved { span } => write!(
                f,
                "[{}:{}] closures were removed in 2.0.1; write a named function and pass it by name, or pipe a value into one: `5 |> scale(3)` calls `scale(5, 3)`",
                span.line, span.col
            ),
            JadeError::ConditionNeedsParens { keyword, span } => {
                let (article, example) = condition_example(keyword);
                write!(
                    f,
                    "[{}:{}] syntax error: {} {} condition goes in parentheses: write '{}', \
                     or run 'jade fmt' to add them",
                    span.line, span.col, article, keyword, example
                )
            }
            JadeError::NotYetStatic { what, span } => {
                write!(f, "[{}:{}] jade cannot compile {} yet", span.line, span.col, what)
            }
            JadeError::InterfaceRemoved { span } => write!(
                f,
                "[{}:{}] `interface` was removed. It only checked that a type declared a set of methods and meant nothing at run time; a shared parent (`class Child(Parent)`) is what to reach for instead.",
                span.line, span.col
            ),
            JadeError::UnknownParent { child, parent, span } => write!(
                f,
                "[{}:{}] class '{}' inherits '{}', which is not a class in scope",
                span.line, span.col, child, parent
            ),
            JadeError::InheritedFieldClash { field, owner, other, span } => write!(
                f,
                "[{}:{}] field '{}' comes from both '{}' and '{}'; a field name may appear once across a class and everything it inherits",
                span.line, span.col, field, owner, other
            ),
            JadeError::InheritedMethodClash { method, first, second, span } => write!(
                f,
                "[{}:{}] '{}' and '{}' both supply a method named '{}'; define `{}` in the class itself to settle which one it runs",
                span.line, span.col, first, second, method, method
            ),
            JadeError::InheritanceCycle { chain, span } => write!(
                f,
                "[{}:{}] '{}' inherits itself: {}",
                span.line,
                span.col,
                chain.first().map(String::as_str).unwrap_or("?"),
                chain.join(" -> ")
            ),
            JadeError::InferenceError { message, span } => {
                write!(f, "[{}:{}] inference error: {}", span.line, span.col, message)
            }
            JadeError::NoInferenceBackend { span } => write!(
                f,
                "[{}:{}] no inference backend available — run `jade register` to \
                    choose a provider and set your API key",
                span.line, span.col
            ),
            JadeError::NotAPrompt { name, span } => {
                write!(f, "[{}:{}] '{}' is not a prompt variable", span.line, span.col, name)
            }
            JadeError::PromptOverflow { name, attempts, span } => write!(
                f,
                "[{}:{}] prompt '{}' failed to produce a valid typed value after {} attempt(s)",
                span.line, span.col, name, attempts
            ),
            JadeError::InvalidPipeStage { got, span } => write!(
                f,
                "[{}:{}] '|>' needs a function on its right, to call once per piece; got {}",
                span.line, span.col, got
            ),
            JadeError::WholeReplyStage { stage, fix, span } => write!(
                f,
                "[{}:{}] '?p |> {}' would call {} on each piece of the reply as the model \
                 writes it; to apply it to the whole reply, write {}",
                span.line, span.col, stage, stage, fix
            ),
            JadeError::PrefixDerefOnField { field, span } => write!(
                f,
                "[{}:{}] prefix '?' cannot be applied to a field — write 'obj.(?{})' or 'obj~>{}' instead",
                span.line, span.col, field, field
            ),
            JadeError::MovedPrompt { name, span, detail } => {
                let _ = name;
                write!(f, "[{}:{}] {detail}", span.line, span.col)
            }
            JadeError::DoubleDeref { span } => write!(
                f,
                "[{}:{}] a '?' inside another '?''s prompt: each '?' heads its own pipe over a reply; combine replies in a pipe fn, or name the reply first ('let r = ?p') and build the prompt from 'r'",
                span.line, span.col
            ),
            JadeError::KeyNotFound { key, span } => {
                write!(f, "[{}:{}] key '{}' not found in dict", span.line, span.col, key)
            }
            JadeError::DuplicateField { field, span } => write!(
                f,
                "[{}:{}] field '{}' is specified more than once in class literal",
                span.line, span.col, field
            ),
            JadeError::QuotedImport { path, span } => {
                let dotted = path.trim_end_matches(".jde").replace('/', "::");
                write!(
                    f,
                    "[{}:{}] quoted file imports were removed. Import by module name with `::` notation: `use {}` (a sibling `.jde` file, a subdir with `sub::name`, a stdlib package like `std::math`, or a registered `[lib]`/dependency).",
                    span.line, span.col, dotted
                )
            }
            JadeError::ImportAlias { span } => write!(
                f,
                "[{}:{}] the `as` import alias was removed; an import binds its module's last path segment automatically (`use sub::helper` binds `helper`).",
                span.line, span.col
            ),
            JadeError::ImportNotFound { path, span } => write!(
                f,
                "[{}:{}] cannot find import '{}': file not found",
                span.line, span.col, path
            ),
            JadeError::RemovedPackage { package, version, fix, span } => write!(
                f,
                "[{}:{}] {} was removed in {}; {}",
                span.line, span.col, package, version, fix
            ),
            JadeError::NotExported { package, name, span } => write!(
                f,
                "[{}:{}] package '{}' does not export '{}'; its jade.toml lists what other \
                 projects may use under [package] exports",
                span.line, span.col, package, name
            ),
            JadeError::UnknownFfiSymbol { module, symbol, suggestion, span } => {
                write!(
                    f,
                    "[{}:{}] the Rust package '{}' exports nothing named '{}'",
                    span.line, span.col, module, symbol
                )?;
                match suggestion {
                    Some(s) => write!(f, " — did you mean '{}'?", s)?,
                    None => write!(
                        f,
                        "; mark the function or struct #[jade::export] in the package, or call \
                         one it exports"
                    )?,
                }
                Ok(())
            }
            JadeError::SharedMutation { task, what, span } => write!(
                f,
                "[{}:{}] async function '{}' {}\n  \
                 tasks run concurrently on a shared heap, so this is a data race\n  \
                 help: pass the value in as a parameter and return the result instead",
                span.line, span.col, task, what
            ),
            JadeError::CircularImport { path, span } => write!(
                f,
                "[{}:{}] circular import detected: '{}' is already being imported",
                span.line, span.col, path
            ),
            JadeError::Exception { message, span } => {
                write!(f, "[{}:{}] unhandled exception: {}", span.line, span.col, message)
            }
            JadeError::NotAFuture { span } => {
                write!(f, "[{}:{}] 'await' applied to a non-Future value", span.line, span.col)
            }
            JadeError::DoubleAwait { span } => write!(
                f,
                "[{}:{}] cannot await the same Future more than once",
                span.line, span.col
            ),
            JadeError::TaskCancelled { span } => {
                write!(f, "[{}:{}] awaiting a cancelled task", span.line, span.col)
            }
            JadeError::AsyncPanic { message, span } => {
                write!(f, "[{}:{}] async task panicked: {}", span.line, span.col, message)
            }
            JadeError::IoError { message, span } => {
                write!(f, "[{}:{}] I/O error: {}", span.line, span.col, message)
            }
            JadeError::InFile { file, cause } => write!(f, "in \"{}\": {}", file, cause),
            JadeError::RecursionLimitExceeded { span } => {
                write!(f, "[{}:{}] recursion limit exceeded", span.line, span.col)
            }
        }
    }
}

/// Shorthand so every module can write `Result<T>` instead of `Result<T, JadeError>`.
pub type Result<T> = std::result::Result<T, JadeError>;
