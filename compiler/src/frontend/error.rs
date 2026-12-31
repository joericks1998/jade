/// The CLI and fuzz tests use a larger thread stack for recursive compiler passes.
/// Debug builds need more space per stack frame.
#[cfg(debug_assertions)]
pub const COMPILER_STACK_SIZE: usize = 3 * 1024 * 1024 * 1024;
#[cfg(not(debug_assertions))]
pub const COMPILER_STACK_SIZE: usize = 256 * 1024 * 1024;

/// Source location with line and column numbers starting at 1.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

/// Suggest a Jade alternative when a name resembles a built-in function.
pub fn undefined_variable_hint(name: &str) -> &'static str {
    match name {
        "exit" => {
            "\n  Jade has no `exit`. An uncaught `raise` at the top level exits 1, \
             so write `if (code != 0) { raise \"failed\" }`."
        }
        _ => "",
    }
}

fn condition_example(keyword: &str) -> (&'static str, &'static str) {
    match keyword {
        "elif" => ("an", "elif (x == 0) {"),
        "while" => ("a", "while (running) {"),
        _ => ("an", "if (x > 0) {"),
    }
}

/// The receiver determines whether a missing name denotes a field, key or method.
/// A user-defined class can share a name with a built-in type such as `array`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FieldOwner {
    Struct,
    Dict,
    /// Built-in values without fields support method lookup only.
    Value,
}

/// Compiler and runtime diagnostics.
#[derive(Debug)]
pub enum JadeError {
    UnexpectedChar {
        ch: char,
        span: Span,
    },
    UnexpectedToken {
        expected: String,
        got: String,
        span: Span,
    },
    UnexpectedEof {
        span: Span,
    },

    /// File scope allows declarations only. Global bindings require `const`.
    TopLevelCode {
        span: Span,
    },
    LocalConst {
        span: Span,
    },
    MisplacedPub {
        span: Span,
    },
    UnknownPackageFn {
        package: String,
        name: String,
        available: Vec<String>,
        span: Span,
    },
    UndefinedVariable {
        name: String,
        span: Span,
    },

    DivisionByZero {
        span: Span,
    },
    RemainderByZero {
        span: Span,
    },
    InvalidShift {
        amount: i64,
        span: Span,
    },
    TypeError {
        message: String,
        span: Span,
    },
    LiteralOverflow {
        span: Span,
    },

    /// The lexer distinguishes missing digits from invalid digits after `0x`.
    BadHexLiteral {
        reason: String,
        span: Span,
    },
    ArityMismatch {
        expected: usize,
        got: usize,
        span: Span,
    },

    ReturnOutsideFunction {
        span: Span,
    },
    YieldOutsideFunction {
        span: Span,
    },
    BreakOutsideLoop {
        span: Span,
    },
    ContinueOutsideLoop {
        span: Span,
    },
    YieldAndReturn {
        span: Span,
    },
    NestedFunction {
        span: Span,
    },
    IntegerOverflow {
        span: Span,
    },

    NotAStruct {
        span: Span,
    },
    UndefinedField {
        type_name: String,
        field: String,
        owner: FieldOwner,
        span: Span,
    },
    UndefinedType {
        name: String,
        span: Span,
    },
    MissingField {
        field: String,
        span: Span,
    },
    UnterminatedString {
        span: Span,
    },
    IndexOutOfBounds {
        index: i64,
        len: usize,
        span: Span,
    },

    StructRemoved {
        span: Span,
    },
    ExtendRemoved {
        span: Span,
    },
    SelfIsImplicit {
        span: Span,
    },
    ClassNotAtTopLevel {
        span: Span,
    },

    MisplacedDecorator {
        reason: String,
        span: Span,
    },
    FnKindRule {
        reason: String,
        span: Span,
    },
    GrammarRule {
        reason: String,
        span: Span,
    },
    ClosureRemoved {
        span: Span,
    },

    /// Parentheses around individual operands leave the full condition ungrouped.
    ConditionNeedsParens {
        keyword: &'static str,
        span: Span,
    },

    NotYetStatic {
        what: String,
        span: Span,
    },
    InterfaceRemoved {
        span: Span,
    },

    UnknownParent {
        child: String,
        parent: String,
        span: Span,
    },

    /// `owner` and `other` identify the two classes declaring the same field.
    InheritedFieldClash {
        field: String,
        owner: String,
        other: String,
        span: Span,
    },

    /// Two parents define the same method and the child supplies no override.
    InheritedMethodClash {
        method: String,
        first: String,
        second: String,
        span: Span,
    },
    InheritanceCycle {
        chain: Vec<String>,
        span: Span,
    },

    InferenceError {
        message: String,
        span: Span,
    },
    NoInferenceBackend {
        span: Span,
    },
    NotAPrompt {
        name: String,
        span: Span,
    },
    PromptOverflow {
        name: String,
        attempts: usize,
        span: Span,
    },

    InvalidPipeStage {
        got: String,
        span: Span,
    },

    /// The stage needs the complete model reply. `fix` gives the equivalent call.
    WholeReplyStage {
        stage: String,
        fix: String,
        span: Span,
    },
    PrefixDerefOnField {
        field: String,
        span: Span,
    },
    DoubleDeref {
        span: Span,
    },

    /// `detail` names the prompt and explains where ownership changed.
    MovedPrompt {
        name: String,
        span: Span,
        detail: String,
    },

    KeyNotFound {
        key: String,
        span: Span,
    },
    DuplicateField {
        field: String,
        span: Span,
    },

    QuotedImport {
        path: String,
        span: Span,
    },
    ImportAlias {
        span: Span,
    },
    ImportNotFound {
        path: String,
        span: Span,
    },
    RemovedPackage {
        package: String,
        version: String,
        fix: String,
        span: Span,
    },

    UnknownFfiSymbol {
        /// Local name bound by the import.
        module: String,
        symbol: String,
        /// Closest matching export from the Rust package.
        suggestion: Option<String>,
        span: Span,
    },
    NotExported {
        package: String,
        name: String,
        span: Span,
    },

    /// A spawned task can modify data still accessible to the caller.
    SharedMutation {
        task: String,
        what: String,
        span: Span,
    },
    CircularImport {
        path: String,
        span: Span,
    },

    Exception {
        message: String,
        span: Span,
    },

    NotAFuture {
        span: Span,
    },
    DoubleAwait {
        span: Span,
    },

    /// Cancellation ends the wait for a result. The task may continue running.
    TaskCancelled {
        span: Span,
    },
    AsyncPanic {
        message: String,
        span: Span,
    },

    IoError {
        message: String,
        span: Span,
    },

    /// Each nested import adds a path. The innermost error supplies the source location.
    InFile {
        file: String,
        cause: Box<JadeError>,
    },
    RecursionLimitExceeded {
        span: Span,
    },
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
            JadeError::LocalConst { span } => write!(
                f,
                "[{}:{}] syntax error: `const` is only allowed at file scope. Use `let` here",
                span.line, span.col
            ),
            JadeError::MisplacedPub { span } => {
                write!(
                    f,
                    "[{}:{}] syntax error: `pub` marks a top-level function or class member",
                    span.line, span.col
                )
            }
            JadeError::TopLevelCode { span } => write!(
                f,
                "[{}:{}] syntax error: executable code must be inside a function; global declarations use `const`",
                span.line, span.col
            ),
            JadeError::UnknownPackageFn { package, name, available, span } => {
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

pub type Result<T> = std::result::Result<T, JadeError>;
