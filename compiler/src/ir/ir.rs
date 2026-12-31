//! Structured IR shared by parsing, name resolution and type inference.
//! Only typed IR can be lowered to the backend's basic blocks.

use crate::frontend::error::{JadeError, Result, Span};
pub use crate::type_inferer::infer::Ty;
use crate::type_inferer::infer::{InstKey, StructType, Target};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Parsed names, arguments and source locations before attaching a target.
pub(crate) type DecoratorList = Vec<(String, Vec<(Option<String>, Expr)>, Span)>;

/// Purpose: This function finds the first dereference in a list of expressions.
fn first_prompt_deref_in<'a>(xs: impl Iterator<Item = &'a Expr>) -> Option<Span> {
    xs.map(first_prompt_deref).find(Option::is_some).flatten()
}

/// Purpose: This function finds a dereference anywhere in an expression, for
/// refusing one inside another's operand.
///
/// Outputs: the first dereference's span, or `None` when there is none.
pub(crate) fn first_prompt_deref(e: &Expr) -> Option<Span> {
    match &e.kind {
        ExprKind::PromptDeref { .. } => Some(e.span),
        ExprKind::Is { value: x, .. }
        | ExprKind::UnaryOp { operand: x, .. }
        | ExprKind::FieldAccess { object: x, .. }
        | ExprKind::Await { expr: x }
        | ExprKind::PromptLiteral { body: x } => first_prompt_deref(x),
        ExprKind::Function(_) => None,
        ExprKind::Decorator { callee, target, kwargs } => first_prompt_deref_in(
            [callee.as_ref(), target.as_ref()].into_iter().chain(kwargs.iter().map(|(_, v)| v)),
        ),
        ExprKind::Call { callee, args, kwargs } => first_prompt_deref_in(
            std::iter::once(callee.as_ref())
                .chain(args.iter())
                .chain(kwargs.iter().map(|(_, v)| v)),
        ),
        ExprKind::BinOp { left, right, .. } | ExprKind::Index { object: left, index: right } => {
            first_prompt_deref(left).or_else(|| first_prompt_deref(right))
        }
        ExprKind::RawPipe { value, stage } => {
            first_prompt_deref(value).or_else(|| first_prompt_deref(stage))
        }
        ExprKind::Sources { items } => first_prompt_deref_in(items.iter()),
        ExprKind::StructLiteral { base, fields, .. } => first_prompt_deref_in(
            base.as_deref().into_iter().chain(fields.iter().map(|(_, v, _)| v)),
        ),
        ExprKind::Array { elements } => first_prompt_deref_in(elements.iter()),
        ExprKind::FStr { parts } => first_prompt_deref_in(parts.iter().filter_map(|p| match p {
            FStrPart::Expr(x) => Some(x),
            _ => None,
        })),
        ExprKind::Dict { entries } => {
            first_prompt_deref_in(entries.iter().flat_map(|(k, v)| [k, v]))
        }
        ExprKind::Pipe { source, stages } => {
            if let Some(found) = first_prompt_deref(source) {
                return Some(found);
            }
            for st in stages {
                let found = first_prompt_deref_in(
                    std::iter::once(&st.callee).chain(st.kwargs.iter().map(|(_, v)| v)),
                );
                if found.is_some() {
                    return found;
                }
            }
            None
        }
        ExprKind::Integer(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Identifier(_) => None,
    }
}

pub(crate) fn apply_decorators(value: Expr, decorators: DecoratorList) -> Result<Expr> {
    let mut acc = value;
    for (name, dec_args, span) in decorators {
        // `@tools::register` arrived here normalized to "tools.register".
        // Rebuild it as a field access so it resolves exactly as a
        // hand-written `tools.register(v)` would.
        let mut parts = name.split('.');
        let mut callee =
            Expr::new(ExprKind::Identifier(parts.next().unwrap_or_default().to_string()), span);
        for part in parts {
            callee = Expr::new(
                ExprKind::FieldAccess { object: Box::new(callee), field: part.to_string() },
                span,
            );
        }
        let mut kwargs = Vec::new();
        for (kw, arg) in dec_args {
            match kw {
                Some(k) => kwargs.push((k, arg)),
                None => {
                    return Err(JadeError::FnKindRule {
                        reason: format!(
                            "a decorator's own arguments are keyword arguments, since the \
                             value it decorates is its one positional argument: write \
                             `@{}(name = ...)`",
                            name.replace('.', "::")
                        ),
                        span: arg.span,
                    });
                }
            }
        }
        acc = Expr::new(
            ExprKind::Decorator { callee: Box::new(callee), target: Box::new(acc), kwargs },
            span,
        );
    }
    Ok(acc)
}

/// Purpose: This function passes a class field's default through the field's
/// built-in type decorators, so `@float let rate = 1` in a class body holds
/// `float(1)`, the same call the line means outside a class.
///
/// Inputs:
/// - `decorators`: the field's decorators.
/// - `default`: the default as written.
///
/// Outputs: the default, inside one call per built-in type decorator, such as
/// `@int` or `@byte`.
pub(crate) fn apply_type_decorators(decorators: &DecoratorList, mut default: Expr) -> Expr {
    let span = default.span;
    for (n, _, _) in decorators.iter() {
        let is_type = matches!(
            n.as_str(),
            "int"
                | "float"
                | "str"
                | "bool"
                | "char"
                | "byte"
                | "short"
                | "ushort"
                | "int32"
                | "uint32"
                | "long"
                | "ulong"
                | "float32"
                | "double"
        );
        if is_type {
            default = Expr::new(
                ExprKind::Call {
                    callee: Box::new(Expr::new(ExprKind::Identifier(n.clone()), span)),
                    args: vec![default],
                    kwargs: vec![],
                },
                span,
            );
        }
    }
    default
}

/// Purpose: This enum holds which kind of function a definition declares, by
/// the keyword in front of its `fn` (`design/v2-pipe-fns-and-processes.md`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FnKind {
    /// `fn`: an ordinary function.
    #[default]
    Plain,
    /// `decorator fn`: one parameter without a default, the decorated value;
    /// the only kind that goes after `@`.
    Decorator,
    /// `pipe fn`: a source (no parameter without a default) or a stage (one,
    /// the stream coming in); the only kind that follows `|>`, and the only
    /// kind that may `yield`.
    Pipe,
}

impl FnKind {
    /// Purpose: This function gives the keyword a definition of this kind
    /// writes before `fn`, empty for a plain one.
    pub fn keyword(self) -> &'static str {
        match self {
            FnKind::Plain => "",
            FnKind::Decorator => "decorator ",
            FnKind::Pipe => "pipe ",
        }
    }
}

/// A field declaration inside a `struct` body.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StructFieldDef {
    /// Bare `name,` — required, no default.
    Required(String),
    /// `let name = expr` — optional, has a default value expression.
    Let { name: String, default: Expr },
    /// `prompt name = expr` — optional prompt field; default must eval to a string.
    Prompt { name: String, default: Expr },
}

impl StructFieldDef {
    pub fn name(&self) -> &str {
        match self {
            StructFieldDef::Required(name) => name,
            StructFieldDef::Let { name, .. } => name,
            StructFieldDef::Prompt { name, .. } => name,
        }
    }
}

/// A part of an interpolated f-string expression.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FStrPart {
    /// A literal string segment between (or before/after) interpolation slots.
    Literal(String),
    /// An interpolated expression: the value is stringified at runtime.
    Expr(Expr),
}

/// A single arm of a `try/catch` statement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatchArm {
    /// If `Some(name)`, only catches exceptions whose struct `type_name` matches.
    /// If `None`, this is a catch-all arm that matches any raised value.
    pub catch_type: Option<String>,
    /// The variable name bound to the caught exception value inside the arm body.
    pub binding: String,
    pub body: Vec<Stmt>,
}

/// One ordered sequence preserves initialization order across imports.
/// The cache stores the declarations before whole program inference.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Ir {
    pub(crate) stmts: Vec<Stmt>,
    /// Every instance reached from `main`, with its parameter and return types.
    #[serde(skip)]
    pub instances: Vec<(InstKey, Vec<Ty>, Ty)>,
    /// Only populated when a shared expression has different types across calls.
    #[serde(skip)]
    pub(crate) instance_types: HashMap<usize, HashMap<InstKey, Ty>>,
    /// What every call resolved to, by instance and call node ID.
    #[serde(skip)]
    pub targets: HashMap<(InstKey, usize), Target>,
    /// Each global's resolved type.
    #[serde(skip)]
    pub globals: HashMap<String, Ty>,
    /// Each struct field's resolved type, by struct and field.
    #[serde(skip)]
    pub fields: HashMap<(String, String), Ty>,
    /// Every slot an instance made, resolved, by instance and the ID of
    /// the node that made it. A variable's type is its slot's, which can be
    /// wider than the expression that first set it: `let x = nil` later
    /// assigned `5` is `int?`.
    #[serde(skip)]
    pub slots: HashMap<(InstKey, usize), Ty>,
    /// Every struct type, built-in ones included, by name.
    #[serde(skip)]
    pub structs: HashMap<String, StructType>,
    /// Each class that has a destructor chain, with the `drop` instances to run
    /// when a value of it is freed: its own first, then its ancestors', nearest
    /// first, a shared ancestor's once and last.
    #[serde(skip)]
    pub drops: HashMap<String, Vec<InstKey>>,
    /// Every model `promptkit.model` names.
    #[serde(skip)]
    pub models: Vec<String>,
}

pub type Program = Ir;

impl Ir {
    pub fn new(stmts: Vec<Stmt>) -> Self {
        Self { stmts, ..Self::default() }
    }

    pub fn stmts(&self) -> &[Stmt] {
        &self.stmts
    }
    pub fn stmts_mut(&mut self) -> &mut Vec<Stmt> {
        &mut self.stmts
    }
    pub fn into_stmts(self) -> Vec<Stmt> {
        self.stmts
    }

    pub fn functions(&self) -> impl Iterator<Item = &Stmt> {
        self.stmts
            .iter()
            .map(Stmt::definition)
            .filter(|s| matches!(s, Stmt::FnDef { .. } | Stmt::AsyncFnDef { .. }))
    }
    pub fn constants(&self) -> impl Iterator<Item = &Stmt> {
        self.stmts.iter().filter(|s| matches!(s.definition(), Stmt::Let { .. }))
    }
    pub fn classes(&self) -> impl Iterator<Item = &Stmt> {
        self.stmts.iter().filter(|s| matches!(s, Stmt::StructDef { .. }))
    }
    pub fn imports(&self) -> impl Iterator<Item = &Stmt> {
        self.stmts.iter().filter(|s| matches!(s, Stmt::Use { .. } | Stmt::FromUse { .. }))
    }
    pub fn type_of<'a>(&'a self, instance: &InstKey, expr: &'a Expr) -> Option<&'a Ty> {
        if let Some(t) = &expr.typ3 {
            return Some(t);
        }
        self.instance_types.get(&expr.id)?.get(instance)
    }

    pub fn target(&self, instance: &InstKey, expr: &Expr) -> Option<&Target> {
        self.targets.get(&(instance.clone(), expr.id))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Signature {
    pub public: bool,
    pub params: Vec<Option<Ty>>,
    pub result: Option<Ty>,
}

/// Purpose: This struct holds what a class body says about its members
/// beyond their definitions.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClassMembers {
    pub public: Vec<String>,
    pub field_types: Vec<(String, Ty)>,
    /// Each decorated member, by name, with the names of its decorators in
    /// written order. A type name gives a field its type.
    pub decorators: Vec<(String, Vec<String>)>,
    /// Methods the body declares without a body, defined as `fn Name::m(…)`
    /// elsewhere. A declared constructor appears as `new`.
    pub declared: Vec<String>,
}

impl ClassMembers {
    /// Purpose: This function says whether a member is marked `pub`.
    ///
    /// Inputs:
    /// - `name`: the member.
    ///
    /// Outputs: true for a member declared with `pub`.
    pub fn is_public(&self, name: &str) -> bool {
        self.public.iter().any(|member| member == name)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Stmt {
    /// `let name = expr`
    Let {
        typ3: Option<Ty>,
        name: String,
        value: Expr,
        span: Span,
    },

    /// `fn name(param, param = default, ...) { body }`
    FnDef {
        name: String,
        /// Each entry is `(param_name, default_expr)`. Required params have `None`.
        params: Vec<(String, Option<Expr>)>,
        body: Vec<Stmt>,
        /// `fn`, `decorator fn` or `pipe fn`.
        #[serde(default)]
        kind: FnKind,
        signature: Signature,
        span: Span,
    },

    /// `return expr` or bare `return`
    /// `yield expr` — append a value to the stream this function produces.
    ///
    /// A function whose body contains a `yield` returns a `stream` rather than
    /// its declared value: the body runs to completion filling a buffer, and
    /// the caller reads the buffer. That is the whole model — a stream *is* a
    /// buffer, not a one-shot channel — so reading one twice gives the same
    /// values twice, and there is no rule about what a second read means.
    Yield {
        value: Expr,
        span: Span,
    },

    Return {
        value: Option<Expr>,
        span: Span,
    },

    /// `if (condition) { then_body } else { else_body }`
    If {
        condition: Expr,
        then_body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
        span: Span,
    },

    /// `while (condition) { body }`
    While {
        condition: Expr,
        body: Vec<Stmt>,
        span: Span,
    },

    /// `for var in iterable { body }`
    For {
        var: String,
        iterable: Expr,
        body: Vec<Stmt>,
        span: Span,
    },

    /// `break` — leave the innermost loop.
    Break {
        span: Span,
    },

    /// `continue` — go on to the innermost loop's next iteration.
    Continue {
        span: Span,
    },

    /// `name = expr` — reassign an existing variable (or introduce one) in the global env
    Assign {
        name: String,
        value: Expr,
        span: Span,
    },

    /// `class Name(Parent, …) { field, … }`: the data half of a class. The
    /// parser splits a class body into this, an `ExtendBlock` of the methods
    /// written in it, and a top-level `FnDef` named `Name::new` for a
    /// constructor, so the stages after it see the shapes they always did.
    StructDef {
        name: String,
        /// The fields as the body wrote them. The per-file pass flattens the
        /// list, every inherited field first, so nothing after it has to walk
        /// a chain of parents to build a value or find a field; a parent from
        /// another file is folded in by `fill_struct_literal_defaults` once
        /// imports are merged. It also rewrites each default the way it
        /// rewrites any expression.
        fields: Vec<StructFieldDef>,
        /// Classes this one inherits, in written order. A name may be bare
        /// (`Animal`) or qualified for an imported one (`shapes.Animal`).
        /// Empty for a class that inherits nothing. The import pass renames it
        /// as it renames any type reference; it is read afterwards to work out
        /// each class's full ancestry, which a typed `catch` arm needs.
        parents: Vec<String>,
        /// What the class body says about its members beyond their definitions.
        #[serde(default)]
        members: ClassMembers,
        span: Span,
    },

    /// A class's methods: the ones written in its body, or one written outside
    /// it as `fn TypeName::method(…) { … }`. Each method's first parameter is
    /// `self`, which the parser adds.
    ExtendBlock {
        type_name: String,
        methods: Vec<Stmt>,
        /// True for `fn TypeName::method(…)`, a definition outside the class
        /// body, which the body must declare.
        #[serde(default)]
        outside: bool,
        span: Span,
    },

    /// `object.field = expr` — mutate a field on a struct instance
    FieldAssign {
        object: String,
        field: String,
        value: Expr,
        span: Span,
    },

    /// `name[index] = expr` — mutate an element of an array
    IndexAssign {
        name: String,
        index: Expr,
        value: Expr,
        span: Span,
    },

    /// `prompt name = expr` — declare a prompt value from a string expression.
    PromptDecl {
        name: String,
        body: Expr,
        span: Span,
    },

    /// `grammar Name = expr`: declare a grammar, which constrains how the model
    /// writes a reply: `?p |> Name`. `expr` is a compiled grammar, such as
    /// `gbnf.compile("...")`; the merge step compiles it and removes the
    /// declaration, so the checker never sees one (`src/infer/rewrite.rs`).
    GrammarDecl {
        name: String,
        body: Expr,
        span: Span,
    },

    /// `use "path/to/file.jde"` — import all top-level definitions from another file.
    /// Also accepts `::` notation: `use std::time` → path `"std/time"`.
    /// `as_name` binds the module under that name; if absent, the stem of the path is used.
    /// stdlib packages are unaffected (they always bind under their own `global_name`).
    /// `path_is_string` is true when the user wrote `use "..."` (string literal form).
    Use {
        path: String,
        as_name: Option<String>,
        path_is_string: bool,
        span: Span,
    },

    /// `from std::time use now, sleep` — import specific names directly into scope.
    /// Path follows the same rules as `Use` (string literal or `::` notation).
    FromUse {
        path: String,
        names: Vec<String>,
        path_is_string: bool,
        span: Span,
    },

    /// `raise expr` — raise any value as an exception.
    Raise {
        value: Expr,
        span: Span,
    },

    /// `try { body } catch Type e { arm } ... catch e { arm }`
    TryCatch {
        body: Vec<Stmt>,
        arms: Vec<CatchArm>,
        span: Span,
    },

    /// `async fn name(param, param = default, ...) { body }`, or `async pipe fn`.
    AsyncFnDef {
        name: String,
        /// Each entry is `(param_name, default_expr)`. Required params have `None`.
        params: Vec<(String, Option<Expr>)>,
        body: Vec<Stmt>,
        /// `Plain` for `async fn`, `Pipe` for `async pipe fn`.
        #[serde(default)]
        kind: FnKind,
        signature: Signature,
        span: Span,
    },

    /// A bare expression used as a statement, e.g. a method call whose return
    /// value is discarded: `obj.method(args)`.
    Expr(Expr),
}

/// An expression: what it is, and where the source wrote it.
///
/// One tree serves every stage. The parser builds it, the per-file pass in
/// `type_inferer/resolve.rs` rewrites a few shapes in place (a pipe chain into
/// one `Pipe`, a converter around a dereference into a typed `PromptDeref`, a
/// class literal's defaults filled in), and the import pass, the whole-program
/// inferer and MIR share the same expression IDs across all instances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Expr {
    #[serde(skip)]
    pub typ3: Option<Ty>,
    #[serde(skip)]
    pub(crate) id: usize,
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    /// Purpose: This function builds an expression node.
    ///
    /// Inputs:
    /// - `kind`: what the expression is.
    /// - `span`: where it was written.
    ///
    /// Outputs: the node.
    pub fn new(kind: ExprKind, span: Span) -> Self {
        Expr { kind, span, id: 0, typ3: None }
    }
}

/// What an expression is.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExprKind {
    /// The original named function before its decorators run.
    Function(Box<Stmt>),
    Decorator {
        callee: Box<Expr>,
        target: Box<Expr>,
        kwargs: Vec<(String, Expr)>,
    },
    /// `value is Class`: whether a value holds that class or a descendant.
    Is {
        value: Box<Expr>,
        class: String,
    },

    /// An integer literal, e.g. `42`
    Integer(i64),

    /// A float literal, e.g. `3.14`
    Float(f64),

    /// A boolean literal, e.g. `true` or `false`
    Bool(bool),

    /// A string literal, e.g. `"hello"`
    Str(String),

    /// A reference to a variable or function, e.g. `add`
    Identifier(String),

    /// A function call, e.g. `add(1, 2)` or `f(x)`
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
        /// Keyword arguments: `name = expr` pairs, e.g. `foo(a = 1, b = 2)`.
        #[serde(default)]
        kwargs: Vec<(String, Expr)>,
    },

    /// A binary operation, e.g. `1 + 1` or `a && b`
    BinOp {
        op: BinOpKind,
        left: Box<Expr>,
        right: Box<Expr>,
    },

    /// A unary operation, e.g. `~x`, `!flag`, `-n`
    UnaryOp {
        op: UnaryOpKind,
        operand: Box<Expr>,
    },

    /// A class literal, `Point { x: 1, y: 2 }`, or a copy of an existing value
    /// with some fields replaced: `Point { ...p, x: 99 }`.
    StructLiteral {
        type_name: String,
        /// The `...expr` of a copy-with literal, if there is one. At most one,
        /// and it comes first.
        ///
        /// It is carried through to MIR rather than expanded, so the expression
        /// is evaluated exactly once. Which fields it supplies depends on its
        /// class, which only the whole-program checker knows, so a field the
        /// literal leaves out is read from the base when the base's class has
        /// it and takes its declared default when it does not.
        base: Option<Box<Expr>>,
        /// Fields as `(name, value, is_prompt)`.
        ///
        /// The parser writes the fields the source named, each with
        /// `is_prompt` false. The per-file pass puts a literal of a class its
        /// file defines in definition order, marks prompt fields, and with no
        /// `base` adds the default of every field left out, so the list is
        /// complete; `fill_struct_literal_defaults` does the same for a class
        /// from another file once imports are merged. With a `base` it holds
        /// only the fields the source named.
        fields: Vec<(String, Expr, bool)>,
        /// The fields the source wrote, before any default was filled in. The
        /// per-file pass sets it; the parser leaves it empty. The class member
        /// rules read it: a literal outside a class may set only public fields,
        /// which `fields` alone cannot tell once defaults are in.
        #[serde(default)]
        given: Vec<String>,
    },

    /// Field access on a class value, e.g. `p.x` or `obj.method`
    FieldAccess {
        object: Box<Expr>,
        field: String,
    },

    /// Indexing, e.g. `s[0]` or `d["k"]`
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
    },

    /// An array literal, e.g. `[1, 2, 3]` or `[]`
    Array {
        elements: Vec<Expr>,
    },

    /// An interpolated string, e.g. `f"hello, {name}!"`
    FStr {
        parts: Vec<FStrPart>,
    },

    /// `prompt <expr>` — produce a prompt value from a string expression.
    /// Expression form of the `prompt p = "text"` declaration; valid anywhere an
    /// expression is allowed, e.g. `let p = prompt "text"` inside a function.
    PromptLiteral {
        body: Box<Expr>,
    },

    /// `?expr`: dereference a prompt, which runs the model. Called with a
    /// whole dereference as its one argument, a converter or a class asks the
    /// model for that shape: `toInt(?p)`, `City(?p)`. The per-file pass folds
    /// such a call into this node's `output_type`; the parser leaves it empty.
    /// Piped, `?p |> f` calls `f` once per piece of the reply as it arrives,
    /// and `?p |> G`, with a grammar, constrains the reply as it is written.
    PromptDeref {
        expr: Box<Expr>,
        /// The type a converter or class around the dereference names, `int`
        /// for `toInt(?p)` or `City` for `City(?p)`.
        output_type: Option<String>,
        /// Which surface syntax produced this node. Purely cosmetic: every
        /// form means the same thing and compiles identically; this only
        /// exists so that anything rendering the tree back to source can
        /// reproduce what was written.
        style: DerefStyle,
    },

    /// A dictionary literal, e.g. `{"key": 1, "other": 2}` or `{}`
    Dict {
        entries: Vec<(Expr, Expr)>,
    },

    /// `await expr`
    Await {
        expr: Box<Expr>,
    },

    /// `source |> f |> g(n = 2)`, a whole chain
    /// (`design/v2-pipe-fns-and-processes.md`).
    ///
    /// Each stage is a `pipe fn` called with the stream coming in as its one
    /// positional argument and its own keyword arguments, worked out once
    /// before the first piece; it yields what goes on. A source whose type is
    /// a stream gives its values as pieces, a call to a source at the moment
    /// each is yielded; any other source is one piece. The whole chain
    /// compiles into one loop nest. The per-file pass builds this from the
    /// parser's `RawPipe`.
    Pipe {
        source: Box<Expr>,
        stages: Vec<PipeStage>,
    },

    /// `value |> stage`, one pipe stage as the parser reads it: `a |> f |> g`
    /// nests as `RawPipe(RawPipe(a, f), g)`.
    ///
    /// Parser-only. The parser cannot build the flat `Pipe`, because the
    /// per-file pass checks each stage against what its name is first: a
    /// converter piped after a dereference, or a stage that is plainly not a
    /// function, is refused there with a message naming the fix. The per-file
    /// pass replaces every `RawPipe` with a `Pipe`, so no later stage sees
    /// one; a stage that does reports an internal error at its span.
    RawPipe {
        value: Box<Expr>,
        stage: Box<Expr>,
    },

    /// `?a, ?b |> foo`: several sources heading one pipe, as the parser reads
    /// them. Only a pipe's source holds one, and only at a statement, a `let`
    /// or an assignment, so `f(?a, ?b)` keeps its meaning. The first stage
    /// must be an `async pipe fn` with one positional parameter per source,
    /// each of which it reads with `for x in a`; `infer/rewrite.rs` turns the
    /// whole into `?foo(<a's reply as a handle>, …)` and nothing after it sees
    /// this node.
    Sources {
        items: Vec<Expr>,
    },
}

/// Purpose: This struct holds one stage of a pipe: the `pipe fn` it calls and
/// its keyword arguments. The stream coming in is its positional argument.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipeStage {
    /// The function, a name or `pkg.name`.
    pub callee: Expr,
    /// Its keyword arguments, worked out once before the first piece.
    pub kwargs: Vec<(String, Expr)>,
    pub span: Span,
    /// A tap, `|> ?x`: each piece is appended to `x`, a `str` variable or a
    /// `File`, and passed on unchanged. `callee` is `x`.
    #[serde(default)]
    pub tap: bool,
}

/// All binary operators Jade supports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BinOpKind {
    // Arithmetic
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    // Bitwise
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    // Logical
    And,
    Or,
    // Comparison
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    // Membership
    In,
    NotIn,
}

/// Which surface form a `PromptDeref` was written in.  All three spellings parse
/// to the same node; this records only which one the source used, so anything
/// rendering the IR back to source can reproduce it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DerefStyle {
    /// Prefix: `?p` — bare prompts only; never a field access.
    Prefix,
    /// Postfix: `obj.(?field)`
    DotParen,
    /// Postfix: `obj~>field`
    Squiggly,
}

/// All unary operators Jade supports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum UnaryOpKind {
    BitNot,
    Not,
    Neg,
}

// Calls reserve offsets 1 through 5 for implicit operations. The upper half
// separates a binding and its loop slots from its initializer's own slots.
const NODE_STRIDE: usize = 16;

impl Ir {
    pub(crate) fn index_nodes(&mut self) {
        let mut next = NODE_STRIDE;
        each_expr_mut(&mut self.stmts, &mut |e| {
            e.id = next;
            next += NODE_STRIDE;
        });
    }
}

impl Stmt {
    /// Declaration passes need the original function, even when its name binds a wrapper.
    pub(crate) fn definition(&self) -> &Stmt {
        if let Self::Let { value, .. } = self {
            let mut expr = value;
            while let ExprKind::Decorator { target, .. } = &expr.kind {
                expr = target;
            }
            if let ExprKind::Function(def) = &expr.kind {
                return def;
            }
        }
        self
    }

    pub(crate) fn binding_id(&self) -> usize {
        let value = match self {
            Self::Let { value, .. } | Self::Assign { value, .. } => value,
            Self::PromptDecl { body, .. } => body,
            Self::For { iterable, .. } => iterable,
            _ => unreachable!("only bindings introduce local slots"),
        };
        value.id + NODE_STRIDE / 2
    }
}

/// Purpose: This function calls `f` on every expression in a block, each
/// before the expressions inside it.
pub(crate) fn each_expr_mut(stmts: &mut [Stmt], f: &mut dyn FnMut(&mut Expr)) {
    visit_nodes(stmts, &mut |_| {}, f);
}

pub(crate) fn visit_nodes(
    stmts: &mut [Stmt],
    visit_stmt: &mut dyn FnMut(&mut Stmt),
    f: &mut dyn FnMut(&mut Expr),
) {
    for s in stmts {
        visit_stmt(s);
        each_in_stmt(s, visit_stmt, f);
    }
}

fn each_in_stmt(s: &mut Stmt, visit_stmt: &mut dyn FnMut(&mut Stmt), f: &mut dyn FnMut(&mut Expr)) {
    match s {
        Stmt::Let { value, .. }
        | Stmt::Assign { value, .. }
        | Stmt::Yield { value, .. }
        | Stmt::FieldAssign { value, .. }
        | Stmt::Raise { value, .. }
        | Stmt::Expr(value)
        | Stmt::GrammarDecl { body: value, .. }
        | Stmt::PromptDecl { body: value, .. } => walk_expr(value, visit_stmt, f),
        Stmt::Return { value: Some(v), .. } => walk_expr(v, visit_stmt, f),
        Stmt::IndexAssign { index, value, .. } => {
            walk_expr(index, visit_stmt, f);
            walk_expr(value, visit_stmt, f);
        }
        Stmt::FnDef { params, body, .. } | Stmt::AsyncFnDef { params, body, .. } => {
            for (_, d) in params.iter_mut() {
                if let Some(d) = d {
                    walk_expr(d, visit_stmt, f);
                }
            }
            visit_nodes(body, visit_stmt, f);
        }
        Stmt::If { condition, then_body, else_body, .. } => {
            walk_expr(condition, visit_stmt, f);
            visit_nodes(then_body, visit_stmt, f);
            if let Some(b) = else_body {
                visit_nodes(b, visit_stmt, f);
            }
        }
        Stmt::While { condition: x, body, .. } | Stmt::For { iterable: x, body, .. } => {
            walk_expr(x, visit_stmt, f);
            visit_nodes(body, visit_stmt, f);
        }
        Stmt::ExtendBlock { methods, .. } => visit_nodes(methods, visit_stmt, f),
        Stmt::TryCatch { body, arms, .. } => {
            visit_nodes(body, visit_stmt, f);
            for CatchArm { body, .. } in arms {
                visit_nodes(body, visit_stmt, f);
            }
        }
        Stmt::StructDef { fields, .. } => {
            for fd in fields {
                if let StructFieldDef::Let { default, .. }
                | StructFieldDef::Prompt { default, .. } = fd
                {
                    walk_expr(default, visit_stmt, f);
                }
            }
        }
        Stmt::Return { value: None, .. }
        | Stmt::Break { .. }
        | Stmt::Continue { .. }
        | Stmt::Use { .. }
        | Stmt::FromUse { .. } => {}
    }
}

/// Purpose: This function calls `f` on an expression, then on every one
/// inside it.
pub(crate) fn each_in_expr(e: &mut Expr, f: &mut dyn FnMut(&mut Expr)) {
    walk_expr(e, &mut |_| {}, f);
}

fn walk_expr(e: &mut Expr, visit_stmt: &mut dyn FnMut(&mut Stmt), f: &mut dyn FnMut(&mut Expr)) {
    f(e);
    match &mut e.kind {
        ExprKind::Function(def) => {
            visit_stmt(def);
            each_in_stmt(def, visit_stmt, f);
        }
        ExprKind::Decorator { callee, target, kwargs } => {
            walk_expr(callee, visit_stmt, f);
            walk_expr(target, visit_stmt, f);
            for (_, v) in kwargs {
                walk_expr(v, visit_stmt, f);
            }
        }
        ExprKind::Is { value: x, .. }
        | ExprKind::UnaryOp { operand: x, .. }
        | ExprKind::FieldAccess { object: x, .. }
        | ExprKind::Await { expr: x }
        | ExprKind::PromptLiteral { body: x } => walk_expr(x, visit_stmt, f),
        ExprKind::Call { callee, args, kwargs } => {
            walk_expr(callee, visit_stmt, f);
            for a in args {
                walk_expr(a, visit_stmt, f);
            }
            for (_, v) in kwargs {
                walk_expr(v, visit_stmt, f);
            }
        }
        ExprKind::BinOp { left, right, .. } | ExprKind::Index { object: left, index: right } => {
            walk_expr(left, visit_stmt, f);
            walk_expr(right, visit_stmt, f);
        }
        ExprKind::RawPipe { value, stage } => {
            walk_expr(value, visit_stmt, f);
            walk_expr(stage, visit_stmt, f);
        }
        ExprKind::Sources { items } => {
            for x in items {
                walk_expr(x, visit_stmt, f);
            }
        }
        ExprKind::StructLiteral { base, fields, .. } => {
            if let Some(b) = base {
                walk_expr(b, visit_stmt, f);
            }
            for (_, v, _) in fields {
                walk_expr(v, visit_stmt, f);
            }
        }
        ExprKind::Array { elements } => {
            for x in elements {
                walk_expr(x, visit_stmt, f);
            }
        }
        ExprKind::FStr { parts } => {
            for p in parts {
                if let FStrPart::Expr(x) = p {
                    walk_expr(x, visit_stmt, f);
                }
            }
        }
        ExprKind::Dict { entries } => {
            for (k, v) in entries {
                walk_expr(k, visit_stmt, f);
                walk_expr(v, visit_stmt, f);
            }
        }
        ExprKind::PromptDeref { expr, .. } => walk_expr(expr, visit_stmt, f),
        ExprKind::Pipe { source, stages } => {
            walk_expr(source, visit_stmt, f);
            for st in stages {
                walk_expr(&mut st.callee, visit_stmt, f);
                for (_, v) in &mut st.kwargs {
                    walk_expr(v, visit_stmt, f);
                }
            }
        }
        ExprKind::Integer(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Identifier(_) => {}
    }
}
