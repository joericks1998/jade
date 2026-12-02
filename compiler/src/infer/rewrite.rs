//! Turning each prompt dereference into a call into the inference prelude.
//!
//! `?p` is syntax the checker types, as `str`, or as `T` for `toT(?p)`, and
//! nothing after the checker knows. Before the merged program is checked, this
//! pass adds `prelude.jde` to it, in a namespace of its own as any imported
//! module is, and replaces each dereference with a call into it:
//!
//! ```text
//! ?p          →  reply$N(__infer.text(p))
//! toInt(?p)   →  reply_int$N(__infer.text(p))
//! ?p |> f     →  reply_pieces$N(__infer.text(p)) |> f
//! ```
//!
//! The checker then checks the prelude's functions at the types they are called
//! with, MIR lowers them like any others, and only the handful of operations
//! the prelude asks of `__infer` reach the backend as something new.
//!
//! In a pipe, `reply_pieces` is a generator, so the pipe calls its stages on
//! each piece of the reply as the model writes it.
//!
//! A dereference into a class, `City(?p)`, or through a grammar, `g(?p)`, is
//! left as it is, and MIR names it as not compiled yet.

use std::collections::HashSet;

use crate::frontend::ast::{CatchArm, Expr, ExprKind, FStrPart, FnKind, Stmt, StructFieldDef};
use crate::frontend::error::Span;

/// The namespace id the prelude's names are mangled with, as `reply$<id>`.
/// Far above any id the import pass hands out, so the two never meet.
pub const PRELUDE_ID: u32 = u32::MAX - 7;

/// The prelude's source.
pub const PRELUDE: &str = include_str!("prelude.jde");

/// Purpose: This function adds the inference prelude to a program that
/// dereferences a prompt, and rewrites each dereference into a call into it.
///
/// Inputs:
/// - `stmts`: the merged program.
///
/// Outputs: the program, unchanged when it dereferences no prompt, or a message
/// when the prelude does not compile, which is a compiler bug.
pub fn inject(mut stmts: Vec<Stmt>) -> Result<Vec<Stmt>, String> {
    let mut found = Seen::for_program(&stmts);
    for s in &mut stmts {
        stmt(s, &mut found)?;
    }
    if !found.any {
        return Ok(stmts);
    }
    // The text every prompt starts with, which the prelude reads into the KV
    // cache once and pins there, as a function of the prelude's own.
    let source = format!(
        "{PRELUDE}\n// The text every prompt of this program starts with, which\n// src/infer/rewrite.rs found; the prelude pins it in the KV cache.\nfn pinned_text() {{\n    return \"{}\"\n}}\n",
        literal(&found.pinned())
    );
    let mut prelude =
        crate::mir::imports::namespace_source(&source, "the inference prelude", PRELUDE_ID)
            .map_err(|e| format!("internal compiler error in the inference prelude: {e}"))?;
    prelude.extend(stmts);
    Ok(prelude)
}

/// Purpose: This function says whether a program dereferences a prompt.
///
/// Inputs:
/// - `stmts`: the program.
///
/// Outputs: whether any `?p` appears in it.
pub fn dereferences(stmts: &[Stmt]) -> bool {
    let mut copy = stmts.to_vec();
    let mut found = Seen::for_program(stmts);
    for s in &mut copy {
        if stmt(s, &mut found).is_err() {
            return found.any;
        }
    }
    found.any
}

/// Purpose: This struct holds what the rewrite saw: whether the program
/// dereferences a prompt, and the text each prompt it can trace starts with.
#[derive(Default)]
struct Seen {
    /// A dereference was seen.
    any: bool,
    /// The fixed text at the start of every prompt the program builds: each
    /// `prompt` declaration, `prompt` expression and prompt field's default,
    /// and each dereference of something other than a name, which those
    /// already cover.
    starts: Vec<String>,
    /// Every `pipe fn` and `async pipe fn` in the program, by name.
    pipe_fns: HashSet<String>,
    /// The names bound to a pipe's output where the walk is: the program's
    /// globals, then the function being walked's own.
    pipe_vars: Vec<HashSet<String>>,
}

impl Seen {
    /// Purpose: This function starts a walk of a program: its pipe functions,
    /// and the globals bound to a pipe's output.
    fn for_program(stmts: &[Stmt]) -> Seen {
        let mut seen = Seen::default();
        for s in stmts {
            if let Stmt::FnDef { name, kind: FnKind::Pipe, .. }
            | Stmt::AsyncFnDef { name, kind: FnKind::Pipe, .. } = s
            {
                seen.pipe_fns.insert(name.clone());
            }
        }
        let mut globals = HashSet::new();
        seen.collect_pipe_vars(stmts, &mut globals, false);
        seen.pipe_vars.push(globals);
        seen
    }

    /// Purpose: This function notes each name a block binds to a pipe's
    /// output, `let s = numbers() |> double` or `let h = tail("log")`.
    fn collect_pipe_vars(&self, stmts: &[Stmt], out: &mut HashSet<String>, deep: bool) {
        for s in stmts {
            match s {
                Stmt::Let { name, value, .. } if self.is_pipe_value(value) => {
                    out.insert(name.clone());
                }
                Stmt::If { then_body, else_body, .. } if deep => {
                    self.collect_pipe_vars(then_body, out, deep);
                    if let Some(e) = else_body {
                        self.collect_pipe_vars(e, out, deep);
                    }
                }
                Stmt::While { body, .. } | Stmt::For { body, .. } if deep => {
                    self.collect_pipe_vars(body, out, deep)
                }
                Stmt::TryCatch { body, arms, .. } if deep => {
                    self.collect_pipe_vars(body, out, deep);
                    for a in arms {
                        self.collect_pipe_vars(&a.body, out, deep);
                    }
                }
                _ => {}
            }
        }
    }

    /// Purpose: This function says whether an expression is a pipe's output:
    /// a pipe, or a call to a pipe function.
    fn is_pipe_value(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Pipe { .. } => true,
            ExprKind::Call { callee, .. } => {
                matches!(&callee.kind, ExprKind::Identifier(n) if self.pipe_fns.contains(n))
            }
            _ => false,
        }
    }

    /// Purpose: This function says whether `?x` heads a pipe's output rather
    /// than a prompt: `x` a call to a pipe function, or a name bound to one.
    fn derefs_pipe(&self, x: &Expr) -> bool {
        match &x.kind {
            ExprKind::Identifier(n) => self.pipe_vars.iter().any(|vs| vs.contains(n)),
            _ => self.is_pipe_value(x),
        }
    }

    /// Purpose: This function notes the fixed text a prompt's text starts with.
    fn prompt(&mut self, body: &Expr) {
        self.starts.push(fixed_start(body).0);
    }

    /// Purpose: This function gives the text every prompt the program builds
    /// starts with: the longest common start of them all, "" when one starts
    /// with nothing fixed.
    fn pinned(&self) -> String {
        let mut it = self.starts.iter();
        let Some(first) = it.next() else { return String::new() };
        let mut common: &str = first;
        for s in it {
            let n = common.char_indices().zip(s.chars()).take_while(|((_, a), b)| a == b).count();
            let end = common.char_indices().nth(n).map_or(common.len(), |(i, _)| i);
            common = &common[..end];
        }
        common.to_string()
    }
}

/// Purpose: This function works out the text a string expression starts with,
/// fixed when the program is built: a literal, the literal start of an
/// f-string, and the left side of a `+`, and its right side too when the left
/// is all literal.
///
/// Outputs: the text, and whether it is the whole expression.
fn fixed_start(e: &Expr) -> (String, bool) {
    match &e.kind {
        ExprKind::Str(s) => (s.clone(), true),
        ExprKind::PromptLiteral { body } => fixed_start(body),
        ExprKind::BinOp { left, op: crate::frontend::ast::BinOpKind::Add, right } => {
            let (l, whole) = fixed_start(left);
            if !whole {
                return (l, false);
            }
            let (r, whole) = fixed_start(right);
            (l + &r, whole)
        }
        ExprKind::FStr { parts } => {
            let mut out = String::new();
            for p in parts {
                match p {
                    FStrPart::Literal(t) => out.push_str(t),
                    FStrPart::Expr(_) => return (out, false),
                }
            }
            (out, true)
        }
        _ => (String::new(), false),
    }
}

/// Purpose: This function writes text as the body of a Jade string literal,
/// with the escapes the lexer reads. Text holding another control character
/// gives "", which pins nothing.
fn literal(text: &str) -> String {
    if text.chars().any(|c| c.is_control() && !matches!(c, '\n' | '\t' | '\r')) {
        return String::new();
    }
    text.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\t', "\\t")
        .replace('\r', "\\r")
}

/// Purpose: This function names the prelude function a dereference becomes.
///
/// Inputs:
/// - `output_type`: the type a call around it names, `int` for `toInt(?p)`.
///
/// Outputs: the function's name before mangling, or `None` for a type the
/// prelude does not decode.
fn target(output_type: Option<&str>) -> Option<&'static str> {
    Some(match output_type {
        None | Some("str") => "reply",
        Some("int") => "reply_int",
        Some("float") => "reply_float",
        Some("bool") => "reply_bool",
        Some("char") => "reply_char",
        _ => return None,
    })
}

/// Purpose: This function builds an expression node.
fn node(kind: ExprKind, span: Span) -> Expr {
    Expr::new(kind, span)
}

/// Purpose: This function rewrites one expression and everything inside it.
///
/// Inputs:
/// - `e`: the expression.
/// - `found`: set when a dereference is seen.
///
/// Outputs: `Ok(())`, or an internal error for a pipe the per-file pass did
/// not flatten.
fn expr(e: &mut Expr, found: &mut Seen) -> Result<(), String> {
    match &mut e.kind {
        // `?s` on a pipe's output with no stages: a pipe of none, which runs it
        // and gives what it made.
        ExprKind::PromptDeref { expr: inner, output_type: None, grammar_expr: None, .. }
            if found.derefs_pipe(inner) =>
        {
            expr(inner, found)?;
            let inner = std::mem::replace(inner.as_mut(), node(ExprKind::Bool(false), e.span));
            e.kind = ExprKind::Pipe { source: Box::new(inner), stages: Vec::new() };
        }
        ExprKind::PromptDeref { expr: inner, output_type, grammar_expr, .. } => {
            if !matches!(inner.kind, ExprKind::Identifier(_) | ExprKind::FieldAccess { .. }) {
                found.prompt(inner);
            }
            expr(inner, found)?;
            if let Some(g) = grammar_expr {
                expr(g, found)?;
            }
            found.any = true;
            if grammar_expr.is_some() {
                return Ok(());
            }
            let Some(f) = target(output_type.as_deref()) else { return Ok(()) };
            let span = e.span;
            let text = text_of(inner, span);
            e.kind = ExprKind::Call {
                callee: Box::new(node(ExprKind::Identifier(format!("{f}${PRELUDE_ID}")), span)),
                args: vec![text],
                kwargs: Vec::new(),
            };
        }
        ExprKind::Is { value, .. } => expr(value, found)?,
        ExprKind::Call { callee, args, kwargs } => {
            expr(callee, found)?;
            for a in args {
                expr(a, found)?;
            }
            for (_, v) in kwargs {
                expr(v, found)?;
            }
        }
        ExprKind::BinOp { left, right, .. } => {
            expr(left, found)?;
            expr(right, found)?;
        }
        ExprKind::UnaryOp { operand, .. } => expr(operand, found)?,
        ExprKind::StructLiteral { base, fields, .. } => {
            if let Some(b) = base {
                expr(b, found)?;
            }
            for (_, v, _) in fields {
                expr(v, found)?;
            }
        }
        ExprKind::FieldAccess { object, .. } => expr(object, found)?,
        ExprKind::Index { object, index } => {
            expr(object, found)?;
            expr(index, found)?;
        }
        ExprKind::Array { elements } => {
            for x in elements {
                expr(x, found)?;
            }
        }
        ExprKind::FStr { parts } => {
            for p in parts {
                if let FStrPart::Expr(x) = p {
                    expr(x, found)?;
                }
            }
        }
        ExprKind::Dict { entries } => {
            for (k, v) in entries {
                expr(k, found)?;
                expr(v, found)?;
            }
        }
        ExprKind::Await { expr: x } => expr(x, found)?,
        ExprKind::PromptLiteral { body: x } => {
            found.prompt(x);
            expr(x, found)?
        }
        // `?p |> f`: the source becomes the prelude's generator of the reply's
        // pieces, so the pipe calls `f` on each as the model writes it.
        ExprKind::Pipe { source, stages } => {
            match &mut source.kind {
                // `?s |> f` on a pipe's output: `s` is the source.
                ExprKind::PromptDeref {
                    expr: inner,
                    output_type: None,
                    grammar_expr: None,
                    ..
                } if found.derefs_pipe(inner) => {
                    expr(inner, found)?;
                    let inner =
                        std::mem::replace(inner.as_mut(), node(ExprKind::Bool(false), e.span));
                    *source = Box::new(inner);
                }
                ExprKind::PromptDeref {
                    expr: inner,
                    output_type: None,
                    grammar_expr: None,
                    ..
                } => {
                    if !matches!(inner.kind, ExprKind::Identifier(_) | ExprKind::FieldAccess { .. })
                    {
                        found.prompt(inner);
                    }
                    expr(inner, found)?;
                    found.any = true;
                    let span = source.span;
                    source.kind = ExprKind::Call {
                        callee: Box::new(node(
                            ExprKind::Identifier(format!("reply_pieces${PRELUDE_ID}")),
                            span,
                        )),
                        args: vec![text_of(inner, span)],
                        kwargs: Vec::new(),
                    };
                }
                _ => expr(source, found)?,
            }
            for st in stages {
                expr(&mut st.callee, found)?;
                for (_, v) in &mut st.kwargs {
                    expr(v, found)?;
                }
            }
        }
        ExprKind::RawPipe { .. } => {
            return Err(format!(
                "[{}:{}] internal compiler error: a pipe reached the inference rewrite before \
                 the per-file pass flattened it",
                e.span.line, e.span.col
            ));
        }
        ExprKind::Integer(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Identifier(_) => {}
    }
    Ok(())
}

/// Purpose: This function builds `__infer.text(p)`, a prompt's text.
///
/// Inputs:
/// - `prompt`: the dereferenced expression.
/// - `span`: where.
///
/// Outputs: the call.
fn text_of(prompt: &Expr, span: Span) -> Expr {
    node(
        ExprKind::Call {
            callee: Box::new(node(
                ExprKind::FieldAccess {
                    object: Box::new(node(ExprKind::Identifier("__infer".into()), span)),
                    field: "text".into(),
                },
                span,
            )),
            args: vec![prompt.clone()],
            kwargs: Vec::new(),
        },
        span,
    )
}

/// Purpose: This function rewrites every expression in a block.
fn block(stmts: &mut [Stmt], found: &mut Seen) -> Result<(), String> {
    for s in stmts {
        stmt(s, found)?;
    }
    Ok(())
}

/// Purpose: This function rewrites every expression in one statement.
fn stmt(s: &mut Stmt, found: &mut Seen) -> Result<(), String> {
    match s {
        Stmt::Let { value, .. }
        | Stmt::Assign { value, .. }
        | Stmt::Yield { value, .. }
        | Stmt::FieldAssign { value, .. }
        | Stmt::Raise { value, .. }
        | Stmt::Expr(value) => expr(value, found),
        Stmt::PromptDecl { body, .. } => {
            found.prompt(body);
            expr(body, found)
        }
        Stmt::Return { value, .. } => match value {
            Some(v) => expr(v, found),
            None => Ok(()),
        },
        Stmt::IndexAssign { index, value, .. } => {
            expr(index, found)?;
            expr(value, found)
        }
        Stmt::FnDef { params, body, .. } | Stmt::AsyncFnDef { params, body, .. } => {
            for (_, d) in params {
                if let Some(d) = d {
                    expr(d, found)?;
                }
            }
            let mut own = HashSet::new();
            found.collect_pipe_vars(body, &mut own, true);
            found.pipe_vars.push(own);
            let r = block(body, found);
            found.pipe_vars.pop();
            r
        }
        Stmt::If { condition, then_body, else_body, .. } => {
            expr(condition, found)?;
            block(then_body, found)?;
            match else_body {
                Some(b) => block(b, found),
                None => Ok(()),
            }
        }
        Stmt::While { condition, body, .. } => {
            expr(condition, found)?;
            block(body, found)
        }
        Stmt::For { iterable, body, .. } => {
            expr(iterable, found)?;
            block(body, found)
        }
        Stmt::ExtendBlock { methods, .. } => block(methods, found),
        Stmt::TryCatch { body, arms, .. } => {
            block(body, found)?;
            for CatchArm { body, .. } in arms {
                block(body, found)?;
            }
            Ok(())
        }
        // A copy-with literal may take a field's default from the class when
        // its base lacks the field, so a default is rewritten like any value.
        Stmt::StructDef { fields, .. } => {
            for f in fields {
                if let StructFieldDef::Prompt { default, .. } = f {
                    found.prompt(default);
                }
                if let StructFieldDef::Let { default, .. }
                | StructFieldDef::Prompt { default, .. } = f
                {
                    expr(default, found)?;
                }
            }
            Ok(())
        }
        Stmt::Break { .. } | Stmt::Continue { .. } | Stmt::Use { .. } | Stmt::FromUse { .. } => {
            Ok(())
        }
    }
}

#[cfg(test)]
mod pinned_tests {
    use super::*;

    /// Purpose: This function gives the text the rewrite would pin for a
    /// program.
    fn pinned_for(src: &str) -> String {
        let tokens = crate::frontend::lexer::tokenize(src).unwrap();
        let program = crate::frontend::parser::parse(tokens).unwrap();
        let mut tree = crate::typechecker::resolve::resolve(program).unwrap();
        let mut found = Seen::default();
        for s in &mut tree.stmts {
            stmt(s, &mut found).unwrap();
        }
        assert!(found.any, "the program dereferences a prompt");
        found.pinned()
    }

    #[test]
    fn the_text_every_prompt_starts_with_is_pinned() {
        let src = "let notes = \"n\"\n\
                   prompt a = \"<sys>You are terse.</sys>\\nQ: \" + notes\n\
                   prompt b = f\"<sys>You are terse.</sys>\\nWhat is {notes}?\"\n\
                   print(?a)\nprint(?b)\n";
        assert_eq!(pinned_for(src), "<sys>You are terse.</sys>\n");
    }

    #[test]
    fn a_prompt_with_no_fixed_start_pins_nothing() {
        let src = "fn render() { return \"x\" }\n\
                   prompt a = \"<sys>You are terse.</sys>\"\n\
                   prompt b = render()\n\
                   print(?a)\nprint(?b)\n";
        assert_eq!(pinned_for(src), "");
        // A string dereferenced as it is counts as a prompt too.
        let src = "let x = \"y\"\nprompt a = \"head \" + x\nprint(?a)\nprint(?(x + \"head\"))\n";
        assert_eq!(pinned_for(src), "");
    }

    #[test]
    fn the_pinned_text_is_written_as_a_literal_the_lexer_reads_back() {
        let text = "a \"quoted\" \\ back\nnew\ttab";
        let src = format!("let s = \"{}\"\n", literal(text));
        let tokens = crate::frontend::lexer::tokenize(&src).unwrap();
        let program = crate::frontend::parser::parse(tokens).unwrap();
        let Stmt::Let { value, .. } = &program.stmts[0] else { panic!("a let") };
        assert_eq!(fixed_start(value), (text.to_string(), true));
        assert_eq!(
            literal("bell\u{7}"),
            "",
            "a control character the lexer cannot read pins nothing"
        );
    }
}
