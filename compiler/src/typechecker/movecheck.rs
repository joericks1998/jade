//! Refuses a prompt used after it moved.
//!
//! A prompt is the one value in Jade that owns something too expensive to
//! share by accident: its conversation, and the KV cache that holds it. So a
//! prompt has one owner at a time, as a `String` does in Rust. Binding it to a
//! second name, passing it to a function, returning it, or storing it in an
//! array, dict or object moves it; the old name is then unusable until it is
//! given a new prompt:
//!
//! ```text
//! prompt p = "hey"
//! prompt q = p     // p moves into q
//! print(?p)        // refused: p was moved into q
//! ```
//!
//! Reading a prompt does not move it: `?p` in any form, `p + "more"` (which
//! makes a new prompt), an f-string, a builtin such as `print(p)`, or a
//! `dovata::kv` function such as `kv.demote(p, kv.DISK)`.
//! Every other type keeps ordinary assignment. Its heap values are
//! reference-counted, so assigning one never copies its memory.
//!
//! The pass runs over the checked program, after `?p` has become calls into
//! the inference prelude (`infer/rewrite.rs`), and asks the checker's types
//! which names hold prompts, instance by instance. It follows control flow: a
//! prompt moved on one branch of an `if` is moved after it, and one moved in a
//! loop body is moved on the loop's next turn. A top-level prompt that a
//! function reads is a global the function may run after any move, so it
//! cannot be moved at all.

use std::collections::{HashMap, HashSet};

use super::infer::{FnKey, InstKey, Target, Ty, Typed};
use crate::frontend::ast::{Expr, ExprKind, FStrPart, Program, Stmt};
use crate::frontend::error::{JadeError, Span};

/// Purpose: This enum says what a prompt name holds at one point.
#[derive(Clone, Debug, PartialEq)]
enum State {
    /// Its prompt, usable.
    Owned,
    /// Nothing: its prompt moved, on every path here.
    Moved(Moved),
    /// Its prompt moved on some path here and not on another.
    MaybeMoved(Moved),
}

/// Purpose: This struct holds where a prompt moved, for the message.
#[derive(Clone, Debug)]
struct Moved {
    /// What it moved into: `q`, `a call to f`, `the return value`.
    into: String,
    /// Where.
    span: Span,
}

impl PartialEq for Moved {
    fn eq(&self, o: &Self) -> bool {
        self.into == o.into && (self.span.line, self.span.col) == (o.span.line, o.span.col)
    }
}

/// The prompt names in scope, and what each holds.
type Names = HashMap<String, State>;

/// Purpose: This function joins the states of two paths that meet.
fn join(a: &Names, b: &Names) -> Names {
    let mut out = a.clone();
    for (name, sb) in b {
        let s = match (a.get(name), sb) {
            (None, s) => s.clone(),
            (Some(sa), sb) if sa == sb => sa.clone(),
            (Some(State::Owned), State::Moved(m) | State::MaybeMoved(m))
            | (Some(State::Moved(m) | State::MaybeMoved(m)), _) => State::MaybeMoved(m.clone()),
            (Some(State::Owned), State::Owned) => State::Owned,
        };
        out.insert(name.clone(), s);
    }
    out
}

/// Purpose: This function joins any number of path states; `None` when there
/// are none, which is a point no path reaches.
fn join_all(states: impl IntoIterator<Item = Names>) -> Option<Names> {
    states.into_iter().reduce(|a, b| join(&a, &b))
}

/// Purpose: This function checks a program's prompts for use after a move.
///
/// Inputs:
/// - `program`: the checked program, the very tree `typed` was made from, since
///   the checker's answers are keyed by node address.
/// - `typed`: the checker's answers.
///
/// Outputs: the first use of a moved prompt, in instance order, as an error.
pub fn check(program: &Program, typed: &Typed) -> Result<(), JadeError> {
    let globals_read = names_read_by_functions(&program.stmts);
    for (key, params, _) in &typed.instances {
        let Some((names, body)) = body_of(&program.stmts, &key.func) else {
            continue;
        };
        let mut c = Checker {
            typed,
            key,
            top: key.func == FnKey::Main,
            globals_read: &globals_read,
            loops: Vec::new(),
        };
        let mut state = Names::new();
        for (name, ty) in names.iter().zip(params) {
            if matches!(ty, Ty::Prompt(_)) {
                state.insert(name.clone(), State::Owned);
            }
        }
        c.block(body, state)?;
    }
    Ok(())
}

/// Purpose: This function finds an instance's parameter names and body.
fn body_of<'a>(top: &'a [Stmt], func: &FnKey) -> Option<(Vec<String>, &'a [Stmt])> {
    let params = |ps: &[(String, Option<Expr>)]| ps.iter().map(|(n, _)| n.clone()).collect();
    match func {
        FnKey::Main => Some((Vec::new(), top)),
        FnKey::Named(name) => top.iter().find_map(|s| match s {
            Stmt::FnDef { name: n, params: ps, body, .. }
            | Stmt::AsyncFnDef { name: n, params: ps, body, .. }
                if n == name =>
            {
                Some((params(ps), body.as_slice()))
            }
            _ => None,
        }),
        FnKey::Method(ty, method) => top.iter().find_map(|s| match s {
            Stmt::ExtendBlock { type_name, methods, .. } if type_name == ty => {
                methods.iter().find_map(|m| match m {
                    Stmt::FnDef { name: n, params: ps, body, .. }
                    | Stmt::AsyncFnDef { name: n, params: ps, body, .. }
                        if n == method =>
                    {
                        Some((params(ps), body.as_slice()))
                    }
                    _ => None,
                })
            }
            _ => None,
        }),
    }
}

/// Purpose: This function collects the names function and method bodies use
/// without binding them: globals, as far as this pass can tell. A top-level
/// prompt among them may be read by a function whenever it runs, so the
/// program may not move it.
fn names_read_by_functions(top: &[Stmt]) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut each = |params: &[(String, Option<Expr>)], body: &[Stmt]| {
        let mut bound: HashSet<String> = params.iter().map(|(n, _)| n.clone()).collect();
        binds_block(body, &mut bound);
        let mut used = HashSet::new();
        mentions_block(body, &mut used);
        out.extend(used.into_iter().filter(|n| !bound.contains(n)));
    };
    for s in top {
        match s {
            Stmt::FnDef { params, body, .. } | Stmt::AsyncFnDef { params, body, .. } => {
                each(params, body)
            }
            Stmt::ExtendBlock { methods, .. } => {
                for m in methods {
                    if let Stmt::FnDef { params, body, .. }
                    | Stmt::AsyncFnDef { params, body, .. } = m
                    {
                        each(params, body);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Purpose: This function collects the names a body binds anywhere in it.
fn binds_block(body: &[Stmt], out: &mut HashSet<String>) {
    for s in body {
        match s {
            Stmt::Let { name, .. } | Stmt::PromptDecl { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::For { var, .. } => {
                out.insert(var.clone());
            }
            Stmt::TryCatch { arms, .. } => {
                for a in arms {
                    out.insert(a.binding.clone());
                }
            }
            _ => {}
        }
        let mut blocks = Vec::new();
        each_child(s, &mut |_| {}, &mut |b| blocks.push(b));
        for b in blocks {
            binds_block(b, out);
        }
    }
}

fn mentions_block(body: &[Stmt], out: &mut HashSet<String>) {
    for s in body {
        let (mut exprs, mut blocks) = (Vec::new(), Vec::new());
        each_child(s, &mut |e| exprs.push(e), &mut |b| blocks.push(b));
        for e in exprs {
            mentions_expr(e, out);
        }
        for b in blocks {
            mentions_block(b, out);
        }
    }
}

fn mentions_expr(e: &Expr, out: &mut HashSet<String>) {
    if let ExprKind::Identifier(n) = &e.kind {
        out.insert(n.clone());
    }
    each_subexpr(e, &mut |x| mentions_expr(x, out));
}

/// Purpose: This function calls `on_expr` on each expression a statement holds
/// directly and `on_block` on each block, without regard to order or flow.
fn each_child<'a>(
    s: &'a Stmt,
    on_expr: &mut dyn FnMut(&'a Expr),
    on_block: &mut dyn FnMut(&'a [Stmt]),
) {
    match s {
        Stmt::Let { value, .. }
        | Stmt::Yield { value, .. }
        | Stmt::Assign { value, .. }
        | Stmt::FieldAssign { value, .. }
        | Stmt::Raise { value, .. } => on_expr(value),
        Stmt::PromptDecl { body, .. } => on_expr(body),
        // The merge step removes every grammar declaration before checking.
        Stmt::GrammarDecl { .. } => {}
        Stmt::IndexAssign { index, value, .. } => {
            on_expr(index);
            on_expr(value);
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                on_expr(v);
            }
        }
        Stmt::If { condition, then_body, else_body, .. } => {
            on_expr(condition);
            on_block(then_body);
            if let Some(b) = else_body {
                on_block(b);
            }
        }
        Stmt::While { condition, body, .. } => {
            on_expr(condition);
            on_block(body);
        }
        Stmt::For { iterable, body, .. } => {
            on_expr(iterable);
            on_block(body);
        }
        Stmt::TryCatch { body, arms, .. } => {
            on_block(body);
            for a in arms {
                on_block(&a.body);
            }
        }
        Stmt::FnDef { body, .. } | Stmt::AsyncFnDef { body, .. } => on_block(body),
        Stmt::ExtendBlock { methods, .. } => on_block(methods),
        Stmt::Expr(e) => on_expr(e),
        Stmt::Break { .. }
        | Stmt::Continue { .. }
        | Stmt::StructDef { .. }
        | Stmt::Use { .. }
        | Stmt::FromUse { .. } => {}
    }
}

/// Purpose: This function calls `f` on each direct subexpression.
fn each_subexpr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    match &e.kind {
        ExprKind::Is { value, .. } => f(value),
        ExprKind::Integer(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Identifier(_) => {}
        ExprKind::Call { callee, args, kwargs } => {
            f(callee);
            args.iter().for_each(&mut *f);
            kwargs.iter().for_each(|(_, v)| f(v));
        }
        ExprKind::BinOp { left, right, .. } => {
            f(left);
            f(right);
        }
        ExprKind::UnaryOp { operand, .. } => f(operand),
        ExprKind::StructLiteral { base, fields, .. } => {
            if let Some(b) = base {
                f(b);
            }
            fields.iter().for_each(|(_, v, _)| f(v));
        }
        ExprKind::FieldAccess { object, .. } => f(object),
        ExprKind::Index { object, index } => {
            f(object);
            f(index);
        }
        ExprKind::Array { elements } => elements.iter().for_each(&mut *f),
        ExprKind::FStr { parts } => parts.iter().for_each(|p| {
            if let FStrPart::Expr(x) = p {
                f(x);
            }
        }),
        ExprKind::PromptLiteral { body } => f(body),
        ExprKind::PromptDeref { expr, grammar_expr, .. } => {
            f(expr);
            if let Some(g) = grammar_expr {
                f(g);
            }
        }
        ExprKind::Dict { entries } => entries.iter().for_each(|(k, v)| {
            f(k);
            f(v);
        }),
        ExprKind::Await { expr } => f(expr),
        ExprKind::Pipe { source, stages } => {
            f(source);
            for st in stages {
                f(&st.callee);
                st.kwargs.iter().for_each(|(_, v)| f(v));
            }
        }
        ExprKind::RawPipe { value, stage } => {
            f(value);
            f(stage);
        }
        ExprKind::Sources { items } => items.iter().for_each(&mut *f),
    }
}

/// Purpose: This struct holds one instance's walk.
struct Checker<'a> {
    typed: &'a Typed,
    key: &'a InstKey,
    /// Whether this is the program's top level, whose names are globals.
    top: bool,
    /// The names some function reads.
    globals_read: &'a HashSet<String>,
    /// For each enclosing loop, the states at its `break`s and `continue`s.
    loops: Vec<(Vec<Names>, Vec<Names>)>,
}

impl Checker<'_> {
    /// Purpose: This function says whether an expression is a prompt here.
    fn is_prompt(&self, e: &Expr) -> bool {
        let addr = e as *const Expr as usize;
        matches!(self.typed.types.get(&(self.key.clone(), addr)), Some(Ty::Prompt(_)))
    }

    /// Purpose: This function walks a block from a state.
    ///
    /// Outputs: the state after it, or `None` when no path leaves it normally:
    /// it returns, raises, breaks or continues on every path.
    fn block(&mut self, body: &[Stmt], mut s: Names) -> Result<Option<Names>, JadeError> {
        for st in body {
            match self.stmt(st, s)? {
                Some(next) => s = next,
                None => return Ok(None),
            }
        }
        Ok(Some(s))
    }

    fn stmt(&mut self, st: &Stmt, mut s: Names) -> Result<Option<Names>, JadeError> {
        match st {
            Stmt::Let { name, value, span } | Stmt::Assign { name, value, span } => {
                self.consume(value, &mut s, name, *span)?;
                self.bind(name, self.is_prompt(value), &mut s);
            }
            Stmt::PromptDecl { name, body, span } => {
                self.consume(body, &mut s, name, *span)?;
                self.bind(name, true, &mut s);
            }
            Stmt::GrammarDecl { .. } => {}
            Stmt::Yield { value, span } => self.consume(value, &mut s, "the stream", *span)?,
            Stmt::Return { value, span } => {
                if let Some(v) = value {
                    self.consume(v, &mut s, "the return value", *span)?;
                }
                return Ok(None);
            }
            Stmt::Raise { value, .. } => {
                self.read(value, &mut s)?;
                return Ok(None);
            }
            Stmt::FieldAssign { object, field, value, span } => {
                self.consume(value, &mut s, &format!("{object}.{field}"), *span)?;
            }
            Stmt::IndexAssign { name, index, value, span } => {
                self.read(index, &mut s)?;
                self.consume(value, &mut s, &format!("an element of {name}"), *span)?;
            }
            Stmt::If { condition, then_body, else_body, .. } => {
                self.read(condition, &mut s)?;
                let a = self.block(then_body, s.clone())?;
                let b = match else_body {
                    Some(e) => self.block(e, s)?,
                    None => Some(s),
                };
                return Ok(join_all(a.into_iter().chain(b)));
            }
            Stmt::While { condition, body, .. } => {
                return self.looped(s, |c, s| c.read(condition, s), None, body);
            }
            Stmt::For { var, iterable, body, .. } => {
                self.read(iterable, &mut s)?;
                return self.looped(s, |_, _| Ok(()), Some(var), body);
            }
            Stmt::Break { .. } => {
                if let Some((breaks, _)) = self.loops.last_mut() {
                    breaks.push(s);
                }
                return Ok(None);
            }
            Stmt::Continue { .. } => {
                if let Some((_, conts)) = self.loops.last_mut() {
                    conts.push(s);
                }
                return Ok(None);
            }
            Stmt::TryCatch { body, arms, .. } => {
                // An arm may start from any point in the body, so from the
                // join of where the body began and where it ended.
                let after = self.block(body, s.clone())?;
                let start = after.as_ref().map_or(s.clone(), |a| join(&s, a));
                let mut ends: Vec<Names> = after.into_iter().collect();
                for arm in arms {
                    let mut a = start.clone();
                    a.remove(&arm.binding);
                    if let Some(e) = self.block(&arm.body, a)? {
                        ends.push(e);
                    }
                }
                return Ok(join_all(ends));
            }
            Stmt::Expr(e) => self.read(e, &mut s)?,
            // Definitions are checked as instances of their own.
            Stmt::FnDef { .. }
            | Stmt::AsyncFnDef { .. }
            | Stmt::StructDef { .. }
            | Stmt::ExtendBlock { .. }
            | Stmt::Use { .. }
            | Stmt::FromUse { .. } => {}
        }
        Ok(Some(s))
    }

    /// Purpose: This function walks a loop: its body runs from the state
    /// before it and again from the state after one turn, so a move in the body
    /// meets a use on the next turn.
    fn looped(
        &mut self,
        s: Names,
        mut head: impl FnMut(&mut Self, &mut Names) -> Result<(), JadeError>,
        var: Option<&String>,
        body: &[Stmt],
    ) -> Result<Option<Names>, JadeError> {
        let mut entry = s;
        let mut exits = Vec::new();
        for _ in 0..2 {
            let mut at_head = entry.clone();
            head(self, &mut at_head)?;
            exits.push(at_head.clone());
            if let Some(v) = var {
                // The loop variable is a fresh binding each turn.
                at_head.remove(v);
            }
            self.loops.push((Vec::new(), Vec::new()));
            let end = self.block(body, at_head)?;
            let (breaks, conts) = self.loops.pop().unwrap_or_default();
            exits.extend(breaks);
            let next = join_all(end.into_iter().chain(conts));
            match next {
                Some(n) => entry = join(&entry, &n),
                None => break,
            }
        }
        Ok(join_all(exits))
    }

    /// Purpose: This function records a name's new value.
    fn bind(&self, name: &str, prompt: bool, s: &mut Names) {
        if prompt {
            s.insert(name.to_string(), State::Owned);
        } else {
            s.remove(name);
        }
    }

    /// Purpose: This function walks an expression whose value goes somewhere
    /// that keeps it: a prompt named bare here moves.
    fn consume(&self, e: &Expr, s: &mut Names, into: &str, span: Span) -> Result<(), JadeError> {
        if let ExprKind::Identifier(name) = &e.kind
            && self.is_prompt(e)
        {
            self.usable(name, e.span, s)?;
            if self.top && self.globals_read.contains(name) {
                return Err(JadeError::MovedPrompt {
                    name: name.clone(),
                    span: e.span,
                    detail: format!(
                        "prompt '{name}' cannot move: a function reads it as a global, and may run after the move; build a second prompt from its text instead, as 'prompt q = {name} + \"\"'"
                    ),
                });
            }
            if !self.top && !s.contains_key(name) {
                return Err(JadeError::MovedPrompt {
                    name: name.clone(),
                    span: e.span,
                    detail: format!(
                        "prompt '{name}' is a global, which a function cannot move; build a second prompt from its text instead, as 'prompt q = {name} + \"\"'"
                    ),
                });
            }
            s.insert(name.clone(), State::Moved(Moved { into: into.to_string(), span }));
            return Ok(());
        }
        self.read(e, s)
    }

    /// Purpose: This function walks an expression read in place.
    fn read(&self, e: &Expr, s: &mut Names) -> Result<(), JadeError> {
        match &e.kind {
            ExprKind::Identifier(name) => {
                if self.is_prompt(e) {
                    self.usable(name, e.span, s)?;
                }
                Ok(())
            }
            ExprKind::Call { callee, args, kwargs } => {
                self.read(callee, s)?;
                let addr = e as *const Expr as usize;
                // `dovata::kv`'s functions read a prompt's conversation, to
                // move its pages between tiers or say where they are: none
                // keeps the prompt.
                let builtin = match self.typed.targets.get(&(self.key.clone(), addr)) {
                    Some(Target::Builtin(_)) | None => true,
                    Some(Target::Instance(InstKey { func: FnKey::Named(n), .. })) => {
                        crate::stdlib::owner(n)
                            .is_some_and(|(lib, _)| lib.import_name() == "dovata/kv")
                    }
                    Some(Target::Instance(_) | Target::Dispatch(_)) => false,
                };
                let what = match &callee.kind {
                    ExprKind::Identifier(n) => format!("a call to {n}"),
                    ExprKind::FieldAccess { field, .. } => format!("a call to {field}"),
                    _ => "a call".to_string(),
                };
                for a in args.iter().chain(kwargs.iter().map(|(_, v)| v)) {
                    if builtin {
                        self.read(a, s)?;
                    } else {
                        self.consume(a, s, &what, a.span)?;
                    }
                }
                Ok(())
            }
            ExprKind::StructLiteral { base, fields, type_name, .. } => {
                if let Some(b) = base {
                    self.read(b, s)?;
                }
                for (f, v, _) in fields {
                    self.consume(v, s, &format!("a {type_name}'s {f}"), v.span)?;
                }
                Ok(())
            }
            ExprKind::Array { elements } => {
                for v in elements {
                    self.consume(v, s, "an array", v.span)?;
                }
                Ok(())
            }
            ExprKind::Dict { entries } => {
                for (k, v) in entries {
                    self.read(k, s)?;
                    self.consume(v, s, "a dict", v.span)?;
                }
                Ok(())
            }
            _ => {
                let mut r = Ok(());
                each_subexpr(e, &mut |x| {
                    if r.is_ok() {
                        r = self.read(x, s);
                    }
                });
                r
            }
        }
    }

    /// Purpose: This function refuses a prompt name whose prompt moved.
    fn usable(&self, name: &str, span: Span, s: &Names) -> Result<(), JadeError> {
        let (m, maybe) = match s.get(name) {
            Some(State::Moved(m)) => (m, false),
            Some(State::MaybeMoved(m)) => (m, true),
            _ => return Ok(()),
        };
        let when = if maybe { "may have moved" } else { "moved" };
        Err(JadeError::MovedPrompt {
            name: name.to_string(),
            span,
            detail: format!(
                "prompt '{name}' is used after it {when} into {} at {}:{}; a prompt has one owner, so use it where it went, or give '{name}' a new prompt",
                m.into, m.span.line, m.span.col
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::cli::check::check_detached;

    /// Purpose: This function checks a program and gives its error, if any.
    fn err(src: &str) -> Option<String> {
        check_detached(src).err()
    }

    #[test]
    fn a_prompt_used_after_it_moves_is_refused() {
        let e = err("prompt p = \"hey\"\nprompt q = p\nprint(?p)\n").expect("refused");
        assert!(e.contains("prompt 'p' is used after it moved into q at 2:1"), "{e}");
        let e =
            err("prompt p = \"hey\"\nlet q = p\nprint(?q)\nprint(p + \"!\")\n").expect("refused");
        assert!(e.contains("moved into q"), "{e}");
    }

    #[test]
    fn reading_a_prompt_does_not_move_it() {
        for src in [
            "prompt p = \"hey\"\nprint(?p)\nprint(?p)\n",
            "prompt p = \"hey\"\nprompt q = p + \" more\"\nprint(?p)\nprint(?q)\n",
            "prompt p = \"hey\"\nprint(p)\nprint(f\"{p}\")\nprint(?p)\n",
            "prompt p = \"hey\"\nprompt q = p\nprint(?q)\n",
            "let a = \"x\"\nlet b = a\nprint(a)\nprint(b)\n",
        ] {
            assert_eq!(err(src), None, "{src}");
        }
    }

    #[test]
    fn a_new_prompt_makes_a_moved_name_usable_again() {
        assert_eq!(
            err("prompt p = \"hey\"\nprompt q = p\np = prompt \"again\"\nprint(?p)\nprint(?q)\n"),
            None
        );
    }

    #[test]
    fn a_move_on_one_branch_or_in_a_loop_counts() {
        let e = err("prompt p = \"hey\"\nif (true) {\n    prompt q = p\n}\nprint(?p)\n")
            .expect("refused");
        assert!(e.contains("may have moved into q at 3:5"), "{e}");
        let e = err(
            "prompt p = \"hey\"\nlet i = 0\nwhile (i < 2) {\n    prompt q = p\n    i = i + 1\n}\n",
        )
        .expect("refused");
        assert!(e.contains("[4:16]"), "the second turn's move: {e}");
        // A branch that leaves does not reach the use.
        let ok = "fn f(p) {\n    if (true) {\n        prompt q = p\n        return ?q\n    }\n    return ?p\n}\nprompt p = \"hey\"\nprint(f(p))\n";
        assert_eq!(err(ok), None);
    }

    #[test]
    fn passing_a_prompt_to_a_function_moves_it() {
        let src = "fn ask(x) {\n    return ?x\n}\nprompt p = \"hey\"\nprint(ask(p))\nprint(?p)\n";
        let e = err(src).expect("refused");
        assert!(e.contains("moved into a call to ask at 5:11"), "{e}");
        let src = "fn ask(x) {\n    return ?x\n}\nprompt p = \"hey\"\nprint(ask(p))\n";
        assert_eq!(err(src), None);
    }

    #[test]
    fn a_prompt_a_function_reads_as_a_global_cannot_move() {
        let src = "prompt p = \"hey\"\nfn f() {\n    return ?p\n}\nprompt q = p\nprint(f())\n";
        let e = err(src).expect("refused");
        assert!(e.contains("prompt 'p' cannot move: a function reads it as a global"), "{e}");
    }
}
