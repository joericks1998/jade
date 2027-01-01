//! Checking statements and expressions inside one instance.
//!
//! An instance is checked with its parameters bound to the argument types it
//! was made for. Every `let` gets a slot, cached by the node's address so the
//! next pass reuses it. Reading a variable gives its slot's type, and assigning
//! one joins into it, so a variable has one type for its whole life. The only
//! way a variable's type differs from its slot's is narrowing: inside
//! `if (x != nil) { … }`, `x` is read as its non-optional type.

use std::collections::HashMap;

use super::ty::{FuncRef, SizedNum, Ty, with_article};
use super::{Checker, FnKey, InstKey, StaticTest, Target, addr, is_nil_literal};
use crate::frontend::ast::{
    BinOpKind, Expr, ExprKind, FStrPart, FnKind, PipeStage, Stmt, UnaryOpKind, split_marker,
};
use crate::frontend::error::Span;

/// Purpose: This struct holds the state of checking one instance's body.
pub(super) struct Frame {
    pub key: InstKey,
    /// Slots made in this instance, by node address.
    pub slots: HashMap<usize, Ty>,
    /// Local variables, innermost scope last.
    pub scopes: Vec<HashMap<String, Ty>>,
    /// Narrowed reads, innermost last: a name read as a narrower type here.
    pub narrowed: Vec<HashMap<String, Ty>>,
    pub ret: Ty,
    pub elem: Option<Ty>,
    pub is_main: bool,
}

impl<'a> Checker<'a> {
    /// Purpose: This function checks one instance's body.
    ///
    /// Inputs:
    /// - `key`: the instance.
    ///
    /// Outputs: none. Types land in slots; errors land in `self.error`.
    pub(super) fn check_instance(&mut self, key: &InstKey) {
        let site = self.lib_sites.get(key).cloned();
        let outer = std::mem::replace(&mut self.lib_site, site);
        self.check_instance_body(key);
        self.lib_site = outer;
    }

    /// Purpose: This function checks one instance's body, for `check_instance`.
    fn check_instance_body(&mut self, key: &InstKey) {
        let inst = self.instances.get_mut(key).expect("instance exists");
        let slots = std::mem::take(&mut inst.slots);
        let (params, ret, elem) = (inst.params.clone(), inst.ret.clone(), inst.elem.clone());
        let mut frame = Frame {
            key: key.clone(),
            slots,
            scopes: vec![HashMap::new()],
            narrowed: vec![HashMap::new()],
            ret,
            elem,
            is_main: key.func == FnKey::Main,
        };
        let body: &'a [Stmt] = match &key.func {
            FnKey::Main => self.top,
            FnKey::Named(n) => {
                let info = self.fns[n].clone();
                for ((p, _), t) in info.params.iter().zip(&params) {
                    frame.scopes[0].insert(p.clone(), t.clone());
                }
                info.body
            }
            FnKey::Method(t, n) => {
                let info = self.methods[&(t.clone(), n.clone())].clone();
                for ((p, _), t) in info.params.iter().zip(&params) {
                    frame.scopes[0].insert(p.clone(), t.clone());
                }
                info.body
            }
        };
        // A function's trailing bare expression is its return value:
        // `fn double(x) { x * 2 }` returns `x * 2`.
        let trailing = match body.last() {
            Some(Stmt::Expr(e)) if !frame.is_main && frame.elem.is_none() => Some(e),
            _ => None,
        };
        match trailing {
            Some(e) => {
                self.check_block(&body[..body.len() - 1], &mut frame, false);
                if self.error.is_none() {
                    let t = self.check_expr(e, &mut frame);
                    let r = frame.ret.clone();
                    self.unify(&r, &t, e.span, "this function's return values");
                }
            }
            None => {
                self.check_block(body, &mut frame, false);
                if !frame.is_main && frame.elem.is_none() && falls_off(body) {
                    let r = frame.ret.clone();
                    let _ = self.store.join(&r, &Ty::Nil);
                }
            }
        }
        if let Some(inst) = self.instances.get_mut(key) {
            inst.slots = frame.slots;
        }
    }

    /// Purpose: This function returns the slot cached for a node in this
    /// instance, making it the first time.
    ///
    /// Inputs:
    /// - `f`: the frame.
    /// - `node`: the node's address.
    ///
    /// Outputs: the slot.
    pub(super) fn slot(&mut self, f: &mut Frame, node: usize) -> Ty {
        if let Some(t) = f.slots.get(&node) {
            return t.clone();
        }
        let t = self.store.fresh();
        f.slots.insert(node, t.clone());
        t
    }

    /// Purpose: This function joins two types, reporting a mismatch in the
    /// words of what was being done.
    ///
    /// Inputs:
    /// - `a`, `b`: the types.
    /// - `span`: where.
    /// - `what`: a phrase saying what needed them to match.
    ///
    /// Outputs: the joined type, or `a` after reporting.
    pub(super) fn unify(&mut self, a: &Ty, b: &Ty, span: Span, what: &str) -> Ty {
        match self.store.join(a, b) {
            Ok(t) => t,
            Err(m) if m.recursive => {
                self.report(
                    span,
                    format!(
                        "a value cannot contain itself ({what}); point back at it through a \
                         class field instead"
                    ),
                );
                a.clone()
            }
            Err(m) => {
                let (l, r) = (self.store.resolve(&m.left), self.store.resolve(&m.right));
                let hint = mismatch_hint(&l, &r);
                self.report(span, format!("type mismatch in {what}: {l} and {r} do not mix{hint}"));
                a.clone()
            }
        }
    }

    /// Purpose: This function checks a block in a new scope.
    ///
    /// Inputs:
    /// - `body`: the statements.
    /// - `f`: the frame.
    /// - `scoped`: whether the block opens a scope; the top level of a body
    ///   already has one.
    ///
    /// Outputs: none.
    fn check_block(&mut self, body: &'a [Stmt], f: &mut Frame, scoped: bool) {
        if scoped {
            f.scopes.push(HashMap::new());
            f.narrowed.push(HashMap::new());
        }
        for s in body {
            self.check_stmt(s, f);
            if self.error.is_some() {
                break;
            }
        }
        if scoped {
            f.scopes.pop();
            f.narrowed.pop();
        }
    }

    /// Purpose: This function finds a variable's slot: a local, then a global.
    ///
    /// Inputs:
    /// - `f`: the frame.
    /// - `name`: the variable.
    ///
    /// Outputs: the slot, or `None` when no variable has that name.
    fn lookup_var(&self, f: &Frame, name: &str) -> Option<Ty> {
        for scope in f.scopes.iter().rev() {
            if let Some(t) = scope.get(name) {
                return Some(t.clone());
            }
        }
        self.globals.get(name).cloned()
    }

    /// Purpose: This function checks one statement.
    ///
    /// Inputs:
    /// - `s`: the statement.
    /// - `f`: the frame.
    ///
    /// Outputs: none.
    fn check_stmt(&mut self, s: &'a Stmt, f: &mut Frame) {
        match s {
            // The merge step removes every grammar declaration before checking.
            Stmt::GrammarDecl { .. } => {}
            Stmt::Let { name, value, span, .. } => {
                let t = self.check_expr(value, f);
                let slot = if f.is_main && f.scopes.len() == 1 {
                    self.globals[name].clone()
                } else {
                    let slot = self.slot(f, addr(s));
                    f.scopes.last_mut().expect("scope").insert(name.clone(), slot.clone());
                    slot
                };
                self.clear_narrowing(f, name);
                self.unify(&slot, &t, *span, &format!("'{name}'"));
            }
            Stmt::Assign { name, value, span } => {
                let t = self.check_expr(value, f);
                let slot = match self.lookup_var(f, name) {
                    Some(slot) => slot,
                    None => {
                        let slot = self.slot(f, addr(s));
                        f.scopes.last_mut().expect("scope").insert(name.clone(), slot.clone());
                        slot
                    }
                };
                self.clear_narrowing(f, name);
                self.accept(&slot, value, &t, *span, &format!("assigning to '{name}'"));
            }
            Stmt::PromptDecl { name, body, span } => {
                let t = self.check_expr(body, f);
                self.expect_text(&t, *span, "a prompt's text");
                // A promptkit prompt keeps its model; text is a plain prompt.
                let pt = match self.store.shallow(&t) {
                    Ty::Prompt(k) => Ty::Prompt(k),
                    _ => Ty::Prompt(None),
                };
                let slot = if f.is_main && f.scopes.len() == 1 {
                    self.globals[name].clone()
                } else {
                    let slot = self.slot(f, addr(s));
                    f.scopes.last_mut().expect("scope").insert(name.clone(), slot.clone());
                    slot
                };
                self.unify(&slot, &pt, *span, &format!("'{name}'"));
            }
            Stmt::FnDef { name, decorators, span, .. }
            | Stmt::AsyncFnDef { name, decorators, span, .. } => {
                if !f.is_main || f.scopes.len() > 1 {
                    self.report(
                        *span,
                        format!(
                            "'{name}' is defined inside a block; define functions at the top level \
                             of a file"
                        ),
                    );
                    return;
                }
                if !decorators.is_empty() {
                    // `@d fn g` makes `g` mean `d(g)`: the global holds what the
                    // decorators return, applied in the order they are written.
                    let mut cur = Ty::Func(FuncRef::Named(name.clone()));
                    for (dec, args) in decorators.iter().rev() {
                        self.check_decorator_name(dec, *span, f);
                        let mut tys = vec![cur];
                        for (k, a) in args {
                            if k.is_none() {
                                self.report(
                                    a.span,
                                    format!(
                                        "a decorator's own arguments are keyword arguments: write \
                                         `@{}(name = ...)`",
                                        dec.replace('.', "::")
                                    ),
                                );
                            }
                            tys.push(self.check_expr(a, f));
                        }
                        cur = self.call_name_with(dec, tys, *span, f, addr(s));
                    }
                    let slot = self.globals[name].clone();
                    self.unify(&slot, &cur, *span, &format!("decorated '{name}'"));
                }
            }
            Stmt::Return { value, span } => {
                let t = match value {
                    Some(v) => self.check_expr(v, f),
                    None => Ty::Nil,
                };
                if f.is_main {
                    self.report(*span, "'return' outside a function".to_string());
                    return;
                }
                let r = f.ret.clone();
                match value {
                    Some(v) => self.accept(&r, v, &t, *span, "this function's return values"),
                    None => {
                        self.unify(&r, &t, *span, "this function's return values");
                    }
                }
            }
            Stmt::Yield { value, span } => {
                let t = self.check_expr(value, f);
                match f.elem.clone() {
                    Some(e) => {
                        self.unify(&e, &t, *span, "this function's yielded values");
                    }
                    None => self.report(*span, "'yield' outside a function".to_string()),
                }
            }
            Stmt::If { condition, then_body, else_body, span } => {
                // Library code's `if (x is int)`: one branch per instance.
                if super::is_library_fn(&f.key.func) {
                    let answer = self.static_answer(condition, f);
                    match answer {
                        StaticTest::Known(true) => {
                            self.check_narrowed_block(then_body, f, HashMap::new());
                            return;
                        }
                        StaticTest::Known(false) => {
                            if let Some(e) = else_body {
                                self.check_narrowed_block(e, f, HashMap::new());
                            }
                            return;
                        }
                        // On a pass before the types settle, neither branch is
                        // checked: a later pass checks the instance again.
                        StaticTest::Unknown if !self.final_pass => return,
                        StaticTest::Unknown => {
                            self.report(
                                *span,
                                "internal compiler error: a type test whose type never settled"
                                    .to_string(),
                            );
                            return;
                        }
                        StaticTest::NotOne => {}
                    }
                }
                let c = self.check_expr(condition, f);
                self.unify(&c, &Ty::Bool, *span, "an if condition");
                let (then_narrow, else_narrow) = self.narrowing_of(condition, f);
                self.check_narrowed_block(then_body, f, then_narrow);
                match else_body {
                    Some(e) => self.check_narrowed_block(e, f, else_narrow),
                    // `if (x == nil) { return }` leaves `x` known to be there for
                    // the rest of the block.
                    None if exits(then_body) => {
                        let narrowed = f.narrowed.last_mut().expect("scope");
                        narrowed.extend(else_narrow);
                    }
                    None => {}
                }
            }
            Stmt::While { condition, body, span } => {
                let c = self.check_expr(condition, f);
                self.unify(&c, &Ty::Bool, *span, "a while condition");
                let (narrow, _) = self.narrowing_of(condition, f);
                self.check_narrowed_block(body, f, narrow);
            }
            Stmt::For { var, iterable, body, span } => {
                let it = self.check_expr(iterable, f);
                let elem = self.element_of(&it, *span, f, addr(s));
                f.scopes.push(HashMap::new());
                f.narrowed.push(HashMap::new());
                let slot = self.slot(f, addr(s) + 1);
                self.unify(&slot, &elem, *span, "the loop variable");
                f.scopes.last_mut().expect("scope").insert(var.clone(), slot);
                self.check_block(body, f, false);
                f.scopes.pop();
                f.narrowed.pop();
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => {}
            Stmt::StructDef { .. } | Stmt::ExtendBlock { .. } => {}
            Stmt::FieldAssign { object, field, value, span } => {
                let v = self.check_expr(value, f);
                let Some(obj) = self.lookup_var(f, object) else {
                    self.report(*span, format!("undefined variable '{object}'"));
                    return;
                };
                let ot = self.store.shallow(&obj);
                match ot {
                    Ty::Struct(sn) => match self.field_slot(&sn, field) {
                        Some(slot) => {
                            self.check_visible(f, &sn, field, false, *span);
                            let slot = if self.structs[&sn].prompt_fields.contains(field) {
                                self.expect_text(&v, *span, "a prompt field");
                                return;
                            } else {
                                slot
                            };
                            self.accept(&slot, value, &v, *span, &format!("field '{field}'"));
                        }
                        None => self.report(
                            *span,
                            format!(
                                "class '{}' has no field '{field}'",
                                super::ty::display_name(&sn)
                            ),
                        ),
                    },
                    Ty::Var(_) => {}
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(
                            *span,
                            format!(
                                "cannot set field '{field}' on {other}; only a class value has fields{}",
                                if matches!(other, Ty::Map(_)) {
                                    format!(", so write {object}[\"{field}\"] = … for a dict")
                                } else {
                                    String::new()
                                }
                            ),
                        );
                    }
                }
            }
            Stmt::IndexAssign { name, index, value, span } => {
                let i = self.check_expr(index, f);
                let v = self.check_expr(value, f);
                let Some(target) = self.lookup_var(f, name) else {
                    self.report(*span, format!("undefined variable '{name}'"));
                    return;
                };
                let tt = self.store.shallow(&target);
                match tt {
                    Ty::Array(e) => {
                        self.unify(&i, &Ty::Int, *span, "an array index");
                        self.accept(&e, value, &v, *span, &format!("an element of '{name}'"));
                    }
                    Ty::Map(e) => {
                        self.unify(&i, &Ty::Str, *span, "a dict key");
                        self.accept(&e, value, &v, *span, &format!("a value of '{name}'"));
                    }
                    Ty::Bytes => {
                        self.unify(&i, &Ty::Int, *span, "a bytes index");
                        self.unify(&v, &Ty::Int, *span, "an octet written into bytes");
                    }
                    Ty::Var(_) => {}
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(*span, format!("cannot assign by index into {other}"));
                    }
                }
            }
            Stmt::Use { .. } | Stmt::FromUse { .. } => {}
            Stmt::Raise { value, span } => {
                let t = self.check_expr(value, f);
                match self.store.shallow(&t) {
                    Ty::Struct(_) | Ty::Str | Ty::Error | Ty::Var(_) => {}
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(
                            *span,
                            format!(
                                "cannot raise {other}; raise a class value, or a string, which becomes a \
                                 RuntimeError"
                            ),
                        );
                    }
                }
            }
            Stmt::TryCatch { body, arms, span } => {
                self.check_block(body, f, true);
                for arm in arms {
                    f.scopes.push(HashMap::new());
                    f.narrowed.push(HashMap::new());
                    let bound = match &arm.catch_type {
                        Some(t) => {
                            if !self.structs.contains_key(t) {
                                self.report(*span, format!("unknown type '{t}' in catch"));
                            }
                            Ty::Struct(t.clone())
                        }
                        None => Ty::Error,
                    };
                    f.scopes.last_mut().expect("scope").insert(arm.binding.clone(), bound);
                    self.check_block(&arm.body, f, false);
                    f.scopes.pop();
                    f.narrowed.pop();
                }
            }
            Stmt::Expr(e) => {
                self.check_expr(e, f);
            }
        }
    }

    /// Purpose: This function checks a block with some names read as narrower types.
    ///
    /// Inputs:
    /// - `body`: the block.
    /// - `f`: the frame.
    /// - `narrow`: names and the types they are read as inside the block.
    ///
    /// Outputs: none.
    fn check_narrowed_block(
        &mut self,
        body: &'a [Stmt],
        f: &mut Frame,
        narrow: HashMap<String, Ty>,
    ) {
        f.scopes.push(HashMap::new());
        f.narrowed.push(narrow);
        self.check_block(body, f, false);
        f.scopes.pop();
        f.narrowed.pop();
    }

    /// Purpose: This function stops narrowing a name once it is assigned.
    ///
    /// Inputs:
    /// - `f`: the frame.
    /// - `name`: the variable.
    ///
    /// Outputs: none.
    fn clear_narrowing(&self, f: &mut Frame, name: &str) {
        for n in f.narrowed.iter_mut() {
            n.remove(name);
        }
    }

    /// Purpose: This function works out what a condition narrows in each branch.
    ///
    /// Inputs:
    /// - `cond`: the condition.
    /// - `f`: the frame.
    ///
    /// Outputs: the names narrowed when the condition is true, and when it is false.
    fn narrowing_of(
        &mut self,
        cond: &Expr,
        f: &Frame,
    ) -> (HashMap<String, Ty>, HashMap<String, Ty>) {
        let mut yes = HashMap::new();
        let mut no = HashMap::new();
        match &cond.kind {
            ExprKind::BinOp { op: op @ (BinOpKind::Ne | BinOpKind::Eq), left, right } => {
                let name = match (&left.kind, &right.kind) {
                    (ExprKind::Identifier(n), _) if is_nil_literal(right) => Some(n),
                    (_, ExprKind::Identifier(n)) if is_nil_literal(left) => Some(n),
                    _ => None,
                };
                if let Some(n) = name
                    && let Some(slot) = self.read_var(f, n)
                    && let Ty::Opt(inner) = self.store.shallow(&slot)
                {
                    if matches!(op, BinOpKind::Ne) {
                        yes.insert(n.clone(), *inner);
                    } else {
                        no.insert(n.clone(), *inner);
                    }
                }
            }
            // Library code's `if (x is str)`, with `x` a `str?`, reads `x` as a
            // str inside and as nil outside; `x is nil` the other way round.
            ExprKind::Is { value, class }
                if let Some(want) = super::builtin_test_type(class)
                    && super::is_library_fn(&f.key.func) =>
            {
                if let ExprKind::Identifier(n) = &value.kind
                    && let Some(slot) = self.read_var(f, n)
                    && let Ty::Opt(inner) = self.store.shallow(&slot)
                {
                    let inner = self.store.resolve(&inner);
                    if want == inner {
                        yes.insert(n.clone(), inner);
                        no.insert(n.clone(), Ty::Nil);
                    } else if want == Ty::Nil {
                        yes.insert(n.clone(), Ty::Nil);
                        no.insert(n.clone(), inner);
                    }
                }
            }
            // `if (a is Dog) { … }` reads `a` as a Dog inside, when Dog is
            // narrower than what `a` holds.
            ExprKind::Is { value, class } => {
                if let ExprKind::Identifier(n) = &value.kind
                    && let Some(slot) = self.read_var(f, n)
                    && let Ty::Struct(s) = self.store.shallow(&slot)
                    && s != *class
                    && self.store.is_a(class, &s)
                {
                    yes.insert(n.clone(), Ty::Struct(class.clone()));
                }
            }
            ExprKind::BinOp { op: BinOpKind::And, left, right } => {
                let (l, _) = self.narrowing_of(left, f);
                let (r, _) = self.narrowing_of(right, f);
                yes.extend(l);
                yes.extend(r);
            }
            _ => {}
        }
        (yes, no)
    }

    /// Purpose: This function answers a condition made of built-in type
    /// tests, from the types the variables it tests have in this instance.
    ///
    /// Inputs:
    /// - `condition`: the condition.
    /// - `f`: the frame.
    ///
    /// Outputs: the answer, as `static_test` gives it.
    fn static_answer(&mut self, condition: &'a Expr, f: &mut Frame) -> StaticTest {
        // Checked like any condition first, so each tested variable's type at
        // this point, narrowing included, is recorded for MIR to read too.
        self.check_expr(condition, f);
        let mut names = Vec::new();
        tested_names(condition, &mut names);
        let mut types = HashMap::new();
        for n in names {
            let t = self.read_var(f, &n).map(|t| self.store.resolve(&t));
            types.insert(n, t.filter(|t| !matches!(t, Ty::Var(_))));
        }
        super::static_test(condition, &mut |e| match &e.kind {
            ExprKind::Identifier(n) => types.get(n).cloned().flatten(),
            _ => None,
        })
    }

    /// Purpose: This function reads a variable, honoring narrowing.
    ///
    /// Inputs:
    /// - `f`: the frame.
    /// - `name`: the variable.
    ///
    /// Outputs: its type here, or `None` when there is no such variable.
    fn read_var(&self, f: &Frame, name: &str) -> Option<Ty> {
        for n in f.narrowed.iter().rev() {
            if let Some(t) = n.get(name) {
                return Some(t.clone());
            }
        }
        self.lookup_var(f, name)
    }

    /// Purpose: This function says what a `for` loop over a value binds.
    ///
    /// Inputs:
    /// - `it`: the iterated value's type.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the loop's address, for a slot when the type is not known yet.
    ///
    /// Outputs: the loop variable's type.
    fn element_of(&mut self, it: &Ty, span: Span, f: &mut Frame, node: usize) -> Ty {
        match self.store.shallow(it) {
            Ty::Array(e) | Ty::Stream(e) | Ty::Handle(e) => *e,
            Ty::Map(_) => Ty::Str,
            Ty::Str => Ty::Char,
            Ty::Bytes => Ty::Int,
            Ty::Var(_) => self.slot(f, node + 2),
            other => {
                let other = self.store.resolve(&other);
                self.report(span, format!("cannot loop over {other}"));
                self.slot(f, node + 2)
            }
        }
    }

    /// Purpose: This function requires a value to be text: a string, or for a
    /// prompt field a prompt.
    ///
    /// Inputs:
    /// - `t`: the value's type.
    /// - `span`: where.
    /// - `what`: what needed text.
    ///
    /// Outputs: none.
    fn expect_text(&mut self, t: &Ty, span: Span, what: &str) {
        match self.store.shallow(t) {
            Ty::Str | Ty::Prompt(_) => {}
            Ty::Var(_) => {
                self.unify(t, &Ty::Str, span, what);
            }
            other => {
                let other = self.store.resolve(&other);
                self.report(span, format!("{what} must be a str, got {other}"));
            }
        }
    }

    /// Purpose: This function checks an expression and records its type.
    ///
    /// Inputs:
    /// - `e`: the expression.
    /// - `f`: the frame.
    ///
    /// Outputs: its type.
    pub(super) fn check_expr(&mut self, e: &'a Expr, f: &mut Frame) -> Ty {
        let t = self.check_expr_inner(e, f);
        if self.final_pass {
            let r = self.store.resolve(&t);
            self.out.types.insert((f.key.clone(), addr(e)), r);
        }
        t
    }

    /// Purpose: This function works out an expression's type.
    ///
    /// Inputs:
    /// - `e`: the expression.
    /// - `f`: the frame.
    ///
    /// Outputs: its type.
    fn check_expr_inner(&mut self, e: &'a Expr, f: &mut Frame) -> Ty {
        let span = e.span;
        match &e.kind {
            ExprKind::Is { value, class } => {
                let t = self.check_expr(value, f);
                if super::builtin_test_type(class).is_some()
                    && !self.structs.contains_key(class.as_str())
                    && super::is_library_fn(&f.key.func)
                {
                    return Ty::Bool;
                }
                let c = super::ty::display_name(class).to_string();
                if !self.structs.contains_key(class.as_str()) {
                    self.report(span, format!("unknown class '{c}' after `is`"));
                    return Ty::Bool;
                }
                match self.store.shallow(&t) {
                    Ty::Struct(s) => {
                        if !self.store.is_a(class, &s) && !self.store.is_a(&s, class) {
                            let s = super::ty::display_name(&s).to_string();
                            self.report(
                                span,
                                format!("a {s} can never be a {c}, since neither class inherits from the other"),
                            );
                        }
                    }
                    Ty::Var(_) => {}
                    Ty::Opt(_) => self.report(
                        span,
                        "this value may be nil; check it with 'if x != nil' before testing its class"
                            .to_string(),
                    ),
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(span, format!("`is` tests a class value's class, and this is a {other}"));
                    }
                }
                Ty::Bool
            }
            ExprKind::Integer(_) => Ty::Int,
            ExprKind::Float(_) => Ty::Float,
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::Str(_) => Ty::Str,
            ExprKind::Identifier(name) => self.check_identifier(name, span, f, addr(e)),
            ExprKind::Call { callee, args, kwargs } => self.check_call(e, callee, args, kwargs, f),
            ExprKind::BinOp { op, left, right } => self.check_binop(op, left, right, span, f),
            ExprKind::UnaryOp { op, operand } => {
                let t = self.check_expr(operand, f);
                match op {
                    UnaryOpKind::Not => self.unify(&t, &Ty::Bool, span, "'!'"),
                    UnaryOpKind::BitNot => match self.store.shallow(&t) {
                        Ty::Sized(s) if !s.is_float() => t,
                        _ => self.unify(&t, &Ty::Int, span, "'~'"),
                    },
                    UnaryOpKind::Neg => match self.store.shallow(&t) {
                        Ty::Int | Ty::Float | Ty::Var(_) => t,
                        Ty::Sized(s) if !s.is_unsigned() => t,
                        Ty::Sized(s) => {
                            self.report(
                                span,
                                format!("cannot negate a {}, which is unsigned", s.name()),
                            );
                            t
                        }
                        other => {
                            let other = self.store.resolve(&other);
                            self.report(span, format!("cannot negate {other}"));
                            t
                        }
                    },
                }
            }
            ExprKind::StructLiteral { type_name, base, fields, .. } => {
                self.check_struct_literal(type_name, base.as_deref(), fields, span, f)
            }
            ExprKind::FieldAccess { object, field } => {
                self.check_field(object, field, span, f, addr(e))
            }
            ExprKind::Index { object, index } => self.check_index(object, index, span, f, addr(e)),
            ExprKind::Array { elements } => {
                let elem = self.slot(f, addr(e));
                // The other elements first, so a literal meets their type: in
                // `[b, 1]` with `b` a byte, the 1 is a byte.
                let (lits, rest): (Vec<_>, Vec<_>) =
                    elements.iter().partition(|el| num_literal(el).is_some());
                for el in rest {
                    let t = self.check_expr(el, f);
                    self.unify(&elem, &t, el.span, "the elements of an array");
                }
                for el in lits {
                    let t = self.check_expr(el, f);
                    if matches!(self.store.shallow(&elem), Ty::Sized(_)) {
                        self.accept(&elem, el, &t, el.span, "the elements of an array");
                    } else {
                        self.unify(&elem, &t, el.span, "the elements of an array");
                    }
                }
                Ty::Array(Box::new(elem))
            }
            ExprKind::Dict { entries } => {
                let val = self.slot(f, addr(e));
                for (k, v) in entries {
                    let kt = self.check_expr(k, f);
                    self.unify(&kt, &Ty::Str, k.span, "a dict key");
                    let vt = self.check_expr(v, f);
                    let msg = "the values of a dict (a dict holds one kind of value; use a class \
                               for named fields of different kinds)";
                    self.unify(&val, &vt, v.span, msg);
                }
                Ty::Map(Box::new(val))
            }
            ExprKind::FStr { parts } => {
                for p in parts {
                    if let FStrPart::Expr(x) = p {
                        self.check_expr(x, f);
                    }
                }
                Ty::Str
            }
            ExprKind::PromptLiteral { body } => {
                let t = self.check_expr(body, f);
                self.expect_text(&t, span, "a prompt's text");
                match self.store.shallow(&t) {
                    Ty::Prompt(k) => Ty::Prompt(k),
                    _ => Ty::Prompt(None),
                }
            }
            ExprKind::PromptDeref { expr, output_type, .. } => {
                let t = self.check_expr(expr, f);
                match self.store.shallow(&t) {
                    Ty::Prompt(_) | Ty::Str | Ty::Var(_) => {}
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(span, format!("'?' dereferences a prompt, got {other}"));
                    }
                }
                match output_type.as_deref() {
                    None => Ty::Str,
                    Some(t) => self.named_type(t, span),
                }
            }
            ExprKind::Pipe { source, stages } => self.check_pipe(e, source, stages, f),
            // The per-file pass replaces every raw pipe with a `Pipe`.
            ExprKind::RawPipe { .. } => {
                self.report(
                    span,
                    "internal compiler error: a pipe reached the checker before the per-file \
                     pass flattened it"
                        .to_string(),
                );
                self.slot(f, addr(e))
            }
            // The inference rewrite joins every `?a, ?b |> f` into one source.
            ExprKind::Sources { .. } => {
                self.report(
                    span,
                    "internal compiler error: several pipe sources reached the checker before \
                     the inference rewrite joined them"
                        .to_string(),
                );
                self.slot(f, addr(e))
            }
            ExprKind::Await { expr } => {
                let t = self.check_expr(expr, f);
                match self.store.shallow(&t) {
                    Ty::Future(inner) => *inner,
                    Ty::Var(_) => self.slot(f, addr(e)),
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(span, format!("'await' needs a future, got {other}"));
                        self.slot(f, addr(e))
                    }
                }
            }
        }
    }

    /// Purpose: This function gives the type a type name in `?p |> T` names.
    ///
    /// Inputs:
    /// - `name`: the type name.
    /// - `span`: where.
    ///
    /// Outputs: the type.
    fn named_type(&mut self, name: &str, span: Span) -> Ty {
        match name {
            "int" => Ty::Int,
            "float" => Ty::Float,
            "bool" => Ty::Bool,
            "str" => Ty::Str,
            "char" => Ty::Char,
            "nil" | "null" => Ty::Nil,
            other if self.structs.contains_key(other) => {
                self.constructed.insert(other.to_string());
                Ty::Struct(other.to_string())
            }
            other => {
                self.report(span, format!("unknown type '{other}'"));
                Ty::Nil
            }
        }
    }

    /// Purpose: This function types a bare name.
    ///
    /// Inputs:
    /// - `name`: the identifier.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: its address.
    ///
    /// Outputs: the name's type.
    fn check_identifier(&mut self, name: &str, span: Span, f: &mut Frame, node: usize) -> Ty {
        if matches!(name, "nil" | "None" | "null") {
            return Ty::Nil;
        }
        if let Some(t) = self.read_var(f, name) {
            return t;
        }
        if self.fns.contains_key(name) {
            return Ty::Func(FuncRef::Named(name.to_string()));
        }
        if self.packages.contains(name) {
            self.report(
                span,
                format!("'{name}' is a package; call one of its functions, such as {name}.<fn>(…)"),
            );
            return self.slot(f, node);
        }
        if super::builtins::is_builtin_value(name) {
            return Ty::Func(FuncRef::Builtin(name.to_string()));
        }
        if self.structs.contains_key(name) {
            self.report(
                span,
                format!("'{}' is a class, not a value", super::ty::display_name(name)),
            );
            return self.slot(f, node);
        }
        self.report(span, format!("undefined variable '{}'", super::ty::display_name(name)));
        self.slot(f, node)
    }

    /// Purpose: This function types a call expression.
    ///
    /// Inputs:
    /// - `e`: the call node.
    /// - `callee`, `args`, `kwargs`: its parts.
    /// - `f`: the frame.
    ///
    /// Outputs: the call's type.
    /// Purpose: This function types a call to one of `dovata::promptkit`'s
    /// prompt builders, whose types name the model: `model("x")` is
    /// `promptkit model "x"`, and `user`, `system_prompt` and `turn` give a
    /// `prompt for x`. The functions themselves join strings.
    ///
    /// Inputs:
    /// - `name`: the called function's mangled name.
    /// - `tys`: its arguments' types, by parameter.
    /// - `args`, `kwargs`: the arguments as written.
    /// - `span`: where.
    ///
    /// Outputs: the call's type, or `None` for any other function.
    fn promptkit_call(
        &mut self,
        name: &str,
        tys: &[Ty],
        args: &[Expr],
        kwargs: &[(String, Expr)],
        span: Span,
    ) -> Option<Ty> {
        let (lib, short) = crate::stdlib::owner(name)?;
        if lib.name != "promptkit" || lib.root != "dovata" {
            return None;
        }
        match short {
            "model" => {
                let lit = args.first().and_then(|a| match &a.kind {
                    ExprKind::Str(s) if !s.is_empty() => Some(s.clone()),
                    _ => None,
                });
                let Some(m) = lit else {
                    self.report(
                        span,
                        "promptkit.model takes the model's name as a literal, as dovata knows it: \
                         promptkit.model(\"qwen3-14b\")"
                            .to_string(),
                    );
                    return Some(Ty::Model(String::new()));
                };
                self.kit_models.insert(m.clone());
                Some(Ty::Model(m))
            }
            "user" | "system_prompt" | "turn" => {
                let model = match tys.get(if short == "turn" { 2 } else { 1 }) {
                    Some(t) => self.store.shallow(t),
                    None => Ty::Nil,
                };
                let model = match model {
                    Ty::Model(m) => m,
                    Ty::Var(_) => return Some(Ty::Prompt(None)),
                    _ => {
                        self.report(
                            span,
                            format!(
                                "promptkit.{short} needs the model the prompt is for: model = m, \
                                 with m from promptkit.model(\"name\")"
                            ),
                        );
                        return Some(Ty::Prompt(None));
                    }
                };
                let think = match kwargs.iter().find(|(k, _)| k == "think") {
                    None => false,
                    Some((_, v)) => {
                        match v.kind {
                            ExprKind::Bool(b) if short == "user" => b,
                            _ => {
                                self.report(
                                v.span,
                                if short == "user" {
                                    "think = is true or false, written as it is: it is part of \
                                     the prompt's type"
                                        .to_string()
                                } else {
                                    format!("promptkit.{short} takes no think =; promptkit.user does")
                                },
                            );
                                false
                            }
                        }
                    }
                };
                if short == "turn" {
                    match kwargs.iter().find(|(k, _)| k == "role").map(|(_, v)| &v.kind) {
                        None => {}
                        Some(ExprKind::Str(r)) if matches!(r.as_str(), "system" | "user" | "assistant") => {}
                        Some(ExprKind::Str(r)) => self.report(
                            span,
                            format!("promptkit.turn's role is \"system\", \"user\" or \"assistant\", got \"{r}\""),
                        ),
                        Some(_) => {}
                    }
                }
                Some(Ty::Prompt(Some(Box::new(super::ty::Kit { model, think }))))
            }
            _ => None,
        }
    }

    fn check_call(
        &mut self,
        e: &'a Expr,
        callee: &'a Expr,
        args: &'a [Expr],
        kwargs: &'a [(String, Expr)],
        f: &mut Frame,
    ) -> Ty {
        let span = e.span;
        let node = addr(e);
        let (kwargs, decorating) = split_marker(kwargs);
        if decorating {
            self.check_decorator(callee, f);
        }
        // A package function: `math.floor(x)`.
        if let ExprKind::FieldAccess { object, field } = &callee.kind
            && let ExprKind::Identifier(pkg) = &object.kind
            && self.read_var(f, pkg).is_none()
            && !self.fns.contains_key(pkg.as_str())
            && (self.packages.contains(pkg.as_str()) || is_model_infer(pkg))
        {
            return self.package_call(pkg, field, args, kwargs, span, f, node);
        }
        // A method call: `obj.m(args)`.
        if let ExprKind::FieldAccess { object, field } = &callee.kind {
            let recv = self.check_expr(object, f);
            let mut tys = Vec::new();
            for a in args {
                tys.push(self.check_expr(a, f));
            }
            for (_, v) in kwargs {
                self.check_expr(v, f);
            }
            return self.method_call(&recv, field, tys, args, span, f, node);
        }
        // A call by name.
        if let ExprKind::Identifier(name) = &callee.kind
            && self.read_var(f, name).is_none()
        {
            if name == "join" {
                return self.check_join(args, kwargs, span, f, node);
            }
            if name == "wait" {
                return self.check_wait(args, span, f, node);
            }
            if let Some(info) = self.fns.get(name).cloned() {
                if self.decorated.contains_key(name) {
                    // A decorated name means what its decorators returned.
                    let slot = self.globals[name].clone();
                    let mut tys = Vec::new();
                    for a in args {
                        tys.push(self.check_expr(a, f));
                    }
                    return self.call_value(&slot, tys, span, f, node);
                }
                let tys = self.bind_args(&info.name, info.params, args, kwargs, span, f);
                let Some(tys) = tys else { return self.slot(f, node) };
                let kit = self.promptkit_call(name, &tys, args, kwargs, span);
                return match self.instantiate(FnKey::Named(name.clone()), tys, span) {
                    Some(k) => {
                        self.record_target(f, node, Target::Instance(k.clone()));
                        if let Some(t) = kit {
                            return t;
                        }
                        self.instance_result(&k)
                    }
                    None => self.slot(f, node),
                };
            }
            if name == "write" {
                self.report(
                    span,
                    "write was removed in 2.0.23: print(x, end = \"\") prints without a newline, \
                     and a pipe into print, ?p |> print, writes each piece as it arrives"
                        .to_string(),
                );
                return Ty::Nil;
            }
            if matches!(name.as_str(), "max_tokens" | "set_max_tokens") {
                self.report(
                    span,
                    format!(
                        "{name} was removed in 2.0.32: a reply runs until the model ends it. To \
                         stop one early, pipe it into a stage that returns when it has enough"
                    ),
                );
                return Ty::Int;
            }
            if name == "print" {
                if args.len() != 1 {
                    self.report(
                        span,
                        format!(
                            "print takes one value, then keyword arguments end, to and flush; got \
                             {} values{}",
                            args.len(),
                            if args.len() == 2 { " (the ending is `end = ...` now)" } else { "" }
                        ),
                    );
                }
                for a in args {
                    self.check_expr(a, f);
                }
                self.check_print_kwargs(kwargs, f);
                self.record_target(f, node, Target::Builtin(name.clone()));
                return Ty::Nil;
            }
            if super::builtins::is_builtin_value(name) || name == "input" {
                let mut tys = Vec::new();
                for a in args {
                    tys.push(self.check_expr(a, f));
                }
                for (_, v) in kwargs {
                    self.check_expr(v, f);
                }
                self.record_target(f, node, Target::Builtin(name.clone()));
                return self.builtin_call(name, tys, args, span, f, node);
            }
            if self.structs.contains_key(name) {
                if args.len() == 1 && split_marker(kwargs).0.is_empty() {
                    return self.class_view(name, &args[0], span, f, node);
                }
                self.report(
                    span,
                    format!(
                        "'{0}' is a class, not a function; build one with {0} {{ … }} or \
                         {0}::new(…), or view a value as the class with {0}(x)",
                        super::ty::display_name(name)
                    ),
                );
                return self.slot(f, node);
            }
            if let Some((class, m)) = name.split_once("::")
                && self.structs.contains_key(class)
            {
                return self.parent_call(class, m, args, kwargs, span, f, node);
            }
            if name.starts_with("__native$") {
                let tys: Vec<Ty> = args.iter().map(|a| self.check_expr(a, f)).collect();
                return self.native_call(name, args, tys, span, f, node);
            }
        }
        // A call through a value: a variable holding a function, or any expression.
        let ct = self.check_expr(callee, f);
        let mut tys = Vec::new();
        for a in args {
            tys.push(self.check_expr(a, f));
        }
        for (_, v) in kwargs {
            self.check_expr(v, f);
        }
        self.call_value(&ct, tys, span, f, node)
    }

    /// Purpose: This function types `C(x)`, which views a value as class `C`.
    /// It is also what a class decorator on a `let` becomes: `@Animal let a = d`
    /// is `let a = Animal(d)`.
    ///
    /// Inputs:
    /// - `class`: the class.
    /// - `arg`: the value.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the call's address.
    ///
    /// Outputs: the class type. The value must be the class or descend from it.
    fn class_view(
        &mut self,
        class: &str,
        arg: &'a Expr,
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        let t = self.check_expr(arg, f);
        match self.store.shallow(&t) {
            Ty::Struct(s) if self.store.is_a(&s, class) => {}
            Ty::Var(_) => {
                self.unify(&t, &Ty::Struct(class.to_string()), span, "a class view");
            }
            other => {
                let other = self.store.resolve(&other);
                let c = super::ty::display_name(class);
                self.report(
                    span,
                    format!(
                        "{c}(x) views a value as a {c}, and this value is a {other}, which is not a {c} \
                         or a class that inherits from it"
                    ),
                );
            }
        }
        self.record_target(f, node, Target::Builtin("as".to_string()));
        Ty::Struct(class.to_string())
    }

    /// Purpose: This function types `Parent::m(…)` inside a method, which calls
    /// the parent's version of a method on the same object. The type pass has
    /// already put `self` first among the arguments.
    ///
    /// Inputs:
    /// - `class`: the class named before `::`.
    /// - `m`: the method.
    /// - `args`, `kwargs`: the arguments, `self` first.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the call's address.
    ///
    /// Outputs: the call's type.
    #[allow(clippy::too_many_arguments)]
    fn parent_call(
        &mut self,
        class: &str,
        m: &str,
        args: &'a [Expr],
        kwargs: &'a [(String, Expr)],
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        let c = super::ty::display_name(class).to_string();
        let in_method = matches!(&f.key.func, FnKey::Method(..))
            && self.current_class(f).is_some_and(|k| self.store.is_a(&k, class));
        if !in_method {
            for a in args {
                self.check_expr(a, f);
            }
            self.report(
                span,
                format!(
                    "{c}::{m}(…) calls {c}'s version of a method on the same object, so it works only \
                     inside a method of {c} or of a class that inherits from it"
                ),
            );
            return self.slot(f, node);
        }
        let Some(owner) = self.find_method(class, m) else {
            for a in args {
                self.check_expr(a, f);
            }
            self.report(span, format!("class {c} has no method '{m}'"));
            return self.slot(f, node);
        };
        self.check_visible(f, class, m, true, span);
        let mut tys = Vec::new();
        for a in args {
            tys.push(self.check_expr(a, f));
        }
        for (_, v) in kwargs {
            self.check_expr(v, f);
        }
        let info = self.methods[&(owner.clone(), m.to_string())].clone();
        let Some(all) = self.fill_defaults(&info.name, info.params, tys, span) else {
            return self.slot(f, node);
        };
        match self.instantiate(FnKey::Method(owner, m.to_string()), all, span) {
            Some(k) => {
                self.record_target(f, node, Target::Instance(k.clone()));
                self.instance_result(&k)
            }
            None => self.slot(f, node),
        }
    }

    /// Purpose: This function records what a call resolved to, on the final pass.
    ///
    /// Inputs:
    /// - `f`: the frame.
    /// - `node`: the call's address.
    /// - `t`: the target.
    ///
    /// Outputs: none.
    pub(super) fn record_target(&mut self, f: &Frame, node: usize, t: Target) {
        if self.final_pass {
            self.out.targets.insert((f.key.clone(), node), t);
        }
    }

    /// Purpose: This function matches a call's arguments to a function's
    /// parameters, filling defaults and keyword arguments.
    ///
    /// Inputs:
    /// - `name`: the function, for errors.
    /// - `params`: its parameters with their defaults.
    /// - `args`, `kwargs`: the call's arguments.
    /// - `span`: where.
    /// - `f`: the frame.
    ///
    /// Outputs: one type per parameter, or `None` after reporting an arity error.
    fn bind_args(
        &mut self,
        name: &str,
        params: &'a [(String, Option<Expr>)],
        args: &'a [Expr],
        kwargs: &'a [(String, Expr)],
        span: Span,
        f: &mut Frame,
    ) -> Option<Vec<Ty>> {
        let mut out: Vec<Option<Ty>> = vec![None; params.len()];
        if args.len() > params.len() {
            self.report(
                span,
                format!(
                    "'{}' takes {} argument{}, got {}",
                    super::callable_display(name),
                    params.len(),
                    if params.len() == 1 { "" } else { "s" },
                    args.len()
                ),
            );
            for a in args {
                self.check_expr(a, f);
            }
            return None;
        }
        for (i, a) in args.iter().enumerate() {
            out[i] = Some(self.check_expr(a, f));
        }
        for (k, v) in kwargs {
            let t = self.check_expr(v, f);
            match params.iter().position(|(p, _)| p == k) {
                Some(i) if out[i].is_none() => out[i] = Some(t),
                Some(_) => {
                    self.report(v.span, format!("argument '{k}' given twice"));
                    return None;
                }
                None => {
                    self.report(
                        v.span,
                        format!("'{}' has no parameter named '{k}'", super::callable_display(name)),
                    );
                    return None;
                }
            }
        }
        let mut tys = Vec::with_capacity(params.len());
        for (i, (p, default)) in params.iter().enumerate() {
            match (out[i].take(), default) {
                (Some(t), _) => tys.push(t),
                (None, Some(d)) => tys.push(self.check_expr(d, f)),
                (None, None) => {
                    self.report(
                        span,
                        format!("'{}' needs an argument for '{p}'", super::callable_display(name)),
                    );
                    return None;
                }
            }
        }
        Some(tys)
    }

    /// Purpose: This function calls a value whose type is a function.
    ///
    /// Inputs:
    /// - `ct`: the callee's type.
    /// - `tys`: the argument types.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the call's address.
    ///
    /// Outputs: the call's type.
    pub(super) fn call_value(
        &mut self,
        ct: &Ty,
        tys: Vec<Ty>,
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        match self.store.shallow(ct) {
            Ty::Func(r) => match self.call_func_ref(&r, tys, span, Some((f, node))) {
                Some(t) => t,
                None => self.slot(f, node),
            },
            Ty::Fn(ft) => {
                if ft.params.len() != tys.len() {
                    self.report(
                        span,
                        format!(
                            "this function takes {} arguments, got {}",
                            ft.params.len(),
                            tys.len()
                        ),
                    );
                    return self.slot(f, node);
                }
                for (p, a) in ft.params.iter().zip(&tys) {
                    self.unify(p, a, span, "an argument to a function value");
                }
                if ft.is_async { Ty::Future(Box::new(ft.ret.clone())) } else { ft.ret.clone() }
            }
            Ty::Var(_) => self.slot(f, node),
            other => {
                let other = self.store.resolve(&other);
                self.report(span, format!("{other} is not callable"));
                self.slot(f, node)
            }
        }
    }

    /// Purpose: This function types a pipe (`design/v2-pipe-fns-and-processes.md`):
    /// each stage is a `pipe fn` called with the stream coming in and its own
    /// keyword arguments, or the built-in sink `print`, and gives a stream of
    /// what it yields, or nothing for a sink, which must be last.
    ///
    /// Inputs:
    /// - `e`: the pipe node.
    /// - `source`, `stages`: its parts.
    /// - `f`: the frame.
    ///
    /// Outputs: a stream of what the last stage yields, the source's own
    /// pieces with no stages, or `nil` when it ends in a sink.
    fn check_pipe(
        &mut self,
        e: &'a Expr,
        source: &'a Expr,
        stages: &'a [PipeStage],
        f: &mut Frame,
    ) -> Ty {
        let st = self.check_expr(source, f);
        let el = match self.store.shallow(&st) {
            Ty::Stream(el) | Ty::Handle(el) => Some(*el),
            Ty::Var(_) if !self.final_pass => None,
            _ => Some(st.clone()),
        };
        let Some(el) = el else {
            for stage in stages {
                for (_, v) in &stage.kwargs {
                    self.check_expr(v, f);
                }
            }
            return self.slot(f, addr(e));
        };
        let mut cur = Ty::Stream(Box::new(el));
        let n = stages.len();
        for (i, stage) in stages.iter().enumerate() {
            let last = i + 1 == n;
            let node = addr(&stage.callee);
            if matches!(cur, Ty::Nil) {
                self.report(
                    stage.span,
                    "the stage before this one is a sink, which yields nothing, so it has to be \
                     the last stage"
                        .to_string(),
                );
                return Ty::Nil;
            }
            if stage.tap {
                // `|> ?x`: each piece's text is appended to `x`, a str, or
                // written to a File; the stream goes on unchanged.
                let t = self.check_expr(&stage.callee, f);
                match self.store.shallow(&t) {
                    Ty::Str => {}
                    // Not known yet: a File from a call settled later, or a
                    // str. It is a str only if nothing else settles it.
                    Ty::Var(_) => self.pending_literals.push((t.clone(), Ty::Str)),
                    Ty::Struct(s) if super::ty::display_name(&s) == "File" => {}
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(
                            stage.span,
                            format!(
                                "a tap, `|> ?x`, appends each piece to a str variable or writes \
                                 it to a File; got {other}"
                            ),
                        );
                    }
                }
                continue;
            }
            let name = match &stage.callee.kind {
                ExprKind::Identifier(n) if self.read_var(f, n).is_none() => n.clone(),
                _ => {
                    self.report(
                        stage.span,
                        "'|>' needs a pipe fn on its right, named directly".to_string(),
                    );
                    return self.slot(f, addr(e));
                }
            };
            if name == "print" && !self.fns.contains_key("print") {
                self.check_print_kwargs(&stage.kwargs, f);
                self.record_target(f, node, Target::Builtin("print".to_string()));
                cur = Ty::Nil;
                continue;
            }
            let Some(info) = self.fns.get(name.as_str()).cloned() else {
                self.report(
                    stage.span,
                    format!(
                        "'|>' needs a pipe fn on its right; '{}' is not one",
                        super::ty::display_name(&name)
                    ),
                );
                return self.slot(f, addr(e));
            };
            let shown = super::ty::display_name(&name);
            if info.kind != FnKind::Pipe || info.is_async {
                let why = if info.is_async {
                    format!("'{shown}' is async, and an async pipe fn is a source; it heads a pipe")
                } else {
                    format!(
                        "'|>' needs a pipe fn on its right, and '{shown}' is a plain {}fn: declare \
                         it `pipe fn {shown}(src)` and read the stream with `for piece in src {{ \
                         ... yield ... }}`",
                        info.kind.keyword()
                    )
                };
                self.report(stage.span, why);
                return self.slot(f, addr(e));
            }
            let required = info.params.iter().filter(|(_, d)| d.is_none()).count();
            if required != 1 || info.params[0].1.is_some() {
                self.report(
                    stage.span,
                    format!(
                        "'{shown}' is a source, so it heads a pipe; a stage takes the stream coming \
                         in as its first parameter"
                    ),
                );
                return self.slot(f, addr(e));
            }
            let mut tys: Vec<Option<Ty>> = vec![None; info.params.len()];
            tys[0] = Some(cur.clone());
            for (k, v) in &stage.kwargs {
                let t = self.check_expr(v, f);
                match info.params.iter().position(|(p, _)| p == k) {
                    Some(0) | None => {
                        self.report(v.span, format!("'{shown}' has no parameter named '{k}'"));
                        return self.slot(f, addr(e));
                    }
                    Some(j) if tys[j].is_some() => {
                        self.report(v.span, format!("argument '{k}' given twice"));
                        return self.slot(f, addr(e));
                    }
                    Some(j) => tys[j] = Some(t),
                }
            }
            let mut args = Vec::with_capacity(tys.len());
            for (j, t) in tys.into_iter().enumerate() {
                match (t, &info.params[j].1) {
                    (Some(t), _) => args.push(t),
                    (None, Some(d)) => args.push(self.check_expr(d, f)),
                    (None, None) => unreachable!("the one required parameter is the stream"),
                }
            }
            let Some(k) = self.instantiate(FnKey::Named(name.clone()), args, stage.span) else {
                return self.slot(f, addr(e));
            };
            self.record_target(f, node, Target::Instance(k.clone()));
            cur = if info.is_generator { self.instance_result(&k) } else { Ty::Nil };
            if matches!(cur, Ty::Nil) && !last {
                self.report(
                    stages[i + 1].span,
                    format!(
                        "'{shown}' is a sink, which yields nothing, so it has to be the last stage"
                    ),
                );
                return Ty::Nil;
            }
        }
        cur
    }

    /// Purpose: This function checks that what a decorator names is a
    /// `decorator fn`, or one of the built-in decorators: a type name, a
    /// converter or a class.
    fn check_decorator(&mut self, callee: &'a Expr, f: &mut Frame) {
        match &callee.kind {
            ExprKind::Identifier(n) => self.check_decorator_name(n, callee.span, f),
            _ => self.report(callee.span, "a decorator names a decorator fn, directly".to_string()),
        }
    }

    /// Purpose: This function checks a decorator by name, as
    /// [`Self::check_decorator`] does.
    fn check_decorator_name(&mut self, name: &str, span: Span, f: &mut Frame) {
        if let Some(info) = self.fns.get(name) {
            if info.kind != FnKind::Decorator {
                let shown = super::ty::display_name(name);
                self.report(
                    span,
                    format!(
                        "'@{shown}' needs a decorator fn, and '{shown}' is a plain {}fn: declare it \
                         `decorator fn {shown}(value, ...)`",
                        info.kind.keyword()
                    ),
                );
            }
            return;
        }
        let builtin = super::builtins::is_builtin_value(name)
            || self.structs.contains_key(name)
            || SizedNum::from_name(super::canonical(name)).is_some();
        if !builtin && self.read_var(f, name).is_some() {
            let shown = super::ty::display_name(name);
            self.report(span, format!("'@{shown}' needs a decorator fn; '{shown}' is a variable"));
        }
    }

    /// Purpose: This function types `print`'s keyword arguments: `end`, `to`
    /// and `flush`.
    fn check_print_kwargs(&mut self, kwargs: &'a [(String, Expr)], f: &mut Frame) {
        for (k, v) in kwargs {
            let t = self.check_expr(v, f);
            match k.as_str() {
                "end" => {
                    self.unify(&t, &Ty::Str, v.span, "print's end");
                }
                "flush" => {
                    self.unify(&t, &Ty::Bool, v.span, "print's flush");
                }
                "to" => match self.store.shallow(&t) {
                    Ty::Struct(s) if super::ty::display_name(&s) == "File" => {}
                    Ty::Var(_) if !self.final_pass => {}
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(
                            v.span,
                            format!(
                                "print's to is io.stdout, io.stderr or a File from fs.open, got \
                                 {other}"
                            ),
                        );
                    }
                },
                other => self.report(
                    v.span,
                    format!("print has no parameter named '{other}'; it takes end, to and flush"),
                ),
            }
        }
    }

    /// Purpose: This function calls a function value at some argument types.
    ///
    /// Inputs:
    /// - `r`: the function.
    /// - `tys`: the argument types.
    /// - `span`: where.
    /// - `site`: the frame and call address, when the call is in a body.
    ///
    /// Outputs: the call's type, or `None` after reporting an error.
    pub(super) fn call_func_ref(
        &mut self,
        r: &FuncRef,
        tys: Vec<Ty>,
        span: Span,
        site: Option<(&mut Frame, usize)>,
    ) -> Option<Ty> {
        match r {
            FuncRef::Named(n) => {
                let info = self.fns.get(n)?.clone();
                let tys = self.fill_defaults(&info.name, info.params, tys, span)?;
                let k = self.instantiate(FnKey::Named(n.clone()), tys, span)?;
                if let Some((f, node)) = site {
                    self.record_target(f, node, Target::Instance(k.clone()));
                }
                Some(self.instance_result(&k))
            }
            FuncRef::Builtin(n) => {
                let (f, node) = match site {
                    Some(s) => s,
                    None => return super::builtins::builtin_value_result(self, n, &tys, span),
                };
                self.record_target(f, node, Target::Builtin(n.clone()));
                Some(self.builtin_call(n, tys, &[], span, f, node))
            }
        }
    }

    /// Purpose: This function fills a named function's defaults for a call
    /// through a value, where only positional arguments are possible.
    ///
    /// Inputs:
    /// - `name`: the function.
    /// - `params`: its parameters.
    /// - `tys`: the positional argument types.
    /// - `span`: where.
    ///
    /// Outputs: one type per parameter, or `None` after reporting.
    fn fill_defaults(
        &mut self,
        name: &str,
        params: &'a [(String, Option<Expr>)],
        mut tys: Vec<Ty>,
        span: Span,
    ) -> Option<Vec<Ty>> {
        if tys.len() > params.len() {
            self.report(
                span,
                format!(
                    "'{}' takes {} argument{}, got {}",
                    super::ty::display_name(name),
                    params.len(),
                    if params.len() == 1 { "" } else { "s" },
                    tys.len()
                ),
            );
            return None;
        }
        for (p, d) in &params[tys.len()..] {
            match d {
                Some(d) => tys.push(literal_type(d)),
                None => {
                    self.report(
                        span,
                        format!("'{}' needs an argument for '{p}'", super::ty::display_name(name)),
                    );
                    return None;
                }
            }
        }
        Some(tys)
    }

    /// Purpose: This function calls a top-level function or builtin by name
    /// with types already worked out, as a decorator is applied.
    ///
    /// Inputs:
    /// - `name`: the function.
    /// - `tys`: the argument types.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: an address for slots.
    ///
    /// Outputs: the call's type.
    fn call_name_with(
        &mut self,
        name: &str,
        tys: Vec<Ty>,
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        if let Some(t) = self.read_var(f, name) {
            return self.call_value(&t, tys, span, f, node);
        }
        if self.fns.contains_key(name) {
            return match self.call_func_ref(&FuncRef::Named(name.to_string()), tys, span, None) {
                Some(t) => t,
                None => self.slot(f, node),
            };
        }
        self.report(span, format!("undefined decorator '{}'", super::ty::display_name(name)));
        self.slot(f, node)
    }

    /// Purpose: This function types a binary operator.
    ///
    /// Inputs:
    /// - `op`: the operator.
    /// - `left`, `right`: the operands.
    /// - `span`: where.
    /// - `f`: the frame.
    ///
    /// Outputs: the result type.
    /// Purpose: This function joins a value into a slot, letting a number
    /// literal take the slot's type when the slot is a sized number type.
    ///
    /// A literal meeting a slot nothing has filled yet waits: the slot may turn
    /// out to be a `byte`, as in `if (c) { return 0 } return b`. If the passes
    /// settle with the slot still empty, `Checker::run` gives it the literal's
    /// own type.
    ///
    /// Inputs:
    /// - `slot`: the slot, such as a variable's or a field's.
    /// - `value`, `t`: the value and its type.
    /// - `span`: where.
    /// - `what`: what the slot is, for a mismatch.
    ///
    /// Outputs: none.
    pub(super) fn accept(&mut self, slot: &Ty, value: &Expr, t: &Ty, span: Span, what: &str) {
        if let Some(lit) = num_literal(value) {
            match self.store.shallow(slot) {
                Ty::Sized(s) => {
                    self.literal_fits(lit, s, span);
                    return;
                }
                Ty::Var(_) if !self.final_pass => {
                    let own = match lit {
                        NumLit::Int(_) => Ty::Int,
                        NumLit::Float(_) => Ty::Float,
                    };
                    self.pending_literals.push((slot.clone(), own));
                    return;
                }
                _ => {}
            }
        }
        self.unify(slot, t, span, what);
    }

    /// Purpose: This function checks that a number literal fits a sized type,
    /// and reports it when it does not.
    ///
    /// Inputs:
    /// - `lit`: the literal's value.
    /// - `s`: the sized type it meets.
    /// - `span`: where.
    ///
    /// Outputs: true when it fits.
    pub(super) fn literal_fits(&mut self, lit: NumLit, s: SizedNum, span: Span) -> bool {
        match (lit, s.range()) {
            (NumLit::Int(v), Some((lo, hi))) => {
                if v < lo || v > hi {
                    self.report(
                        span,
                        format!(
                            "{v} does not fit {}, which holds {lo} to {hi}",
                            with_article(s.name())
                        ),
                    );
                    return false;
                }
                true
            }
            (NumLit::Float(x), Some(_)) => {
                self.report(
                    span,
                    format!(
                        "{} holds whole numbers, and {x} has a fraction; convert it with {}()",
                        with_article(s.name()),
                        s.converter()
                    ),
                );
                false
            }
            (NumLit::Int(_), None) => true,
            (NumLit::Float(x), None) => {
                if x.is_finite() && x.abs() > f32::MAX as f64 {
                    self.report(span, format!("{x} does not fit a float32"));
                    return false;
                }
                true
            }
        }
    }

    /// Purpose: This function types an operator with a sized number on either
    /// side. Both sides must have the one type, as an instruction takes two
    /// operands of one width; a literal takes the other side's type.
    ///
    /// Inputs:
    /// - `op`: the operator.
    /// - `left`, `right`: the operands.
    /// - `l`, `r`: their types.
    /// - `span`: where.
    ///
    /// Outputs: the result's type, or `None` when neither side is a sized
    /// number, or the operator is one the other rules handle.
    fn check_sized_binop(
        &mut self,
        op: &BinOpKind,
        left: &Expr,
        right: &Expr,
        l: &Ty,
        r: &Ty,
        span: Span,
    ) -> Option<Ty> {
        let (sl, sr) = (self.store.shallow(l), self.store.shallow(r));
        let s = match (&sl, &sr) {
            (Ty::Sized(s), _) | (_, Ty::Sized(s)) => *s,
            _ => return None,
        };
        let sym = op_symbol(op);
        let arith = matches!(
            op,
            BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div | BinOpKind::Mod
        );
        let bits = matches!(op, BinOpKind::BitAnd | BinOpKind::BitOr | BinOpKind::BitXor);
        let shift = matches!(op, BinOpKind::Shl | BinOpKind::Shr);
        let cmp = matches!(
            op,
            BinOpKind::Eq
                | BinOpKind::Ne
                | BinOpKind::Lt
                | BinOpKind::Le
                | BinOpKind::Gt
                | BinOpKind::Ge
        );
        if !(arith || bits || shift || cmp) {
            return None;
        }
        if (bits || shift) && s.is_float() {
            self.report(span, format!("'{sym}' works on integers, and this is a float32"));
            return Some(Ty::Sized(s));
        }
        if shift {
            // The value shifted is the sized side; the amount is an int.
            let Ty::Sized(s) = sl else {
                self.report(
                    span,
                    format!(
                        "a shift amount is an int, and this is {}; convert it with toInt()",
                        with_article(&sr.to_string())
                    ),
                );
                return Some(l.clone());
            };
            match sr {
                Ty::Int => {}
                Ty::Var(_) => {
                    self.unify(r, &Ty::Int, span, sym);
                }
                other => {
                    let other = self.store.resolve(&other);
                    self.report(
                        span,
                        format!(
                            "a shift amount is an int, and this is {}; convert it with toInt()",
                            with_article(&other.to_string())
                        ),
                    );
                }
            }
            return Some(Ty::Sized(s));
        }
        for (side, st) in [(left, &sl), (right, &sr)] {
            match st {
                Ty::Sized(t) if *t == s => {}
                Ty::Var(_) => {
                    let t = if std::ptr::eq(side, left) { l } else { r };
                    self.unify(t, &Ty::Sized(s), span, sym);
                }
                _ => {
                    if let Some(lit) = num_literal(side) {
                        self.literal_fits(lit, s, span);
                        continue;
                    }
                    let (a, b) = (self.store.resolve(l), self.store.resolve(r));
                    let fix = match (converter_of(&a), converter_of(&b)) {
                        (Some(ca), Some(cb)) => format!("; convert one side with {cb}() or {ca}()"),
                        _ => String::new(),
                    };
                    self.report(
                        span,
                        format!(
                            "'{sym}' needs two values of one type, and these are {} and {}{fix}",
                            with_article(&a.to_string()),
                            with_article(&b.to_string())
                        ),
                    );
                    return Some(if cmp { Ty::Bool } else { Ty::Sized(s) });
                }
            }
        }
        Some(if cmp { Ty::Bool } else { Ty::Sized(s) })
    }

    fn check_binop(
        &mut self,
        op: &BinOpKind,
        left: &'a Expr,
        right: &'a Expr,
        span: Span,
        f: &mut Frame,
    ) -> Ty {
        let l = self.check_expr(left, f);
        // `a && b` narrows `b` by `a`, so `x != nil && x.len() > 0` works.
        let r = if matches!(op, BinOpKind::And) {
            let (narrow, _) = self.narrowing_of(left, f);
            f.narrowed.push(narrow);
            let r = self.check_expr(right, f);
            f.narrowed.pop();
            r
        } else {
            self.check_expr(right, f)
        };
        if let Some(t) = self.check_sized_binop(op, left, right, &l, &r, span) {
            return t;
        }
        let (sl, sr) = (self.store.shallow(&l), self.store.shallow(&r));
        let sym = op_symbol(op);
        match op {
            BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div | BinOpKind::Mod => {
                match (&sl, &sr) {
                    (Ty::Int, Ty::Int) => Ty::Int,
                    (Ty::Float, Ty::Float) | (Ty::Int, Ty::Float) | (Ty::Float, Ty::Int) => {
                        Ty::Float
                    }
                    // Prompts join into one prompt, for one model; text joins
                    // a prompt as it is.
                    (Ty::Prompt(a), Ty::Prompt(b)) if matches!(op, BinOpKind::Add) => {
                        match (a, b) {
                            _ if a == b => sl.clone(),
                            (Some(x), Some(y)) if x.model == y.model => {
                                Ty::Prompt(Some(Box::new(super::ty::Kit {
                                    model: x.model.clone(),
                                    think: x.think || y.think,
                                })))
                            }
                            (Some(x), Some(y)) => {
                                self.report(
                                    span,
                                    format!(
                                        "'+' joins a prompt for {} and one for {}; a prompt goes \
                                         to one model",
                                        x.model, y.model
                                    ),
                                );
                                sl.clone()
                            }
                            (Some(k), None) | (None, Some(k)) => {
                                self.report(
                                    span,
                                    format!(
                                        "'+' joins a prompt for {} and an undecorated prompt, \
                                         which goes to the jade.toml model; build it with \
                                         promptkit for {} too, or add it as text",
                                        k.model, k.model
                                    ),
                                );
                                Ty::Prompt(Some(k.clone()))
                            }
                            (None, None) => sl.clone(),
                        }
                    }
                    (Ty::Prompt(k), Ty::Str | Ty::Char) | (Ty::Str | Ty::Char, Ty::Prompt(k))
                        if matches!(op, BinOpKind::Add) =>
                    {
                        Ty::Prompt(k.clone())
                    }
                    (Ty::Prompt(k), Ty::Var(_)) | (Ty::Var(_), Ty::Prompt(k))
                        if matches!(op, BinOpKind::Add) =>
                    {
                        let side = if matches!(sl, Ty::Var(_)) { &l } else { &r };
                        self.unify(side, &Ty::Str, span, sym);
                        Ty::Prompt(k.clone())
                    }
                    (Ty::Str | Ty::Char, Ty::Str | Ty::Char) if matches!(op, BinOpKind::Add) => {
                        // A char joins a string in either order, and two chars
                        // make a two-character string.
                        Ty::Str
                    }
                    (Ty::Var(_), Ty::Var(_)) => self.unify(&l, &r, span, sym),
                    // A char joins a string too, so a side not known yet facing
                    // a string may be either: a char a loop takes from a string
                    // a function returns, say. The sum is a string either way.
                    // The side is left for the code that settles it, and made a
                    // string only if nothing does.
                    (Ty::Var(_), Ty::Str) | (Ty::Str, Ty::Var(_))
                        if matches!(op, BinOpKind::Add) && !self.force_eq =>
                    {
                        self.deferred_eq = true;
                        Ty::Str
                    }
                    (Ty::Var(_), Ty::Int | Ty::Float | Ty::Str) => {
                        self.unify(&l, &r, span, sym);
                        sr
                    }
                    (Ty::Int | Ty::Float | Ty::Str, Ty::Var(_)) => {
                        self.unify(&r, &l, span, sym);
                        sl
                    }
                    _ => {
                        let (a, b) = (self.store.resolve(&l), self.store.resolve(&r));
                        self.report(span, format!("'{sym}' cannot combine {a} and {b}"));
                        l
                    }
                }
            }
            BinOpKind::BitAnd
            | BinOpKind::BitOr
            | BinOpKind::BitXor
            | BinOpKind::Shl
            | BinOpKind::Shr => {
                self.unify(&l, &Ty::Int, span, sym);
                self.unify(&r, &Ty::Int, span, sym);
                Ty::Int
            }
            BinOpKind::And | BinOpKind::Or => {
                self.unify(&l, &Ty::Bool, span, sym);
                self.unify(&r, &Ty::Bool, span, sym);
                Ty::Bool
            }
            BinOpKind::Eq | BinOpKind::Ne => {
                let nil_side = is_nil_literal(left) || is_nil_literal(right);
                if nil_side {
                    let other = if is_nil_literal(left) { &sr } else { &sl };
                    match other {
                        Ty::Opt(_) | Ty::Nil | Ty::Var(_) | Ty::Error => {}
                        t => {
                            let t = self.store.resolve(t);
                            self.report(
                                span,
                                format!(
                                    "{t} can never be nil, so '{sym} nil' is always the same answer"
                                ),
                            );
                        }
                    }
                    return Ty::Bool;
                }
                match (&sl, &sr) {
                    (Ty::Char, Ty::Str) | (Ty::Str, Ty::Char) => {}
                    // A char compares with a string, so a side not known yet
                    // facing either may be the other. It is left for the code
                    // that settles it, such as the call it comes from, and
                    // made the same type only if nothing does.
                    (Ty::Var(_), Ty::Str | Ty::Char) | (Ty::Str | Ty::Char, Ty::Var(_))
                        if !self.force_eq =>
                    {
                        self.deferred_eq = true;
                    }
                    _ => {
                        self.unify(
                            &l,
                            &r,
                            span,
                            &format!("'{sym}' (both sides must be the same type)"),
                        );
                    }
                }
                Ty::Bool
            }
            BinOpKind::Lt | BinOpKind::Gt | BinOpKind::Le | BinOpKind::Ge => {
                match (&sl, &sr) {
                    (Ty::Int | Ty::Float, Ty::Int | Ty::Float) => {}
                    (Ty::Str, Ty::Str) | (Ty::Char, Ty::Char) | (Ty::Bool, Ty::Bool) => {}
                    (Ty::Var(_), _) | (_, Ty::Var(_)) => {
                        self.unify(&l, &r, span, sym);
                    }
                    _ => {
                        let (a, b) = (self.store.resolve(&l), self.store.resolve(&r));
                        self.report(span, format!("'{sym}' cannot compare {a} and {b}"));
                    }
                }
                Ty::Bool
            }
            BinOpKind::In | BinOpKind::NotIn => {
                match &sr {
                    Ty::Array(e) => {
                        self.unify(e, &l, span, sym);
                    }
                    Ty::Map(_) => {
                        self.unify(&l, &Ty::Str, span, "a dict key");
                    }
                    Ty::Str => match &sl {
                        Ty::Str | Ty::Char => {}
                        _ => {
                            self.unify(&l, &Ty::Str, span, sym);
                        }
                    },
                    Ty::Var(_) => {}
                    other => {
                        let other = self.store.resolve(other);
                        self.report(span, format!("'{sym}' cannot search {other}"));
                    }
                }
                Ty::Bool
            }
        }
    }

    /// Purpose: This function types a struct literal and joins its values into
    /// the struct's field slots.
    ///
    /// Inputs:
    /// - `type_name`: the struct.
    /// - `base`: the `...base` value, if any.
    /// - `fields`: the named fields.
    /// - `span`: where.
    /// - `f`: the frame.
    ///
    /// Outputs: the struct type.
    fn check_struct_literal(
        &mut self,
        type_name: &str,
        base: Option<&'a Expr>,
        fields: &'a [(String, Expr, bool)],
        span: Span,
        f: &mut Frame,
    ) -> Ty {
        if !self.structs.contains_key(type_name) {
            self.report(span, format!("unknown class '{}'", super::ty::display_name(type_name)));
            return Ty::Struct(type_name.to_string());
        }
        self.constructed.insert(type_name.to_string());
        for (name, value, _) in fields {
            let t = self.check_expr(value, f);
            if self.structs[type_name].prompt_fields.contains(name) {
                self.expect_text(&t, value.span, "a prompt field");
                continue;
            }
            match self.field_slot(type_name, name) {
                Some(slot) => {
                    self.accept(&slot, value, &t, value.span, &format!("field '{name}'"));
                }
                None => self.report(
                    value.span,
                    format!("class '{}' has no field '{name}'", super::ty::display_name(type_name)),
                ),
            }
        }
        if let Some(b) = base {
            let bt = self.check_expr(b, f);
            if let Ty::Struct(bn) = self.store.shallow(&bt) {
                let named: Vec<&str> = fields.iter().map(|(n, _, _)| n.as_str()).collect();
                let all = self.structs[type_name].fields.clone();
                for field in all.iter().filter(|x| !named.contains(&x.as_str())) {
                    match (self.field_slot(type_name, field), self.field_slot(&bn, field)) {
                        (Some(dst), Some(src)) => {
                            self.unify(
                                &dst,
                                &src,
                                span,
                                &format!("field '{field}' copied from the base"),
                            );
                        }
                        // The base's class lacks the field, so the field
                        // takes its declared default, as with no base.
                        (Some(dst), None) => match self
                            .default_exprs
                            .get(&(type_name.to_string(), field.clone()))
                            .copied()
                        {
                            Some(default) => {
                                let t = self.check_expr(default, f);
                                if self.structs[type_name].prompt_fields.contains(field) {
                                    self.expect_text(&t, default.span, "a prompt field");
                                } else {
                                    self.accept(
                                        &dst,
                                        default,
                                        &t,
                                        span,
                                        &format!("field '{field}'"),
                                    );
                                }
                            }
                            None => self.report(
                                span,
                                format!(
                                    "the base value, a {}, has no field '{field}' to copy into {}, \
                                     and the field has no default; set it in the literal, \
                                     `{field}: …`",
                                    super::ty::display_name(&bn),
                                    super::ty::display_name(type_name)
                                ),
                            ),
                        },
                        _ => {}
                    }
                }
            } else if !matches!(self.store.shallow(&bt), Ty::Var(_)) {
                let r = self.store.resolve(&bt);
                self.report(span, format!("'...' copies fields from a class value, got {r}"));
            }
        }
        Ty::Struct(type_name.to_string())
    }

    /// Purpose: This function types `obj.field`.
    ///
    /// Inputs:
    /// - `object`: the receiver.
    /// - `field`: the field.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the access's address.
    ///
    /// Outputs: the field's type.
    fn check_field(
        &mut self,
        object: &'a Expr,
        field: &str,
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        if let ExprKind::Identifier(pkg) = &object.kind
            && self.read_var(f, pkg).is_none()
            && (self.packages.contains(pkg.as_str()) || is_model_infer(pkg))
        {
            return super::builtins::package_fn_value(self, pkg, field, span, f, node);
        }
        let ot = self.check_expr(object, f);
        self.field_of(&ot, field, span, f, node)
    }

    /// Purpose: This function types reading a field from a value of some type.
    ///
    /// Inputs:
    /// - `ot`: the receiver's type.
    /// - `field`: the field.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: an address for slots.
    ///
    /// Outputs: the field's type.
    pub(super) fn field_of(
        &mut self,
        ot: &Ty,
        field: &str,
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        match self.store.shallow(ot) {
            Ty::Struct(sn) => {
                if self.structs.get(&sn).is_some_and(|i| i.fields.iter().any(|x| x == field)) {
                    self.check_visible(f, &sn, field, false, span);
                }
                if self.structs.get(&sn).is_some_and(|i| i.prompt_fields.contains(field)) {
                    return Ty::Prompt(None);
                }
                if let Some(slot) = self.field_slot(&sn, field) {
                    return slot;
                }
                if self.find_method(&sn, field).is_some() {
                    self.report(span, method_value_message(field));
                    return self.slot(f, node);
                }
                self.report(
                    span,
                    format!("class '{}' has no field '{field}'", super::ty::display_name(&sn)),
                );
                self.slot(f, node)
            }
            Ty::Error => {
                if field == "message" {
                    Ty::Str
                } else {
                    self.report(
                        span,
                        format!(
                            "a caught error only has 'message'; catch the class by its type to read \
                             '{field}'"
                        ),
                    );
                    self.slot(f, node)
                }
            }
            Ty::Var(_) => self.slot(f, node),
            Ty::Map(_) => {
                self.report(
                    span,
                    format!(
                        "a dict has no fields; read it with [\"{field}\"], or use a class for named fields"
                    ),
                );
                self.slot(f, node)
            }
            Ty::Opt(inner) => {
                let inner = self.store.resolve(&inner);
                self.report(
                    span,
                    format!("this value may be nil; check it with 'if x != nil' before reading '{field}' from the {inner}"),
                );
                self.slot(f, node)
            }
            other => {
                let other = self.store.resolve(&other);
                if super::builtins::primitive_has_method(&other, field) {
                    self.report(span, method_value_message(field));
                    return self.slot(f, node);
                }
                self.report(span, format!("{other} has no field '{field}'"));
                self.slot(f, node)
            }
        }
    }

    /// Purpose: This function types `obj[index]`.
    ///
    /// Inputs:
    /// - `object`, `index`: the parts.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the access's address.
    ///
    /// Outputs: the element's type.
    fn check_index(
        &mut self,
        object: &'a Expr,
        index: &'a Expr,
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        let ot = self.check_expr(object, f);
        let it = self.check_expr(index, f);
        match self.store.shallow(&ot) {
            Ty::Array(e) | Ty::Stream(e) => {
                self.unify(&it, &Ty::Int, span, "an index");
                *e
            }
            Ty::Str => {
                self.unify(&it, &Ty::Int, span, "a string index");
                Ty::Char
            }
            Ty::Bytes => {
                self.unify(&it, &Ty::Int, span, "a bytes index");
                Ty::Int
            }
            Ty::Map(v) => {
                self.unify(&it, &Ty::Str, span, "a dict key");
                *v
            }
            Ty::Struct(_) | Ty::Error => match &index.kind {
                // `r["status"]` on a struct reads the field, so a std result that
                // used to be a dict reads the same either way.
                ExprKind::Str(field) => self.field_of(&ot, field, span, f, node),
                _ => {
                    self.report(
                        span,
                        "a class value is indexed only by a field name written as a string literal"
                            .to_string(),
                    );
                    self.slot(f, node)
                }
            },
            // A value `toDict` reads is a dict when indexed by a str and an
            // array when indexed by an int.
            Ty::Var(_) if self.is_todict_slot(&ot) => match self.store.shallow(&it) {
                Ty::Str => self.settle_todict(&ot, true, span, f, node),
                Ty::Int => self.settle_todict(&ot, false, span, f, node),
                _ => self.slot(f, node),
            },
            Ty::Var(_) => self.slot(f, node),
            other => {
                let other = self.store.resolve(&other);
                self.report(span, format!("{other} cannot be indexed"));
                self.slot(f, node)
            }
        }
    }

    /// Purpose: This function returns the class whose code is being checked:
    /// the class a method belongs to, or the class of a constructor.
    ///
    /// Inputs:
    /// - `f`: the frame.
    ///
    /// Outputs: the class, or `None` outside every class.
    fn current_class(&self, f: &Frame) -> Option<String> {
        match &f.key.func {
            FnKey::Method(t, _) => Some(t.clone()),
            FnKey::Named(n) => super::members::constructor_class(n)
                .filter(|c| self.structs.contains_key(c.as_str())),
            _ => None,
        }
    }

    /// Purpose: This function refuses using a private member from outside the
    /// class that owns it and its descendants.
    ///
    /// Inputs:
    /// - `f`: the frame.
    /// - `sn`: the static class of the value.
    /// - `member`: the field or method.
    /// - `is_method`: true for a method.
    /// - `span`: where.
    ///
    /// Outputs: none. Reports on the final pass.
    fn check_visible(&mut self, f: &Frame, sn: &str, member: &str, is_method: bool, span: Span) {
        let owner = if is_method {
            match self.find_method(sn, member) {
                Some(o) => o,
                None => return,
            }
        } else {
            self.field_owner(sn, member)
        };
        let public = match self.structs.get(&owner).and_then(|i| i.public.as_ref()) {
            None => true,
            Some(p) => p.contains(member),
        };
        if public {
            return;
        }
        if self.current_class(f).is_some_and(|k| self.store.is_a(&k, &owner)) {
            return;
        }
        let kind = if is_method { "method" } else { "field" };
        let use_it = if is_method { "call it" } else { "use it" };
        self.report(
            span,
            format!(
                "{kind} '{member}' is private to {}; mark it @public in the class to {use_it} here",
                super::ty::display_name(&owner)
            ),
        );
    }

    /// Purpose: This function finds the method a struct's value runs: its own,
    /// or the nearest ancestor's.
    ///
    /// Inputs:
    /// - `s`: the struct.
    /// - `name`: the method.
    ///
    /// Outputs: the struct whose `extend` block defines it, or `None`.
    pub(super) fn find_method(&self, s: &str, name: &str) -> Option<String> {
        if self.methods.contains_key(&(s.to_string(), name.to_string())) {
            return Some(s.to_string());
        }
        let ancestors = self.store.ancestors.get(s)?;
        ancestors
            .iter()
            .find(|a| self.methods.contains_key(&((*a).clone(), name.to_string())))
            .cloned()
    }

    /// Purpose: This function types a method call on a receiver.
    ///
    /// Inputs:
    /// - `recv`: the receiver's type.
    /// - `name`: the method.
    /// - `tys`: the argument types.
    /// - `args`: the argument expressions, when the call is written out.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the call's address.
    ///
    /// Outputs: the call's type.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn method_call(
        &mut self,
        recv: &Ty,
        name: &str,
        tys: Vec<Ty>,
        args: &'a [Expr],
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        match self.store.shallow(recv) {
            Ty::Struct(sn) if name == "drop" && self.find_method(&sn, "drop").is_some() => {
                self.report(
                    span,
                    "`drop` is a destructor, which runs by itself when the last reference to a \
                     value goes; it cannot be called"
                        .to_string(),
                );
                self.slot(f, node)
            }
            Ty::Struct(sn) => {
                // A field that holds a function: `obj.callback(x)`.
                if let Some(slot) = self.field_slot(&sn, name) {
                    return self.call_value(&slot, tys, span, f, node);
                }
                // Dispatch on every struct the receiver may actually hold.
                let mut kinds: Vec<String> =
                    self.constructed.iter().filter(|c| self.store.is_a(c, &sn)).cloned().collect();
                kinds.sort();
                if !kinds.contains(&sn) {
                    kinds.insert(0, sn.clone());
                }
                let result = self.slot(f, node);
                let mut targets = Vec::new();
                let mut found = false;
                if self.find_method(&sn, name).is_some() {
                    self.check_visible(f, &sn, name, true, span);
                }
                for kind in kinds {
                    let Some(owner) = self.find_method(&kind, name) else { continue };
                    found = true;
                    let info = self.methods[&(owner.clone(), name.to_string())].clone();
                    let mut all = vec![Ty::Struct(kind.clone())];
                    all.extend(tys.iter().cloned());
                    let Some(all) = self.fill_defaults(&info.name, info.params, all, span) else {
                        return result;
                    };
                    let Some(k) =
                        self.instantiate(FnKey::Method(owner, name.to_string()), all, span)
                    else {
                        return result;
                    };
                    let r = self.instance_result(&k);
                    self.unify(
                        &result,
                        &r,
                        span,
                        &format!(
                            "the results of '{name}' across {}'s kinds",
                            super::ty::display_name(&sn)
                        ),
                    );
                    targets.push((kind, k));
                }
                if !found {
                    let declared = std::iter::once(sn.clone())
                        .chain(self.store.ancestors.get(&sn).cloned().unwrap_or_default())
                        .find(|c| {
                            self.structs
                                .get(c)
                                .is_some_and(|i| i.declared.iter().any(|d| d == name))
                        });
                    let msg = match declared {
                        Some(c) => {
                            let c = super::ty::display_name(&c).to_string();
                            format!(
                                "class {c} declares `fn {name}` but nothing defines it; write `fn {c}::{name}(…) {{ … }}`"
                            )
                        }
                        None => format!(
                            "class '{}' has no method '{name}'",
                            super::ty::display_name(&sn)
                        ),
                    };
                    self.report(span, msg);
                    return result;
                }
                let t = if targets.len() == 1 {
                    Target::Instance(targets.remove(0).1)
                } else {
                    Target::Dispatch(targets)
                };
                self.record_target(f, node, t);
                result
            }
            // A value `toDict` reads takes the shape a dict or array method
            // asks for, and the call is checked again on it.
            Ty::Var(_)
                if self.is_todict_slot(recv)
                    && let Some(as_dict) = super::builtins::todict_method_shape(name) =>
            {
                self.settle_todict(recv, as_dict, span, f, node + 3);
                if matches!(self.store.shallow(recv), Ty::Var(_)) {
                    return self.slot(f, node);
                }
                self.method_call(recv, name, tys, args, span, f, node)
            }
            Ty::Var(_) => self.slot(f, node),
            Ty::Opt(inner) => {
                let inner = self.store.resolve(&inner);
                self.report(
                    span,
                    format!("this value may be nil; check it with 'if x != nil' before calling '{name}' on the {inner}"),
                );
                self.slot(f, node)
            }
            other => {
                self.record_target(f, node, Target::Builtin(format!("method:{name}")));
                super::builtins::primitive_method(self, &other, name, tys, args, span, f, node)
            }
        }
    }

    /// Purpose: This function types `join(f1, f2, …)`, which awaits several futures.
    ///
    /// Inputs:
    /// - `args`, `kwargs`: the call's arguments.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the call's address.
    ///
    /// Outputs: an array of the results.
    fn check_join(
        &mut self,
        args: &'a [Expr],
        kwargs: &'a [(String, Expr)],
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        let inner = self.slot(f, node);
        for a in args {
            let t = self.check_expr(a, f);
            let fut = Ty::Future(Box::new(inner.clone()));
            self.unify(&fut, &t, a.span, "the futures given to join");
        }
        let mut settle = false;
        for (k, v) in kwargs {
            let t = self.check_expr(v, f);
            if k == "settle" {
                self.unify(&t, &Ty::Bool, v.span, "join's settle");
                // The result's type depends on it, so it has to be written out.
                match v.kind {
                    ExprKind::Bool(b) => settle = b,
                    _ => self.report(
                        v.span,
                        "join's settle changes what join returns, so write `settle = true` or `settle = false`".into(),
                    ),
                }
            } else {
                self.report(v.span, format!("join has no parameter named '{k}'"));
            }
        }
        self.record_target(f, node, Target::Builtin("join".to_string()));
        if settle {
            let name = super::builtins::settled_struct(self, &inner);
            return Ty::Array(Box::new(Ty::Struct(name)));
        }
        let _ = span;
        Ty::Array(Box::new(inner))
    }

    /// Purpose: This function types `wait(futures)`, which answers the index of
    /// the first to finish. The futures may have different result types,
    /// since `wait` never reads a result.
    ///
    /// Inputs:
    /// - `args`: the call's arguments.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the call's address.
    ///
    /// Outputs: `int`.
    fn check_wait(&mut self, args: &'a [Expr], span: Span, f: &mut Frame, node: usize) -> Ty {
        self.record_target(f, node, Target::Builtin("wait".to_string()));
        if args.len() != 1 {
            self.report(
                span,
                format!("wait takes one array of futures, got {} arguments", args.len()),
            );
            return Ty::Int;
        }
        if let ExprKind::Array { elements } = &args[0].kind {
            for el in elements {
                let t = self.check_expr(el, f);
                match self.store.shallow(&t) {
                    Ty::Future(_) | Ty::Var(_) => {}
                    other => {
                        let other = self.store.resolve(&other);
                        self.report(el.span, format!("wait expects futures, got {other}"));
                    }
                }
            }
            return Ty::Int;
        }
        let t = self.check_expr(&args[0], f);
        let inner = self.slot(f, node);
        let want = Ty::Array(Box::new(Ty::Future(Box::new(inner))));
        self.unify(&want, &t, span, "wait's argument");
        Ty::Int
    }

    /// Purpose: This function types a call into a Rust package.
    ///
    /// Inputs:
    /// - `name`: the `__native$<pkg>$<fn>` reference.
    /// - `args`, `tys`: the arguments and their types.
    /// - `span`: where.
    /// - `f`: the frame.
    /// - `node`: the call's address.
    ///
    /// Outputs: the call's type, which the package's record declares (see
    /// `native.rs`). A number literal takes a sized parameter's type, as it does
    /// in an assignment.
    fn native_call(
        &mut self,
        name: &str,
        args: &'a [Expr],
        tys: Vec<Ty>,
        span: Span,
        f: &mut Frame,
        node: usize,
    ) -> Ty {
        let Some(sig) = self.natives.get(name).cloned() else {
            let fname = name.rsplit('$').next().unwrap_or(name);
            self.report(span, format!("the Rust package exports no function '{fname}'"));
            return self.slot(f, node);
        };
        if sig.params.len() != tys.len() {
            self.report(
                span,
                format!(
                    "{} takes {} argument{}, got {}",
                    sig.display,
                    sig.params.len(),
                    if sig.params.len() == 1 { "" } else { "s" },
                    tys.len()
                ),
            );
            return sig.ret;
        }
        for ((p, t), a) in sig.params.iter().zip(&tys).zip(args) {
            self.accept(p, a, t, a.span, &format!("the argument to {}", sig.display));
        }
        sig.ret
    }
}

/// Purpose: This function says whether control can reach the end of a body.
///
/// Inputs:
/// - `body`: the statements.
///
/// Outputs: true when the body may finish without a `return` or `raise`.
fn falls_off(body: &[Stmt]) -> bool {
    match body.last() {
        None => true,
        Some(Stmt::Return { .. }) | Some(Stmt::Raise { .. }) => false,
        Some(Stmt::If { then_body, else_body: Some(e), .. }) => {
            falls_off(then_body) || falls_off(e)
        }
        Some(Stmt::TryCatch { body, arms, .. }) => {
            falls_off(body) || arms.iter().any(|a| falls_off(&a.body))
        }
        Some(Stmt::While { condition, body, .. }) => {
            // `while (true) { … }` with no break never falls off.
            !(matches!(condition.kind, ExprKind::Bool(true)) && !has_break(body))
        }
        _ => true,
    }
}

/// Purpose: This function says whether a block always leaves: it ends in a
/// `return`, `raise`, `break` or `continue`.
///
/// Inputs:
/// - `body`: the statements.
///
/// Outputs: true when control never reaches the end of the block.
fn exits(body: &[Stmt]) -> bool {
    match body.last() {
        Some(
            Stmt::Return { .. } | Stmt::Raise { .. } | Stmt::Break { .. } | Stmt::Continue { .. },
        ) => true,
        Some(Stmt::If { then_body, else_body: Some(e), .. }) => exits(then_body) && exits(e),
        _ => false,
    }
}

/// Purpose: This function says whether a loop body breaks out of its own loop.
///
/// Inputs:
/// - `body`: the loop's statements.
///
/// Outputs: true when a `break` reaches this loop.
fn has_break(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::Break { .. } => true,
        Stmt::If { then_body, else_body, .. } => {
            has_break(then_body) || else_body.as_deref().is_some_and(has_break)
        }
        Stmt::TryCatch { body, arms, .. } => {
            has_break(body) || arms.iter().any(|a| has_break(&a.body))
        }
        _ => false,
    })
}

/// Purpose: This function gives a parameter default's type, which is always a literal.
///
/// Inputs:
/// - `e`: the default.
///
/// Outputs: its type.
fn literal_type(e: &Expr) -> Ty {
    match &e.kind {
        ExprKind::Integer(_) => Ty::Int,
        ExprKind::Float(_) => Ty::Float,
        ExprKind::Bool(_) => Ty::Bool,
        ExprKind::Str(_) => Ty::Str,
        _ => Ty::Nil,
    }
}

/// Purpose: This function spells an operator for an error message.
///
/// Inputs:
/// - `op`: the operator.
///
/// Outputs: its symbol.
/// Purpose: This enum holds a number literal's value, for a literal that takes
/// the type it meets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum NumLit {
    Int(i128),
    Float(f64),
}

/// Purpose: This function reads a number literal, negated or not.
///
/// Inputs:
/// - `e`: an expression.
///
/// Outputs: the literal's value, or `None` when `e` is not a number literal.
pub(super) fn num_literal(e: &Expr) -> Option<NumLit> {
    match &e.kind {
        ExprKind::Integer(v) => Some(NumLit::Int(*v as i128)),
        ExprKind::Float(x) => Some(NumLit::Float(*x)),
        ExprKind::UnaryOp { op: UnaryOpKind::Neg, operand } => match &operand.kind {
            ExprKind::Integer(v) => Some(NumLit::Int(-(*v as i128))),
            ExprKind::Float(x) => Some(NumLit::Float(-*x)),
            _ => None,
        },
        _ => None,
    }
}

/// Purpose: This function names the converter that makes a value of a type.
///
/// Inputs:
/// - `t`: the type.
///
/// Outputs: the converter's name, such as `toInt`, or `None` for a type with
/// none.
pub(super) fn converter_of(t: &Ty) -> Option<&'static str> {
    Some(match t {
        Ty::Int => "toInt",
        Ty::Float => "toFloat",
        Ty::Str => "toString",
        Ty::Bool => "toBool",
        Ty::Char => "toChar",
        Ty::Sized(s) => s.converter(),
        _ => return None,
    })
}

fn op_symbol(op: &BinOpKind) -> &'static str {
    match op {
        BinOpKind::Add => "+",
        BinOpKind::Sub => "-",
        BinOpKind::Mul => "*",
        BinOpKind::Div => "/",
        BinOpKind::Mod => "%",
        BinOpKind::BitAnd => "&",
        BinOpKind::BitOr => "|",
        BinOpKind::BitXor => "^",
        BinOpKind::Shl => "<<",
        BinOpKind::Shr => ">>",
        BinOpKind::And => "&&",
        BinOpKind::Or => "||",
        BinOpKind::Eq => "==",
        BinOpKind::Ne => "!=",
        BinOpKind::Lt => "<",
        BinOpKind::Gt => ">",
        BinOpKind::Le => "<=",
        BinOpKind::Ge => ">=",
        BinOpKind::In => "in",
        BinOpKind::NotIn => "not in",
    }
}

/// Purpose: This function adds a suggestion to a mismatch the language has an
/// answer for.
///
/// Inputs:
/// - `a`, `b`: the two types that did not join.
///
/// Outputs: a sentence starting with "; ", or nothing.
fn mismatch_hint(a: &Ty, b: &Ty) -> String {
    let structs = matches!(a, Ty::Struct(_)) && matches!(b, Ty::Struct(_));
    if structs {
        return "; give both classes a shared parent class to keep them together".to_string();
    }
    if matches!((a, b), (Ty::Int, Ty::Float) | (Ty::Float, Ty::Int)) {
        return "; convert one with float(x) or int(x)".to_string();
    }
    String::new()
}

/// Purpose: This function words the refusal of a method used as a value.
///
/// Inputs:
/// - `name`: the method.
///
/// Outputs: the message, naming what to write instead.
fn method_value_message(name: &str) -> String {
    format!(
        "a method is called, not passed: write `x.{name}(…)` where it is needed, or pass `x` to \
         the function that calls it"
    )
}

/// Purpose: This function collects the variables a condition's type tests
/// name, as in `x is int and y is int`.
///
/// Inputs:
/// - `e`: the condition.
/// - `out`: where the names go.
///
/// Outputs: none.
fn tested_names(e: &Expr, out: &mut Vec<String>) {
    match &e.kind {
        ExprKind::Is { value, .. } => {
            if let ExprKind::Identifier(n) = &value.kind {
                out.push(n.clone());
            }
        }
        ExprKind::UnaryOp { operand, .. } => tested_names(operand, out),
        ExprKind::BinOp { left, right, .. } => {
            tested_names(left, out);
            tested_names(right, out);
        }
        _ => {}
    }
}

/// Purpose: This function says whether a name is the inference prelude's
/// package for one model, `__infer@qwen3-14b`: the copy of the prelude
/// `src/infer/rewrite.rs` makes for each model a program's prompts name.
pub(crate) fn is_model_infer(name: &str) -> bool {
    name.starts_with("__infer@")
}
