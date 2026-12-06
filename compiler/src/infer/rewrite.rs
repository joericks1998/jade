//! Turning each prompt dereference into a call into the inference prelude.
//!
//! `?p` is syntax the checker types, as `str`, or as `T` for `toT(?p)`, and
//! nothing after the checker knows. Before the merged program is checked, this
//! pass adds `prelude.jde` to it, in a namespace of its own as any imported
//! module is, and replaces each dereference with a call into it:
//!
//! ```text
//! ?p          →  reply$N(__infer.text(p), __infer.kit(p))
//! toInt(?p)   →  reply_int$N(__infer.text(p), __infer.kit(p))
//! ?p |> f     →  reply_pieces$N(__infer.text(p), kit = __infer.kit(p)) |> f
//! ```
//!
//! `__infer.kit(p)` is 0 for a plain prompt and 1 or 2 for one built with
//! `dovata::promptkit`, thinking off or on: MIR writes it from `p`'s type, and
//! the prelude opens such a prompt in the model's chat format.
//!
//! ```text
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

use crate::frontend::ast::{
    CatchArm, Expr, ExprKind, FStrPart, FnKind, PipeStage, Stmt, StructFieldDef,
};
use crate::frontend::error::Span;

/// The namespace id the prelude's names are mangled with, as `reply$<id>`.
/// Far above any id the import pass hands out, so the two never meet.
pub const PRELUDE_ID: u32 = u32::MAX - 7;

/// The prelude's source.
pub const PRELUDE: &str = include_str!("prelude.jde");

/// Purpose: This function gives the prelude's source with `reply_stream`
/// added: `reply_pieces` as an `async pipe fn`, so a source of `?a, ?b |> f`
/// streams its reply on a thread of its own and `f` reads it as a handle.
/// It is made from `reply_pieces`'s own text so the two never drift apart.
fn prelude_source() -> String {
    let head = "pipe fn reply_pieces(";
    let start =
        PRELUDE.find(&format!("\n{head}")).map(|i| i + 1).expect("the prelude has reply_pieces");
    let len = PRELUDE[start..].find("\n}\n").expect("reply_pieces ends") + 3;
    let body = &PRELUDE[start..start + len];
    format!("{PRELUDE}\n{}", body.replacen(head, "async pipe fn reply_stream(", 1))
}

/// Purpose: This function adds the inference prelude to a program that
/// dereferences a prompt, and rewrites each dereference into a call into it.
///
/// Inputs:
/// - `stmts`: the merged program.
///
/// Outputs: the program, unchanged when it dereferences no prompt, or a message
/// when the prelude does not compile, which is a compiler bug.
pub fn inject(stmts: Vec<Stmt>) -> Result<Vec<Stmt>, String> {
    inject_routed(stmts).map(|i| i.stmts)
}

/// Purpose: This struct holds what [`inject_routed`] gives the build.
pub struct Injected {
    /// The program, with the prelude added when it dereferences a prompt, and
    /// with no grammar declarations left.
    pub stmts: Vec<Stmt>,
    /// The start each promptkit model's prompts share, as Jade, which
    /// [`route`] pins in that model's copy of the prelude.
    pub pinned: std::collections::HashMap<String, String>,
    /// Each grammar the program declares, by the id `?p |> G` passes the
    /// prelude, which the build turns into token tables for each model.
    pub grammars: Vec<crate::gbnf::Dfa>,
}

/// Purpose: This function is [`inject`], also giving the start each
/// promptkit model's prompts share and the program's grammars.
pub fn inject_routed(mut stmts: Vec<Stmt>) -> Result<Injected, String> {
    note_model_vars(&stmts);
    let mut found = Seen::for_program(&stmts);
    let classes = class_json_fields(&stmts);
    let mut staged = std::collections::HashSet::new();
    each_expr_mut(&mut stmts, &mut |e| note_stage_names(e, &mut staged));
    let mut grammars = found.collect_grammars(&stmts, &classes, &staged)?;
    found.collect_json_stages(&mut stmts, &classes, &mut grammars)?;
    for s in &mut stmts {
        stmt(s, &mut found)?;
    }
    // A grammar is not a value: its declaration has done its work.
    stmts.retain(|s| !matches!(s, Stmt::GrammarDecl { .. }));
    if !found.any {
        return Ok(Injected { stmts, pinned: Default::default(), grammars });
    }
    let mut per_model = std::collections::HashMap::new();
    for (m, _) in &found.starts {
        if let Some(m) = m
            && !m.is_empty()
        {
            per_model.insert(m.clone(), jade_text(&found.pinned_for(Some(m))));
        }
    }
    // The text every prompt starts with, which the prelude reads into the KV
    // cache once and pins there, as a function of the prelude's own.
    let source = format!(
        "{}\n// The text every prompt of this program starts with, which\n// src/infer/rewrite.rs found; the prelude pins it in the KV cache.\nfn pinned_text() {{\n    return {}\n}}\n",
        prelude_source(),
        jade_text(&found.pinned())
    );
    let mut prelude =
        crate::mir::imports::namespace_source(&source, "the inference prelude", PRELUDE_ID)
            .map_err(|e| format!("internal compiler error in the inference prelude: {e}"))?;
    prelude.extend(stmts);
    Ok(Injected { stmts: prelude, pinned: per_model, grammars })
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
    starts: Vec<(Option<String>, Vec<Seg>)>,
    /// What each top-level prompt declaration's text starts with, by name,
    /// which a dereference of the name reads.
    decls: std::collections::HashMap<String, Start>,
    /// Every `pipe fn` and `async pipe fn` in the program, by name.
    pipe_fns: HashSet<String>,
    /// Every `async pipe fn`, by name, with how many parameters it has
    /// without a default: the sources `?a, ?b |> f` must give it.
    async_pipes: std::collections::HashMap<String, usize>,
    /// The names bound to a pipe's output where the walk is: the program's
    /// globals, then the function being walked's own.
    pipe_vars: Vec<HashSet<String>>,
    /// Each declared grammar's id, by its name after imports are merged.
    grammars: std::collections::HashMap<String, i64>,
}

impl Seen {
    /// Purpose: This function numbers the program's grammar declarations and
    /// compiles each one's GBNF, which the per-file pass already checked: a
    /// `gbnf.compile` literal's, or the JSON of a `grammarkit.json(C)` class.
    ///
    /// Inputs:
    /// - `stmts`: the merged program.
    /// - `classes`: each class's fields as JSON, from [`class_json_fields`].
    ///
    /// Outputs: each grammar's DFA, by id, or an internal error.
    fn collect_grammars(
        &mut self,
        stmts: &[Stmt],
        classes: &ClassJson,
        staged: &std::collections::HashSet<String>,
    ) -> Result<Vec<crate::gbnf::Dfa>, String> {
        let json = json_fn_name();
        let mut dfas = Vec::new();
        for s in stmts {
            let Stmt::GrammarDecl { name, body, span } = s else { continue };
            // A grammar no stage names gets no id and no tables, so a
            // library's unused grammars cost nothing; the name stays known so
            // using it as a value is still the misplaced-grammar error.
            if !staged.contains(name) {
                self.grammars.insert(name.clone(), -1);
                continue;
            }
            let source = match (&body.kind, json_class(body, &json)) {
                (_, Some(class)) => classes.get(&class).map(|f| crate::gbnf::json_object(f)),
                (ExprKind::Call { args, .. }, None) => match args.first().map(|a| &a.kind) {
                    Some(ExprKind::Str(text)) => Some(text.clone()),
                    _ => None,
                },
                _ => None,
            };
            let compiled = source.map(|text| crate::gbnf::compile(&text));
            let Some(Ok(dfa)) = compiled else {
                return Err(format!(
                    "[{}:{}] internal compiler error: the grammar '{name}' was not checked",
                    span.line, span.col
                ));
            };
            self.grammars.insert(name.clone(), dfas.len() as i64);
            dfas.push(dfa);
        }
        Ok(dfas)
    }

    /// Purpose: This function gives each `grammarkit.json(C)` stage the name
    /// of C's JSON grammar, which no identifier can be, numbering and
    /// compiling the grammar the first time; a call of `grammarkit.json`
    /// anywhere but a stage is the misplaced-grammar error.
    ///
    /// Inputs:
    /// - `stmts`: the merged program, whose stages this renames.
    /// - `classes`: each class's fields as JSON.
    /// - `dfas`: the grammars so far, which this adds to.
    ///
    /// Outputs: `Ok(())`, or the first error.
    fn collect_json_stages(
        &mut self,
        stmts: &mut [Stmt],
        classes: &ClassJson,
        dfas: &mut Vec<crate::gbnf::Dfa>,
    ) -> Result<(), String> {
        let json = json_fn_name();
        let mut err = None;
        each_expr_mut(stmts, &mut |e| self.json_stage(e, &json, classes, dfas, &mut err));
        if let Some(e) = err {
            return Err(e);
        }
        each_expr_mut(stmts, &mut |e| json_misplaced(e, &json, &mut err));
        err.map_or(Ok(()), Err)
    }

    /// Purpose: This function renames the `grammarkit.json(C)` stages of one
    /// pipe, for [`Seen::collect_json_stages`], keeping its first error.
    fn json_stage(
        &mut self,
        e: &mut Expr,
        json: &str,
        classes: &ClassJson,
        dfas: &mut Vec<crate::gbnf::Dfa>,
        err: &mut Option<String>,
    ) {
        let ExprKind::Pipe { stages, .. } = &mut e.kind else { return };
        for stage in stages {
            let Some(class) = json_class(&stage.callee, json) else { continue };
            let name = format!("grammarkit.json({class})");
            if !self.grammars.contains_key(&name) {
                let source = classes.get(&class).map(|f| crate::gbnf::json_object(f));
                match source.map(|text| crate::gbnf::compile(&text)) {
                    Some(Ok(dfa)) => {
                        self.grammars.insert(name.clone(), dfas.len() as i64);
                        dfas.push(dfa);
                    }
                    Some(Err(e)) => {
                        let at = stage.span;
                        err.get_or_insert(format!(
                            "[{}:{}] grammarkit.json: the JSON for this class is too large to \
                             constrain a reply with: {}",
                            at.line, at.col, e.message
                        ));
                    }
                    None => {
                        let at = stage.span;
                        err.get_or_insert(format!(
                            "[{}:{}] internal compiler error: grammarkit.json names a class \
                             the program does not define",
                            at.line, at.col
                        ));
                    }
                }
            }
            stage.callee = node(ExprKind::Identifier(name), stage.span);
        }
    }

    /// Purpose: This function says whether an expression is `?p |> G` and
    /// nothing more, a prompt's reply shaped by a grammar, and which grammar.
    fn grammar_reply(&self, e: &Expr) -> Option<i64> {
        let ExprKind::Pipe { source, stages } = &e.kind else { return None };
        let ExprKind::PromptDeref { expr: inner, output_type: None, .. } = &source.kind else {
            return None;
        };
        if stages.len() != 1 || self.derefs_pipe(inner) {
            return None;
        }
        self.grammar_of(&stages[0])
    }

    /// Purpose: This function says which grammar a pipe stage names, if it is
    /// one, by id.
    fn grammar_of(&self, stage: &PipeStage) -> Option<i64> {
        match &stage.callee.kind {
            ExprKind::Identifier(n) => self.grammars.get(n).copied(),
            _ => None,
        }
    }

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
            if let Stmt::AsyncFnDef { name, kind: FnKind::Pipe, params, .. } = s {
                let positional = params.iter().filter(|(_, d)| d.is_none()).count();
                seen.async_pipes.insert(name.clone(), positional);
            }
        }
        // A plain function whose every return is a pipe's output gives one
        // too, as `sh.signals` returns the handle it set up: until no more are
        // found, since one may return another's call.
        loop {
            let mut more: Vec<String> = Vec::new();
            for s in stmts {
                if let Stmt::FnDef { name, kind: FnKind::Plain, body, .. } = s
                    && !seen.pipe_fns.contains(name)
                    && seen.returns_pipe(body)
                {
                    more.push(name.clone());
                }
            }
            if more.is_empty() {
                break;
            }
            seen.pipe_fns.extend(more);
        }
        for s in stmts {
            if let Stmt::PromptDecl { name, body, .. } = s {
                let st = start(body, &seen.decls);
                seen.decls.insert(name.clone(), st);
            }
        }
        let mut globals = HashSet::new();
        seen.collect_pipe_vars(stmts, &mut globals, false);
        seen.pipe_vars.push(globals);
        seen
    }

    /// Purpose: This function says whether a function body returns a pipe's
    /// output from every `return`, and has at least one. A function defined
    /// inside it returns for itself, so its body is not looked into.
    fn returns_pipe(&self, body: &[Stmt]) -> bool {
        fn walk(seen: &Seen, stmts: &[Stmt], any: &mut bool) -> bool {
            for s in stmts {
                let returns = match s {
                    Stmt::Return { value: Some(v), .. } => {
                        *any = true;
                        seen.is_pipe_value(v)
                    }
                    Stmt::Return { value: None, .. } => false,
                    Stmt::If { then_body, else_body, .. } => {
                        walk(seen, then_body, any)
                            && else_body.as_ref().is_none_or(|e| walk(seen, e, any))
                    }
                    Stmt::While { body, .. } | Stmt::For { body, .. } => walk(seen, body, any),
                    Stmt::TryCatch { body, arms, .. } => {
                        walk(seen, body, any) && arms.iter().all(|a| walk(seen, &a.body, any))
                    }
                    _ => true,
                };
                if !returns {
                    return false;
                }
            }
            true
        }
        let mut any = false;
        walk(self, body, &mut any) && any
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

    /// Purpose: This function notes the fixed text a prompt declaration's
    /// text starts with. A promptkit prompt is noted where it is
    /// dereferenced instead, since `?` adds the start of the conversation.
    fn prompt(&mut self, body: &Expr) {
        let st = start(body, &self.decls);
        if st.kit.is_none() {
            self.starts.push((None, st.segs));
        }
    }

    /// Purpose: This function notes what a dereferenced prompt's text starts
    /// with, as `?` sends it. A name of a plain prompt is left to its
    /// declaration; a name it cannot trace is left out.
    fn deref(&mut self, inner: &Expr) {
        let st = start(inner, &self.decls);
        let named = matches!(inner.kind, ExprKind::Identifier(_) | ExprKind::FieldAccess { .. });
        match st.kit {
            // A promptkit prompt goes to its model's copy of the prelude,
            // which pins what that model's prompts share. One whose model
            // cannot be traced pins nothing.
            Some(system) => {
                let mut segs = vec![Seg::Data(3)];
                if !system {
                    segs.push(Seg::Data(4));
                }
                segs.extend(st.segs);
                if let Some(m) = st.model {
                    self.starts.push((Some(m), segs));
                }
            }
            None if !named => self.starts.push((None, st.segs)),
            None => {}
        }
    }

    /// Purpose: This function gives the text every prompt the program builds
    /// starts with: the longest common start of them all, "" when one starts
    /// with nothing fixed.
    fn pinned(&self) -> Vec<Seg> {
        self.pinned_for(None)
    }

    /// Purpose: This function gives the text every prompt for one model
    /// starts with, `None` for the program's own model's prompts.
    fn pinned_for(&self, model: Option<&str>) -> Vec<Seg> {
        let mut it = self.starts.iter().filter(|(m, _)| m.as_deref() == model).map(|(_, s)| s);
        let Some(first) = it.next() else { return Vec::new() };
        let mut common: Vec<Seg> = first.clone();
        for s in it {
            let mut out = Vec::new();
            for (a, b) in common.iter().zip(s) {
                match (a, b) {
                    _ if a == b => out.push(a.clone()),
                    (Seg::Lit(x), Seg::Lit(y)) => {
                        let n = x
                            .char_indices()
                            .zip(y.chars())
                            .take_while(|((_, p), q)| p == q)
                            .count();
                        let end = x.char_indices().nth(n).map_or(x.len(), |(i, _)| i);
                        out.push(Seg::Lit(x[..end].to_string()));
                        break;
                    }
                    _ => break,
                }
            }
            common = out;
        }
        common
    }
}

/// Purpose: This enum holds one piece of a prompt's fixed start: text, or a
/// piece of the model's turn format, `__infer.data(k)`.
#[derive(Debug, Clone, PartialEq)]
enum Seg {
    Lit(String),
    Data(u8),
}

/// Purpose: This struct holds what a prompt expression starts with.
#[derive(Debug, Clone, Default)]
struct Start {
    /// The fixed start.
    segs: Vec<Seg>,
    /// Whether it is the whole expression.
    whole: bool,
    /// `Some` for a promptkit prompt: whether it starts with a system turn.
    kit: Option<bool>,
    /// A promptkit prompt's model, when its `model =` names a top-level
    /// `let m = promptkit.model("name")`.
    model: Option<String>,
}

/// Purpose: This function names the promptkit function a callee is, after
/// the import pass: `system_prompt`, `user` or `turn`.
fn promptkit_fn(callee: &Expr) -> Option<&str> {
    match &callee.kind {
        ExprKind::Identifier(n) => match crate::stdlib::owner(n) {
            Some((lib, short)) if lib.root == "dovata" && lib.name == "promptkit" => Some(short),
            _ => None,
        },
        _ => None,
    }
}

/// Purpose: This function works out the fixed start of a prompt expression,
/// through promptkit's turns and the names of top-level prompts.
fn start(e: &Expr, decls: &std::collections::HashMap<String, Start>) -> Start {
    MODEL_VARS.with(|m| start_in(e, decls, &m.borrow()))
}

std::thread_local! {
    /// The program's top-level `let m = promptkit.model("name")`s, by name,
    /// while a rewrite runs.
    static MODEL_VARS: std::cell::RefCell<std::collections::HashMap<String, String>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Purpose: This function notes the program's promptkit model variables, for
/// [`start`].
fn note_model_vars(stmts: &[Stmt]) {
    let mut out = std::collections::HashMap::new();
    for s in stmts {
        if let Stmt::Let { name, value, .. } = s
            && let ExprKind::Call { callee, args, .. } = &value.kind
            && promptkit_fn(callee) == Some("model")
            && let Some(ExprKind::Str(m)) = args.first().map(|a| &a.kind)
        {
            out.insert(name.clone(), m.clone());
        }
    }
    MODEL_VARS.with(|m| *m.borrow_mut() = out);
}

/// Purpose: This function is [`start`], with the model variables.
fn start_in(
    e: &Expr,
    decls: &std::collections::HashMap<String, Start>,
    vars: &std::collections::HashMap<String, String>,
) -> Start {
    let start = |e: &Expr, d: &std::collections::HashMap<String, Start>| start_in(e, d, vars);
    match &e.kind {
        ExprKind::Str(_) | ExprKind::FStr { .. } => {
            let (t, whole) = fixed_start(e);
            Start {
                segs: if t.is_empty() { Vec::new() } else { vec![Seg::Lit(t)] },
                whole,
                kit: None,
                model: None,
            }
        }
        ExprKind::PromptLiteral { body } => start(body, decls),
        ExprKind::Identifier(n) => decls.get(n).cloned().unwrap_or_default(),
        ExprKind::BinOp { left, op: crate::frontend::ast::BinOpKind::Add, right } => {
            let l = start(left, decls);
            if !l.whole {
                return l;
            }
            let r = start(right, decls);
            let kit = if l.segs.is_empty() { r.kit.or(l.kit) } else { l.kit.or(r.kit) };
            let model = l.model.or(r.model);
            let mut segs = l.segs;
            segs.extend(r.segs);
            Start { segs, whole: r.whole, kit, model }
        }
        ExprKind::Call { callee, args, kwargs } => {
            let Some(f) = promptkit_fn(callee) else { return Start::default() };
            let role = match f {
                "system_prompt" => "system",
                "user" => "user",
                "turn" => match kwargs.iter().find(|(k, _)| k == "role").map(|(_, v)| &v.kind) {
                    None => "user",
                    Some(ExprKind::Str(r)) => r.as_str(),
                    Some(_) => return Start::default(),
                },
                _ => return Start::default(),
            };
            let (pre, post) = match role {
                "system" => (5, 6),
                "user" => (7, 8),
                "assistant" => (9, 10),
                _ => return Start::default(),
            };
            let kit = Some(role == "system");
            let model = match kwargs.iter().find(|(k, _)| k == "model").map(|(_, v)| &v.kind) {
                Some(ExprKind::Identifier(v)) => vars.get(v).cloned(),
                _ => None,
            };
            let mut segs = vec![Seg::Data(pre)];
            let Some(body) = args.first() else {
                return Start { segs, whole: false, kit, model };
            };
            let b = start(body, decls);
            segs.extend(b.segs);
            if b.whole {
                segs.push(Seg::Data(post));
            }
            Start { segs, whole: b.whole, kit, model }
        }
        _ => Start::default(),
    }
}

/// Purpose: This function writes a fixed start as a Jade expression, for
/// `pinned_text`. Text a literal cannot carry ends it there.
fn jade_text(segs: &[Seg]) -> String {
    let mut parts = vec!["\"\"".to_string()];
    for s in segs {
        match s {
            Seg::Data(k) => parts.push(format!("__infer.data({k})")),
            Seg::Lit(t) => {
                let l = literal(t);
                if l.is_empty() && !t.is_empty() {
                    break;
                }
                parts.push(format!("\"{l}\""));
            }
        }
    }
    parts.join(" + ")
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
        ExprKind::PromptDeref { expr: inner, output_type: None, .. }
            if found.derefs_pipe(inner) =>
        {
            expr(inner, found)?;
            let inner = std::mem::replace(inner.as_mut(), node(ExprKind::Bool(false), e.span));
            e.kind = ExprKind::Pipe { source: Box::new(inner), stages: Vec::new() };
        }
        ExprKind::PromptDeref { expr: inner, output_type, .. } => {
            found.deref(inner);
            expr(inner, found)?;
            found.any = true;
            let Some(f) = target(output_type.as_deref()) else { return Ok(()) };
            let span = e.span;
            let kit = kit_of(inner, span);
            let inner = std::mem::replace(inner.as_mut(), node(ExprKind::Bool(false), span));
            e.kind = ExprKind::Call {
                callee: Box::new(node(ExprKind::Identifier(format!("{f}${PRELUDE_ID}")), span)),
                args: vec![text_of(inner, span), kit],
                kwargs: Vec::new(),
            };
        }
        ExprKind::Is { value, .. } => expr(value, found)?,
        ExprKind::Call { callee, args, kwargs } => {
            // `toInt(?p |> G)`: a converter reads the grammar's whole reply as
            // one string, which the prelude's `reply_text` collects.
            match converter_of_grammar(callee, args, found) {
                Some(id) => whole_grammar_reply(&mut args[0], id, found)?,
                None => {
                    expr(callee, found)?;
                    for a in args {
                        expr(a, found)?;
                    }
                }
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
        // `?a, ?b |> f |> …`: `f`, an `async pipe fn`, is called with each
        // source as a handle, a prompt's reply streamed by the prelude's
        // `reply_stream` on a thread of its own, and heads the rest.
        ExprKind::Pipe { source, stages } if matches!(source.kind, ExprKind::Sources { .. }) => {
            let ExprKind::Sources { items } =
                std::mem::replace(&mut source.kind, ExprKind::Bool(false))
            else {
                unreachable!("matched above")
            };
            let span = e.span;
            if stages.is_empty() {
                return Err(format!(
                    "[{}:{}] internal compiler error: several sources with no stage",
                    span.line, span.col
                ));
            }
            let mut first = stages.remove(0);
            if found.grammar_of(&first).is_some() {
                return Err(grammar_misplaced(first.span));
            }
            if let ExprKind::Identifier(n) = &first.callee.kind {
                match found.async_pipes.get(n) {
                    Some(&k) if k == items.len() => {}
                    Some(&k) => {
                        return Err(format!(
                            "[{}:{}] '{n}' takes {k} source{}, but {} feed it: an async pipe fn \
                             with several sources has one positional parameter for each, and its \
                             keyword arguments are never sources",
                            first.span.line,
                            first.span.col,
                            if k == 1 { "" } else { "s" },
                            items.len()
                        ));
                    }
                    None if found.pipe_fns.contains(n) => {
                        return Err(format!(
                            "[{}:{}] a stage with {} sources reads them on a thread of its own, so \
                             it must be an `async pipe fn`; '{n}' is a plain pipe fn",
                            first.span.line,
                            first.span.col,
                            items.len()
                        ));
                    }
                    None => {}
                }
            }
            let mut args = Vec::with_capacity(items.len());
            for item in items {
                let ispan = item.span;
                let ExprKind::PromptDeref { expr: inner, output_type: None, .. } = item.kind else {
                    return Err(format!(
                        "[{}:{}] each source of a pipe with several is `?x`: a prompt, or a pipe \
                         handle; a typed dereference gives one whole reply, not a stream",
                        ispan.line, ispan.col
                    ));
                };
                let mut inner = *inner;
                if found.derefs_pipe(&inner) {
                    expr(&mut inner, found)?;
                    args.push(inner);
                } else {
                    found.deref(&inner);
                    expr(&mut inner, found)?;
                    found.any = true;
                    let kit = kit_of(&inner, ispan);
                    args.push(node(
                        ExprKind::Call {
                            callee: Box::new(node(
                                ExprKind::Identifier(format!("reply_stream${PRELUDE_ID}")),
                                ispan,
                            )),
                            args: vec![text_of(inner, ispan)],
                            kwargs: vec![("kit".to_string(), kit)],
                        },
                        ispan,
                    ));
                }
            }
            for (_, v) in &mut first.kwargs {
                expr(v, found)?;
            }
            **source = node(
                ExprKind::Call { callee: Box::new(first.callee), args, kwargs: first.kwargs },
                first.span,
            );
            for st in stages {
                expr(&mut st.callee, found)?;
                for (_, v) in &mut st.kwargs {
                    expr(v, found)?;
                }
            }
        }
        ExprKind::Sources { .. } => {
            return Err(format!(
                "[{}:{}] several sources, `?a, ?b`, only head a pipe: follow them with `|>` and an \
                 async pipe fn that takes one parameter per source",
                e.span.line, e.span.col
            ));
        }
        // `?p |> f`: the source becomes the prelude's generator of the reply's
        // pieces, so the pipe calls `f` on each as the model writes it.
        ExprKind::Pipe { source, stages } => {
            match &mut source.kind {
                // `?s |> f` on a pipe's output: `s` is the source.
                ExprKind::PromptDeref { expr: inner, output_type: None, .. }
                    if found.derefs_pipe(inner) =>
                {
                    if let Some(first) = stages.first()
                        && found.grammar_of(first).is_some()
                    {
                        return Err(grammar_misplaced(first.span));
                    }
                    expr(inner, found)?;
                    let inner =
                        std::mem::replace(inner.as_mut(), node(ExprKind::Bool(false), e.span));
                    *source = Box::new(inner);
                }
                ExprKind::PromptDeref { expr: inner, output_type: None, .. } => {
                    found.deref(inner);
                    expr(inner, found)?;
                    found.any = true;
                    let span = source.span;
                    let kit = kit_of(inner, span);
                    let inner =
                        std::mem::replace(inner.as_mut(), node(ExprKind::Bool(false), span));
                    let mut kwargs = vec![("kit".to_string(), kit)];
                    // `?p |> G`: the grammar is no stage of its own; the
                    // prelude constrains the reply's tokens with it.
                    let grammar = stages.first().and_then(|s| found.grammar_of(s));
                    if let Some(id) = grammar {
                        let g = stages.remove(0);
                        if g.tap || !g.kwargs.is_empty() {
                            return Err(grammar_misplaced(g.span));
                        }
                        kwargs
                            .push(("grammar_id".to_string(), node(ExprKind::Integer(id), g.span)));
                    }
                    source.kind = ExprKind::Call {
                        callee: Box::new(node(
                            ExprKind::Identifier(format!("reply_pieces${PRELUDE_ID}")),
                            span,
                        )),
                        args: vec![text_of(inner, span)],
                        kwargs,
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
        ExprKind::Identifier(n) if found.grammars.contains_key(n.as_str()) => {
            return Err(grammar_misplaced(e.span));
        }
        ExprKind::Integer(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Identifier(_) => {}
    }
    Ok(())
}

/// Purpose: This function says whether a call is a converter, `toInt` or one
/// of its kin, around `?p |> G` alone, and which grammar.
fn converter_of_grammar(callee: &Expr, args: &[Expr], found: &Seen) -> Option<i64> {
    let ExprKind::Identifier(name) = &callee.kind else { return None };
    if !name.starts_with("to") || !crate::core::GLOBAL_NAMES.contains(&name.as_str()) {
        return None;
    }
    match args {
        [arg] => found.grammar_reply(arg),
        _ => None,
    }
}

/// Purpose: This function turns `?p |> G` into `reply_text$N(text, kit, id)`,
/// the grammar's whole reply as one string.
///
/// Inputs:
/// - `arg`: the pipe, which [`converter_of_grammar`] matched.
/// - `id`: its grammar.
/// - `found`: what the walk has seen.
fn whole_grammar_reply(arg: &mut Expr, id: i64, found: &mut Seen) -> Result<(), String> {
    let span = arg.span;
    let ExprKind::Pipe { source, .. } = &mut arg.kind else { return Ok(()) };
    let ExprKind::PromptDeref { expr: inner, .. } = &mut source.kind else { return Ok(()) };
    found.deref(inner);
    expr(inner, found)?;
    found.any = true;
    let kit = kit_of(inner, span);
    let inner = std::mem::replace(inner.as_mut(), node(ExprKind::Bool(false), span));
    let text = text_of(inner, span);
    let reply_text = node(ExprKind::Identifier(format!("reply_text${PRELUDE_ID}")), span);
    *arg = node(
        ExprKind::Call {
            callee: Box::new(reply_text),
            args: vec![text, kit, node(ExprKind::Integer(id), span)],
            kwargs: Vec::new(),
        },
        span,
    );
    Ok(())
}

/// Each class's fields, in order, with the JSON each takes, by the class's
/// name as the merged program spells it.
type ClassJson = std::collections::HashMap<String, Vec<(String, crate::gbnf::JsonValue)>>;

/// Purpose: This function gives the name `grammarkit.json` has once the
/// import pass has namespaced it.
fn json_fn_name() -> String {
    let kit = crate::stdlib::by_name("grammarkit").expect("dovata::grammarkit is a library");
    format!("json${}", kit.id())
}

/// Purpose: This function gives the class `e` names when it is a call of
/// `grammarkit.json`, whose name is `json`.
fn json_class(e: &Expr, json: &str) -> Option<String> {
    let ExprKind::Call { callee, args, .. } = &e.kind else { return None };
    let ExprKind::Identifier(name) = &callee.kind else { return None };
    if name != json {
        return None;
    }
    match args.as_slice() {
        [arg] => match &arg.kind {
            ExprKind::Identifier(class) => Some(class.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Purpose: This function keeps the misplaced-grammar error for a call of
/// `grammarkit.json` outside a stage, which [`Seen::json_stage`] left.
fn json_misplaced(e: &mut Expr, json: &str, err: &mut Option<String>) {
    if json_class(e, json).is_some() {
        err.get_or_insert(grammar_misplaced(e.span));
    }
}

/// Purpose: This function gives every class's fields as JSON, for
/// `grammarkit.json`. A field's type decorator says what JSON it takes, else
/// its default's literal does, else it takes a string; a prompt field is an
/// instruction to the model, not data, and is left out.
fn class_json_fields(stmts: &[Stmt]) -> ClassJson {
    use crate::gbnf::JsonValue;
    let mut classes = ClassJson::new();
    for s in stmts {
        let Stmt::StructDef { name, fields, members, .. } = s else { continue };
        let mut out = Vec::new();
        for field in fields {
            let typed = members.decorators.iter().find(|(m, _)| m == field.name());
            let mut value = None;
            for d in typed.map(|(_, ds)| ds.as_slice()).unwrap_or(&[]) {
                let v = match d.as_str() {
                    "int" | "byte" | "short" | "ushort" | "int32" | "uint32" | "long" | "ulong" => {
                        Some(JsonValue::Int)
                    }
                    "float" | "float32" | "double" => Some(JsonValue::Float),
                    "bool" => Some(JsonValue::Bool),
                    "char" => Some(JsonValue::Char),
                    "str" => Some(JsonValue::Str),
                    _ => None,
                };
                value = value.or(v);
            }
            let default = match field {
                StructFieldDef::Prompt { .. } => continue,
                StructFieldDef::Required(_) => JsonValue::Str,
                StructFieldDef::Let { default, .. } => match &default.kind {
                    ExprKind::Integer(_) => JsonValue::Int,
                    ExprKind::Float(_) => JsonValue::Float,
                    ExprKind::Bool(_) => JsonValue::Bool,
                    _ => JsonValue::Str,
                },
            };
            out.push((field.name().to_string(), value.unwrap_or(default)));
        }
        classes.insert(name.clone(), out);
    }
    classes
}

/// Purpose: This function gives the error for a grammar used anywhere but
/// as the first stage after a prompt's `?p`.
fn grammar_misplaced(span: Span) -> String {
    crate::frontend::error::JadeError::GrammarRule {
        reason: "a grammar shapes how the model writes a reply, so it goes straight after a \
                 prompt's '?', as `?p |> G`, and nowhere else"
            .to_string(),
        span,
    }
    .to_string()
}

/// Purpose: This function builds `__infer.text(p)`, a prompt's text.
///
/// Inputs:
/// - `prompt`: the dereferenced expression.
/// - `span`: where.
///
/// Outputs: the call.
fn text_of(prompt: Expr, span: Span) -> Expr {
    infer_call("text", prompt, span)
}

/// Purpose: This function builds `__infer.<f>(arg)`.
fn infer_call(f: &str, arg: Expr, span: Span) -> Expr {
    node(
        ExprKind::Call {
            callee: Box::new(node(
                ExprKind::FieldAccess {
                    object: Box::new(node(ExprKind::Identifier("__infer".into()), span)),
                    field: f.into(),
                },
                span,
            )),
            args: vec![arg],
            kwargs: Vec::new(),
        },
        span,
    )
}

/// Purpose: This function builds `__infer.kit(p)`: how `?` opens the
/// prompt, which MIR writes from its type.
///
/// MIR never evaluates `p` here, it only reads the type the checker gave it,
/// so `p` is a second copy of the prompt that only has to type the same as
/// the first. Each dereference inside it, already rewritten, is hollowed out
/// to `reply("", 0)`: a call of the same prelude function with arguments of
/// the same types, so the same type. A whole copy would hold a whole copy of
/// each dereference inside it in turn, doubling with every `?` nested in a
/// prompt: `????????????????????p` built a tree of a million nodes and ran
/// the checker out of memory.
///
/// Inputs:
/// - `prompt`: the dereferenced expression, already rewritten.
/// - `span`: where.
///
/// Outputs: the call.
fn kit_of(prompt: &Expr, span: Span) -> Expr {
    let mut copy = prompt.clone();
    each_in_expr(&mut copy, &mut hollow_deref);
    infer_call("kit", copy, span)
}

/// Purpose: This function hollows out one rewritten dereference, a call of
/// a prelude entry point whose kit is `__infer.kit(p)`, by giving it an empty
/// text and kit 0. Anything else is left alone. See [`kit_of`].
fn hollow_deref(e: &mut Expr) {
    let ExprKind::Call { callee, args, kwargs } = &mut e.kind else { return };
    let ExprKind::Identifier(name) = &callee.kind else { return };
    let suffix = format!("${PRELUDE_ID}");
    if !name.strip_suffix(&suffix).is_some_and(|base| ENTRIES.contains(&base)) {
        return;
    }
    let is_kit = |k: &Expr| {
        matches!(&k.kind, ExprKind::Call { callee, .. }
            if matches!(&callee.kind, ExprKind::FieldAccess { field, .. } if field == "kit"))
    };
    let kit = args.get_mut(1).or(kwargs.iter_mut().find(|(k, _)| k == "kit").map(|(_, v)| v));
    let Some(kit) = kit.filter(|k| is_kit(k)) else { return };
    let span = kit.span;
    *kit = node(ExprKind::Integer(0), span);
    if let Some(text) = args.first_mut() {
        *text = node(ExprKind::Str(String::new()), text.span);
    }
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
        // Collected before the walk, and removed after it.
        Stmt::GrammarDecl { .. } => Ok(()),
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

/// Purpose: This function adds the names a pipe's stages call by a bare
/// identifier to `staged`.
fn note_stage_names(e: &mut Expr, staged: &mut std::collections::HashSet<String>) {
    let ExprKind::Pipe { stages, .. } = &e.kind else { return };
    for stage in stages {
        if let ExprKind::Identifier(n) = &stage.callee.kind {
            staged.insert(n.clone());
        }
    }
}

/// Purpose: This function calls `f` on every expression in a block, each
/// before the expressions inside it.
fn each_expr_mut(stmts: &mut [Stmt], f: &mut dyn FnMut(&mut Expr)) {
    for s in stmts {
        each_in_stmt(s, f);
    }
}

/// Purpose: This function calls `f` on every expression in one statement.
fn each_in_stmt(s: &mut Stmt, f: &mut dyn FnMut(&mut Expr)) {
    match s {
        Stmt::Let { value, .. }
        | Stmt::Assign { value, .. }
        | Stmt::Yield { value, .. }
        | Stmt::FieldAssign { value, .. }
        | Stmt::Raise { value, .. }
        | Stmt::Expr(value)
        | Stmt::PromptDecl { body: value, .. } => each_in_expr(value, f),
        Stmt::Return { value: Some(v), .. } => each_in_expr(v, f),
        Stmt::IndexAssign { index, value, .. } => {
            each_in_expr(index, f);
            each_in_expr(value, f);
        }
        Stmt::FnDef { params, body, .. } | Stmt::AsyncFnDef { params, body, .. } => {
            for (_, d) in params.iter_mut() {
                if let Some(d) = d {
                    each_in_expr(d, f);
                }
            }
            each_expr_mut(body, f);
        }
        Stmt::If { condition, then_body, else_body, .. } => {
            each_in_expr(condition, f);
            each_expr_mut(then_body, f);
            if let Some(b) = else_body {
                each_expr_mut(b, f);
            }
        }
        Stmt::While { condition: x, body, .. } | Stmt::For { iterable: x, body, .. } => {
            each_in_expr(x, f);
            each_expr_mut(body, f);
        }
        Stmt::ExtendBlock { methods, .. } => each_expr_mut(methods, f),
        Stmt::TryCatch { body, arms, .. } => {
            each_expr_mut(body, f);
            for CatchArm { body, .. } in arms {
                each_expr_mut(body, f);
            }
        }
        Stmt::StructDef { fields, .. } => {
            for fd in fields {
                if let StructFieldDef::Let { default, .. }
                | StructFieldDef::Prompt { default, .. } = fd
                {
                    each_in_expr(default, f);
                }
            }
        }
        _ => {}
    }
}

/// Purpose: This function calls `f` on an expression, then on every one
/// inside it.
fn each_in_expr(e: &mut Expr, f: &mut dyn FnMut(&mut Expr)) {
    f(e);
    match &mut e.kind {
        ExprKind::Is { value: x, .. }
        | ExprKind::UnaryOp { operand: x, .. }
        | ExprKind::FieldAccess { object: x, .. }
        | ExprKind::Await { expr: x }
        | ExprKind::PromptLiteral { body: x } => each_in_expr(x, f),
        ExprKind::Call { callee, args, kwargs } => {
            each_in_expr(callee, f);
            for a in args {
                each_in_expr(a, f);
            }
            for (_, v) in kwargs {
                each_in_expr(v, f);
            }
        }
        ExprKind::BinOp { left, right, .. } | ExprKind::Index { object: left, index: right } => {
            each_in_expr(left, f);
            each_in_expr(right, f);
        }
        ExprKind::RawPipe { value, stage } => {
            each_in_expr(value, f);
            each_in_expr(stage, f);
        }
        ExprKind::Sources { items } => {
            for x in items {
                each_in_expr(x, f);
            }
        }
        ExprKind::StructLiteral { base, fields, .. } => {
            if let Some(b) = base {
                each_in_expr(b, f);
            }
            for (_, v, _) in fields {
                each_in_expr(v, f);
            }
        }
        ExprKind::Array { elements } => {
            for x in elements {
                each_in_expr(x, f);
            }
        }
        ExprKind::FStr { parts } => {
            for p in parts {
                if let FStrPart::Expr(x) = p {
                    each_in_expr(x, f);
                }
            }
        }
        ExprKind::Dict { entries } => {
            for (k, v) in entries {
                each_in_expr(k, f);
                each_in_expr(v, f);
            }
        }
        ExprKind::PromptDeref { expr, .. } => each_in_expr(expr, f),
        ExprKind::Pipe { source, stages } => {
            each_in_expr(source, f);
            for st in stages {
                each_in_expr(&mut st.callee, f);
                for (_, v) in &mut st.kwargs {
                    each_in_expr(v, f);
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

/// The prelude's entry points, which a dereference becomes.
const ENTRIES: &[&str] = &[
    "reply",
    "reply_int",
    "reply_float",
    "reply_bool",
    "reply_char",
    "reply_pieces",
    "reply_stream",
    "reply_text",
];

/// Purpose: This function sends each dereference of a promptkit prompt to
/// the prelude's copy for the prompt's model, which the checker's types say,
/// and adds those copies, each calling `__infer@<model>` so the backend runs
/// it on that model. The program's own copy goes when nothing calls it.
///
/// Inputs:
/// - `stmts`: the checked program, which this changes.
/// - `types`: the checker's types, by node address, of every instance.
/// - `pinned`: the start each model's prompts share, from [`inject_routed`].
///
/// Outputs: whether anything changed, so the program is checked again, or a
/// message: a function that dereferences prompts for two models through one
/// parameter.
pub fn route(
    stmts: &mut Vec<Stmt>,
    types: &std::collections::HashMap<usize, Vec<crate::typechecker::infer::Ty>>,
    pinned: &std::collections::HashMap<String, String>,
) -> Result<bool, String> {
    use crate::typechecker::infer::Ty;
    let suffix = format!("${PRELUDE_ID}");
    let mut models: Vec<String> = Vec::new();
    let mut plain = false;
    let mut err = None;
    each_expr_mut(stmts, &mut |e| {
        let ExprKind::Call { callee, args, kwargs } = &mut e.kind else { return };
        let ExprKind::Identifier(name) = &mut callee.kind else { return };
        let Some(base) = name.strip_suffix(&suffix) else { return };
        if !ENTRIES.contains(&base) {
            return;
        }
        let kit = args.get(1).or(kwargs.iter().find(|(k, _)| k == "kit").map(|(_, v)| v));
        let prompt = match kit.map(|k| &k.kind) {
            Some(ExprKind::Call { args: a, .. }) => a.first(),
            _ => None,
        };
        // The prelude's calls among its own functions pass `kit` on; only a
        // dereference asks `__infer.kit(p)`.
        let Some(p) = prompt else { return };
        let mut seen: Vec<Option<String>> = Vec::new();
        {
            for t in types.get(&(p as *const Expr as usize)).into_iter().flatten() {
                let m = match t {
                    Ty::Prompt(Some(k)) => Some(k.model.clone()),
                    _ => None,
                };
                if !seen.contains(&m) {
                    seen.push(m);
                }
            }
        }
        match seen.as_slice() {
            [Some(m)] => {
                let i = match models.iter().position(|x| x == m) {
                    Some(i) => i,
                    None => {
                        models.push(m.clone());
                        models.len() - 1
                    }
                };
                *name = format!("{base}${}", copy_id(i));
            }
            [] | [None] => plain = true,
            _ => {
                err.get_or_insert(format!(
                    "[{}:{}] this dereference sends prompts for more than one model, through one \
                     function's parameter; a dereference goes to one model, so give each model's \
                     prompts a function of their own",
                    e.span.line, e.span.col
                ));
            }
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    if models.is_empty() {
        return Ok(false);
    }
    if models.len() as u32 >= MAX_MODELS {
        return Err(format!(
            "this program's prompts name {} models; a program runs at most {}",
            models.len(),
            MAX_MODELS - 1
        ));
    }
    // `promptkit.mask` reads the tags of the model at its pipe's head.
    let pk = crate::stdlib::by_name("promptkit").map(|l| l.id());
    each_expr_mut(stmts, &mut |e| {
        let ExprKind::Pipe { source, stages } = &mut e.kind else { return };
        let ExprKind::Call { callee, .. } = &source.kind else { return };
        let ExprKind::Identifier(name) = &callee.kind else { return };
        let Some(m) = models.iter().enumerate().find_map(|(i, m)| {
            let base = name.strip_suffix(&format!("${}", copy_id(i)))?;
            ENTRIES.contains(&base).then_some(m)
        }) else {
            return;
        };
        let Some(pk) = pk else { return };
        for st in stages.iter_mut() {
            let is_mask =
                matches!(&st.callee.kind, ExprKind::Identifier(n) if *n == format!("mask${pk}"));
            if is_mask && !st.kwargs.iter().any(|(k, _)| k == "model") {
                let span = st.span;
                let call = node(
                    ExprKind::Call {
                        callee: Box::new(node(ExprKind::Identifier(format!("model${pk}")), span)),
                        args: vec![node(ExprKind::Str(m.clone()), span)],
                        kwargs: Vec::new(),
                    },
                    span,
                );
                st.kwargs.push(("model".to_string(), call));
            }
        }
    });
    // The program's own copy, when no dereference is left for it.
    if !plain {
        stmts.retain(|s| !defines_prelude_name(s, &suffix));
    }
    let mut copies = Vec::new();
    for (i, m) in models.iter().enumerate() {
        let start = pinned.get(m).cloned().unwrap_or_else(|| "\"\"".to_string());
        let source = format!(
            "{}\n// The text {m}'s prompts start with, which src/infer/rewrite.rs\n// found; the prelude pins it in that model's KV cache.\nfn pinned_text() {{\n    return {start}\n}}\n",
            prelude_source()
        );
        let mut copy =
            crate::mir::imports::namespace_source(&source, "the inference prelude", copy_id(i))
                .map_err(|e| format!("internal compiler error in the inference prelude: {e}"))?;
        let pkg = format!("__infer@{m}");
        each_expr_mut(&mut copy, &mut |e| {
            if let ExprKind::FieldAccess { object, .. } = &mut e.kind
                && let ExprKind::Identifier(n) = &mut object.kind
                && n == "__infer"
            {
                *n = pkg.clone();
            }
        });
        copies.extend(copy);
    }
    copies.append(stmts);
    *stmts = crate::stdlib::dedupe(copies);
    Ok(true)
}

/// The most models a program's prompts may name, which the prelude's copies'
/// namespace ids leave room for.
const MAX_MODELS: u32 = 64;

/// Purpose: This function says whether a namespace id is the prelude's or one
/// of its copies'.
pub fn is_prelude_id(id: u32) -> bool {
    (PRELUDE_ID - MAX_MODELS..=PRELUDE_ID).contains(&id)
}

/// Purpose: This function gives the namespace id of the prelude's copy for
/// the `i`th model a program's prompts name.
fn copy_id(i: usize) -> u32 {
    PRELUDE_ID - 1 - i as u32
}

/// Purpose: This function says whether a statement defines one of the
/// program's own copy of the prelude's names.
fn defines_prelude_name(s: &Stmt, suffix: &str) -> bool {
    match s {
        Stmt::FnDef { name, .. }
        | Stmt::AsyncFnDef { name, .. }
        | Stmt::Let { name, .. }
        | Stmt::PromptDecl { name, .. } => name.ends_with(suffix),
        Stmt::StructDef { name, .. } => name.ends_with(suffix),
        _ => false,
    }
}

#[cfg(test)]
mod pinned_tests {
    use super::*;

    /// Purpose: This function gives the text the rewrite would pin for a
    /// program.
    fn pinned_for(src: &str) -> String {
        pinned_of(src, None)
    }

    /// Purpose: This function gives the text the rewrite would pin for one
    /// model's prompts.
    fn pinned_of(src: &str, model: Option<&str>) -> String {
        let tokens = crate::frontend::lexer::tokenize(src).unwrap();
        let program = crate::frontend::parser::parse(tokens).unwrap();
        // The per-file pass would refuse `pk_` names it cannot see, and no
        // test program here has a pipe for it to flatten.
        let mut stmts = if src.contains("pk_") {
            program.stmts
        } else {
            crate::typechecker::resolve::resolve(program).unwrap().stmts
        };
        rename_promptkit(&mut stmts);
        note_model_vars(&stmts);
        let mut found = Seen::for_program(&stmts);
        for s in &mut stmts {
            stmt(s, &mut found).unwrap();
        }
        assert!(found.any, "the program dereferences a prompt");
        found
            .pinned_for(model)
            .iter()
            .map(|s| match s {
                Seg::Lit(t) => t.clone(),
                Seg::Data(k) => format!("<{k}>"),
            })
            .collect()
    }

    /// Purpose: This function names `pk_user` and `pk_system_prompt` calls as
    /// the import pass names promptkit's, so a test needs no imports.
    fn rename_promptkit(stmts: &mut [Stmt]) {
        let id = crate::stdlib::by_name("promptkit").unwrap().id();
        fn walk(e: &mut Expr, id: u32) {
            match &mut e.kind {
                ExprKind::Call { callee, args, .. } => {
                    if let ExprKind::Identifier(n) = &mut callee.kind
                        && let Some(f) = n.strip_prefix("pk_")
                    {
                        *n = format!("{f}${id}");
                    }
                    for a in args {
                        walk(a, id);
                    }
                }
                ExprKind::BinOp { left, right, .. } => {
                    walk(left, id);
                    walk(right, id);
                }
                ExprKind::PromptDeref { expr, .. } => walk(expr, id),
                _ => {}
            }
        }
        for s in stmts {
            match s {
                Stmt::PromptDecl { body, .. } => walk(body, id),
                Stmt::Expr(e) => walk(e, id),
                Stmt::Let { value, .. } => walk(value, id),
                _ => {}
            }
        }
    }

    #[test]
    fn a_promptkit_system_prompt_is_pinned_as_the_model_reads_it() {
        let src = "let q = pk_model(\"qwen\")\n\
                   prompt rules = pk_system_prompt(\"Be brief.\", model = q)\n\
                   prompt ask = pk_user(\"Explain PCIe.\", model = q)\n\
                   prompt other = pk_user(\"Explain NVMe.\", model = q)\n\
                   prompt plain = \"Plain \"\n\
                   print(?(rules + ask))\nprint(?(rules + other))\nprint(?plain)\n";
        assert_eq!(pinned_of(src, Some("qwen")), "<3><5>Be brief.<6><7>Explain ");
        // The program's own model pins its own prompts' start.
        assert_eq!(pinned_of(src, None), "Plain ");
        // A prompt with no system turn starts with the template's default one.
        let src = "let q = pk_model(\"qwen\")\nprompt ask = pk_user(\"Explain PCIe.\", model = q)\n\
                   print(?ask)\n";
        assert_eq!(pinned_of(src, Some("qwen")), "<3><4><7>Explain PCIe.<8>");
    }

    #[test]
    fn a_pinned_start_is_written_as_jade() {
        let segs = vec![Seg::Data(3), Seg::Lit("a \"b\"".into()), Seg::Data(6)];
        assert_eq!(jade_text(&segs), "\"\" + __infer.data(3) + \"a \\\"b\\\"\" + __infer.data(6)");
        assert_eq!(jade_text(&[]), "\"\"");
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
