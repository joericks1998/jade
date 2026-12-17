//! Lowering a pipe, `source |> f |> g(n = 2)`, into one loop nest in the
//! function that writes it (`design/v2-pipe-fns-and-processes.md`).
//!
//! Every stage is a `pipe fn` that reads the stream coming in with one `for`
//! loop at the top of its body. The chain compiles by inlining: the last
//! stage's body is lowered first, and where it reaches `for x in src`, the
//! stage before it is lowered in that place, down to the source. A `yield` in
//! a stage then lowers as the next stage's loop body run on the value, with
//! that stage's variable bound to it. No threads, closures or buffers sit
//! between stages, and each value goes through every stage before the source
//! makes the next.
//!
//! Each stage keeps its own variables, loops and `try` blocks: lowering
//! switches the function's state between stages (`Cx`), so a `try` in the
//! source does not catch a raise in a later stage, and a `break` or `return` in
//! a stage ends that stage's input. A stage's variables keep their values from
//! one piece to the next, which is how a stage holds state.
//!
//! The source is a call to a source `pipe fn`, whose body is inlined the same
//! way (a prompt's reply arrives this way: `src/infer/rewrite.rs` makes `?p |>
//! f` a pipe over the prelude's `reply_pieces`); a stream already held, walked
//! in order; or any other value, one piece. What the last stage yields is
//! collected into a stream, printed by a `print` sink, or dropped when the
//! pipe is a statement.

use std::collections::HashMap;

use super::{Fx, addr, internal, is_heap};
use crate::frontend::ast::{self, Expr, ExprKind, PipeStage};
use crate::frontend::error::{JadeError, Span};
use crate::mir::*;
use crate::typechecker::infer::{InstKey, Target, display_type_name};

type Result<T> = std::result::Result<T, JadeError>;

/// Purpose: This struct holds the lowering state that belongs to one body:
/// the function's own, or one stage's. Switching stages swaps it with the
/// state `Fx` holds.
pub(super) struct Cx<'l> {
    pub key: InstKey,
    pub types: &'l HashMap<usize, Ty>,
    pub targets: &'l HashMap<usize, Target>,
    pub slots: &'l HashMap<usize, Ty>,
    pub scopes: Vec<HashMap<String, Local>>,
    pub loops: Vec<(BlockId, BlockId, usize)>,
    pub handlers: Vec<BlockId>,
    pub is_main: bool,
    pub stream: Option<(Local, Ty)>,
}

/// Purpose: This enum holds what one link of a chain is.
enum Link<'a> {
    /// A `pipe fn`, a source or a stage, whose body is inlined.
    Body { body: &'a [ast::Stmt], src: Option<&'a str> },
    /// A stream already held, walked in order.
    Held { arr: Local, elem: Ty },
    /// Any other value: one piece.
    One { v: Local, ty: Ty },
    /// A handle: the running output of an `async pipe fn`, read from its
    /// channel as the producer fills it.
    Chan { ch: Local, elem: Ty },
    /// The end of a chain whose value is a stream: what arrives is collected.
    Collect { out: Local, elem: Ty },
    /// The `print` sink: each piece written to `fd` as it arrives, and `end`
    /// once after the last.
    Print { fd: Operand, end: Operand },
    /// The end of a pipe written as a statement: what arrives is dropped.
    Discard,
    /// A tap, `|> ?x`: each piece's text appended to a str variable or
    /// written to a file, then passed on.
    Tap { to: TapTo, span: Span },
}

/// Purpose: This enum holds where a tap writes.
enum TapTo {
    /// A `str` variable, appended to.
    Var(Place),
    /// A `File`'s descriptor.
    Fd(Operand),
}

/// Purpose: This struct holds one link's lowering state while its chain is
/// lowered.
struct LinkState<'a, 'l> {
    what: Link<'a>,
    /// The link's own state while another link's is in `Fx`; `None` for the
    /// link whose state is in `Fx`, and for the consumers, which have none.
    cx: Option<Cx<'l>>,
    /// Where the link's stream ends, a `return` in it included: just past the
    /// next link's loop over it.
    end: BlockId,
    /// For a stage whose loop over the stream lowering has reached: the loop
    /// statement, its variable, body, and the block past it.
    reading: Option<(&'a ast::Stmt, &'a str, &'a [ast::Stmt], BlockId)>,
}

/// Purpose: This struct holds one pipe being lowered: its links, source first,
/// and which link's state is in `Fx`, `None` for the function's own.
pub(super) struct Run<'a, 'l> {
    links: Vec<LinkState<'a, 'l>>,
    /// The function's own state while a link's is in `Fx`.
    base: Option<Cx<'l>>,
    cur: Option<usize>,
}

impl<'a, 'l> Fx<'a, 'l> {
    /// Purpose: This function swaps the state of one body with what `Fx` holds.
    fn swap_cx(&mut self, cx: &mut Cx<'l>) {
        std::mem::swap(&mut self.key, &mut cx.key);
        std::mem::swap(&mut self.types, &mut cx.types);
        std::mem::swap(&mut self.targets, &mut cx.targets);
        std::mem::swap(&mut self.slots, &mut cx.slots);
        std::mem::swap(&mut self.scopes, &mut cx.scopes);
        std::mem::swap(&mut self.loops, &mut cx.loops);
        std::mem::swap(&mut self.handlers, &mut cx.handlers);
        std::mem::swap(&mut self.is_main, &mut cx.is_main);
        std::mem::swap(&mut self.stream, &mut cx.stream);
    }

    /// Purpose: This function makes the state `Fx` holds into a value.
    fn empty_cx(&self) -> Cx<'l> {
        Cx {
            key: self.key.clone(),
            types: self.types,
            targets: self.targets,
            slots: self.slots,
            scopes: Vec::new(),
            loops: Vec::new(),
            handlers: Vec::new(),
            is_main: false,
            stream: None,
        }
    }

    /// Purpose: This function puts a link's state, or the function's own for
    /// `None`, into `Fx`, keeping what was there with its owner.
    fn enter(&mut self, to: Option<usize>) {
        let mut run = self.runs.pop().expect("a pipe being lowered");
        if run.cur != to {
            let mut held = self.empty_cx();
            self.swap_cx(&mut held);
            match run.cur {
                Some(i) => run.links[i].cx = Some(held),
                None => run.base = Some(held),
            }
            let mut next = match to {
                Some(i) => run.links[i].cx.take().expect("a link's state"),
                None => run.base.take().expect("the function's state"),
            };
            self.swap_cx(&mut next);
            run.cur = to;
        }
        self.runs.push(run);
    }

    /// Purpose: This function gives the link whose body is being lowered, in
    /// the innermost pipe that has one in `Fx`.
    ///
    /// Outputs: the pipe's place in `runs` and the link, or `None` when the
    /// function's own body is being lowered.
    pub(super) fn current_link(&self) -> Option<(usize, usize)> {
        let r = self.runs.len().checked_sub(1)?;
        self.runs[r].cur.map(|i| (r, i))
    }

    /// Purpose: This function lowers a pipe.
    ///
    /// Inputs:
    /// - `e`: the pipe node.
    /// - `et`: its type: a stream of what the last stage yields, or `nil`.
    /// - `source`, `stages`: its parts.
    /// - `discard`: true for a pipe written as a statement, whose value nothing
    ///   reads.
    ///
    /// Outputs: the pipe's value and type.
    pub(super) fn pipe(
        &mut self,
        e: &'a Expr,
        et: &Ty,
        source: &'a Expr,
        stages: &'a [PipeStage],
        discard: bool,
    ) -> Result<(Operand, Ty)> {
        let span = e.span;
        // A `let` that deferred a pipe: its chain goes in front of this one's.
        let mut links: Vec<LinkState<'a, 'l>> = Vec::new();
        let mut cxs: Vec<Option<Cx<'l>>> = Vec::new();
        let (src, front) = self.deferred_chain(source);
        let all: Vec<&'a PipeStage> = front.iter().copied().chain(stages.iter()).collect();

        // The source, worked out in the function's own state.
        self.source_link(src, span, &mut links, &mut cxs)?;
        // Each stage's own arguments, worked out once, before the first piece.
        let mut sink_print = None;
        for (i, st) in all.iter().enumerate() {
            let last = i + 1 == all.len();
            if st.tap {
                let to = self.tap_target(&st.callee, st.span)?;
                links.push(LinkState {
                    what: Link::Tap { to, span: st.span },
                    cx: None,
                    end: BlockId(0),
                    reading: None,
                });
                cxs.push(None);
                continue;
            }
            match self.targets.get(&addr(&st.callee)).cloned() {
                Some(Target::Builtin(b)) if b == "print" && last => {
                    sink_print = Some(self.print_args(&st.kwargs, st.span)?);
                }
                Some(Target::Instance(k)) => {
                    let (link, cx) = self.stage_link(&k, st)?;
                    links.push(link);
                    cxs.push(Some(cx));
                }
                _ => return Err(internal("a pipe stage the checker did not resolve", st.span)),
            }
        }
        // What the last stage yields goes to a consumer.
        let elem = match et {
            Ty::Array(el) => Some((**el).clone()),
            _ => None,
        };
        let consumer = match (sink_print, &elem) {
            (Some((fd, end)), _) => Some(Link::Print { fd, end }),
            (None, Some(el)) if !discard => {
                let out = self.new_local(et.clone(), None);
                self.emit(Stmt::Assign(Place::Local(out), Rvalue::Array(el.clone(), Vec::new())));
                Some(Link::Collect { out, elem: el.clone() })
            }
            (None, Some(_)) => Some(Link::Discard),
            (None, None) => None,
        };
        let pipe_end = self.new_block();
        let n = links.len();
        for (i, link) in links.iter_mut().enumerate() {
            link.cx = cxs[i].take();
            if i + 1 == n && consumer.is_none() {
                link.end = pipe_end;
            }
        }
        let has_consumer = consumer.is_some();
        if let Some(c) = consumer {
            links.push(LinkState { what: c, cx: None, end: pipe_end, reading: None });
        }
        for st in &all {
            if let Some(Target::Instance(k)) = self.targets.get(&addr(&st.callee)) {
                self.inlining_check(k, st.span)?;
            }
        }
        let handlers = self.handlers.clone();
        for l in links.iter_mut() {
            if let Some(cx) = l.cx.as_mut() {
                cx.handlers = handlers.clone();
            }
        }

        let first = self.locals.len();
        self.runs.push(Run { links, base: None, cur: None });
        let r = if has_consumer {
            // The consumer reads the last link to its end.
            let last = n - 1;
            self.runs.last_mut().expect("run").links[last].end = pipe_end;
            self.produce(last, n)
        } else {
            // The last stage is a sink: its body is the outermost.
            self.lower_link_body(n - 1)
        };
        let run = self.runs.pop().expect("run");
        if let Some(cx) = run.base {
            // Lowering failed inside a link; put the function's state back so
            // the error reads cleanly.
            let mut cx = cx;
            self.swap_cx(&mut cx);
        }
        r?;
        self.terminate(Term::Goto(pipe_end));
        self.switch_to(pipe_end);
        self.drop_locals_from(first);
        // A handle read straight into the consumer is let go here.
        if has_consumer && let Link::Chan { ch, .. } = &run.links[n - 1].what {
            let ch = *ch;
            self.emit(Stmt::Eval(Rvalue::Op(
                Op::ChanDetach,
                vec![Operand::Copy(Place::Local(ch))],
            )));
        }
        match run.links.into_iter().last().map(|l| l.what) {
            Some(Link::Print { fd, end }) => {
                self.emit(Stmt::Eval(Rvalue::Op(Op::PrintTo, vec![fd, end])));
                Ok((nil(), Ty::Nil))
            }
            Some(Link::Collect { out, .. }) => {
                self.temps.push(out);
                self.fresh.insert(out);
                Ok((Operand::Copy(Place::Local(out)), et.clone()))
            }
            _ => Ok((nil(), et.clone())),
        }
    }

    /// Purpose: This function finds a deferred pipe a source names: `?s |> f`
    /// where `let s = numbers() |> double` deferred it in this function.
    ///
    /// Outputs: the expression the chain starts from, and the deferred pipe's
    /// stages to put in front of this pipe's.
    fn deferred_chain(&self, source: &'a Expr) -> (&'a Expr, Vec<&'a PipeStage>) {
        let mut src = source;
        let mut front: Vec<&'a PipeStage> = Vec::new();
        loop {
            let ExprKind::Identifier(n) = &src.kind else { break };
            let Some(d) = self.deferred.get(n.as_str()).copied() else { break };
            match &d.kind {
                ExprKind::Pipe { source, stages } => {
                    let mut f: Vec<&'a PipeStage> = stages.iter().collect();
                    f.extend(front);
                    front = f;
                    src = source;
                }
                _ => {
                    src = d;
                    break;
                }
            }
        }
        (src, front)
    }

    /// Purpose: This function sets up a chain's source: a call to a source
    /// `pipe fn` with its arguments worked out, a held stream, or one value.
    fn source_link(
        &mut self,
        source: &'a Expr,
        span: Span,
        links: &mut Vec<LinkState<'a, 'l>>,
        cxs: &mut Vec<Option<Cx<'l>>>,
    ) -> Result<()> {
        if let ExprKind::Call { callee, args, kwargs } = &source.kind
            && let Some(Target::Instance(k)) = self.targets.get(&addr(source)).cloned()
            && let Some(def) = self.l.def_of(&k.func)
            && !def.is_async
            && super::ops::body_yields(def.body)
        {
            self.inlining_check(&k, span)?;
            let (kwargs, _) = ast::split_marker(kwargs);
            let vals = self.instance_vals(&k, def, callee, args, kwargs, span)?;
            let argv = self.instance_args(&k, def, vals, span)?;
            let (_, ptys, _) = self.l.sig(&k, span)?;
            let mut scope = HashMap::new();
            for (((p, _), v), t) in def.params.iter().zip(argv).zip(ptys) {
                let l = self.new_local(t.clone(), Some(p.clone()));
                let v = self.consume(v);
                self.emit(Stmt::Assign(Place::Local(l), Rvalue::Use(v)));
                scope.insert(p.clone(), l);
            }
            let cx = self.link_cx(&k, scope);
            links.push(LinkState {
                what: Link::Body { body: def.body, src: None },
                cx: None,
                end: BlockId(0),
                reading: None,
            });
            cxs.push(Some(cx));
            return Ok(());
        }
        let (v, t) = self.expr(source)?;
        let held = self.new_local(t.clone(), None);
        let v = self.consume(v);
        self.emit(Stmt::Assign(Place::Local(held), Rvalue::Use(v)));
        let streamed = self.l.streams.contains(&(self.key.clone(), addr(source)));
        let what = match (&t, streamed) {
            (Ty::Handle(el), _) => {
                // One consumer at a time: a second raises `PipeBusy`.
                self.emit(Stmt::Eval(Rvalue::Op(
                    Op::ChanAttach,
                    vec![Operand::Copy(Place::Local(held))],
                )));
                Link::Chan { ch: held, elem: (**el).clone() }
            }
            (Ty::Array(el), true) => Link::Held { arr: held, elem: (**el).clone() },
            _ => Link::One { v: held, ty: t },
        };
        links.push(LinkState { what, cx: None, end: BlockId(0), reading: None });
        cxs.push(None);
        Ok(())
    }

    /// Purpose: This function sets up a stage: its own arguments worked out in
    /// the function's state, bound to its parameters in a state of its own.
    fn stage_link(
        &mut self,
        k: &InstKey,
        st: &'a PipeStage,
    ) -> Result<(LinkState<'a, 'l>, Cx<'l>)> {
        let def = self
            .l
            .def_of(&k.func)
            .ok_or_else(|| internal("a pipe stage with no definition", st.span))?;
        let (_, ptys, _) = self.l.sig(k, st.span)?;
        let mut scope = HashMap::new();
        for (i, ((p, d), pt)) in def.params.iter().zip(&ptys).enumerate().skip(1) {
            let given = st.kwargs.iter().find(|(kw, _)| kw == p).map(|(_, v)| v);
            let (o, t) = match (given, d) {
                (Some(v), _) => self.expr(v)?,
                (None, Some(d)) => self.default_arg(d)?,
                (None, None) => {
                    return Err(internal(format!("stage parameter {i} missing"), st.span));
                }
            };
            let o = self.coerce(o, &t, pt, st.span)?;
            let l = self.new_local(pt.clone(), Some(p.clone()));
            let o = self.consume(o);
            self.emit(Stmt::Assign(Place::Local(l), Rvalue::Use(o)));
            scope.insert(p.clone(), l);
        }
        let src = def.params.first().map(|(p, _)| p.as_str());
        let cx = self.link_cx(k, scope);
        Ok((
            LinkState {
                what: Link::Body { body: def.body, src },
                cx: None,
                end: BlockId(0),
                reading: None,
            },
            cx,
        ))
    }

    /// Purpose: This function makes the state a link's body is lowered in:
    /// its instance's answers and its parameters.
    fn link_cx(&self, k: &InstKey, scope: HashMap<String, Local>) -> Cx<'l> {
        static EMPTY: std::sync::OnceLock<HashMap<usize, Ty>> = std::sync::OnceLock::new();
        static EMPTY_T: std::sync::OnceLock<HashMap<usize, Target>> = std::sync::OnceLock::new();
        let empty = EMPTY.get_or_init(HashMap::new);
        let empty_t = EMPTY_T.get_or_init(HashMap::new);
        Cx {
            key: k.clone(),
            types: self.l.exprs.get(k).unwrap_or(empty),
            targets: self.l.targets.get(k).unwrap_or(empty_t),
            slots: self.l.slots.get(k).unwrap_or(empty),
            scopes: vec![scope],
            loops: Vec::new(),
            handlers: Vec::new(),
            is_main: false,
            stream: None,
        }
    }

    /// Purpose: This function refuses a pipe fn that pipes itself, which would
    /// inline without end.
    fn inlining_check(&self, k: &InstKey, span: Span) -> Result<()> {
        let mut keys = vec![&self.key];
        for run in &self.runs {
            if let Some(b) = &run.base {
                keys.push(&b.key);
            }
            for l in &run.links {
                if let Some(cx) = &l.cx {
                    keys.push(&cx.key);
                }
            }
        }
        if keys.iter().any(|x| x.func == k.func) {
            return Err(JadeError::FnKindRule {
                reason: format!(
                    "{} pipes itself; a pipe compiles into one loop, so a pipe fn cannot be a \
                     stage of its own pipe",
                    label(k)
                ),
                span,
            });
        }
        Ok(())
    }

    /// Purpose: This function works out a `print` sink's `to` and `end`.
    fn print_args(
        &mut self,
        kwargs: &'a [(String, Expr)],
        span: Span,
    ) -> Result<(Operand, Operand)> {
        let mut fd = Operand::Const(Const::Int(1));
        let mut end = Operand::Const(Const::Str("\n".to_string()));
        for (k, v) in kwargs {
            match k.as_str() {
                "end" => {
                    let (o, t) = self.expr(v)?;
                    let o = self.coerce(o, &t, &Ty::Str, span)?;
                    let l = self.new_local(Ty::Str, None);
                    let o = self.consume(o);
                    self.emit(Stmt::Assign(Place::Local(l), Rvalue::Use(o)));
                    end = Operand::Copy(Place::Local(l));
                }
                "to" => {
                    let (o, t) = self.expr(v)?;
                    fd = self.file_fd(o, &t, span)?;
                }
                _ => {
                    self.expr(v)?;
                }
            }
        }
        Ok((fd, end))
    }

    /// Purpose: This function lowers the body of the link whose stream nothing
    /// reads with a loop: a sink at the end of a chain.
    fn lower_link_body(&mut self, i: usize) -> Result<()> {
        let body = match &self.runs.last().expect("run").links[i].what {
            Link::Body { body, .. } => *body,
            _ => return Err(internal("a sink that is not a pipe fn", self.span)),
        };
        let end = self.runs.last().expect("run").links[i].end;
        let outer = self.current_link();
        self.enter(Some(i));
        let r = self.lower_stmts(body);
        self.terminate(Term::Goto(end));
        self.enter(outer.map(|(_, j)| j));
        r
    }

    /// Purpose: This function lowers statements one by one.
    fn lower_stmts(&mut self, body: &'a [ast::Stmt]) -> Result<()> {
        for s in body {
            self.stmt(s)?;
        }
        Ok(())
    }

    /// Purpose: This function lowers link `i` producing into link `to`, which
    /// is reading it: a body inlined, a held stream walked, one value given.
    /// Control leaves to link `i`'s end.
    fn produce(&mut self, i: usize, to: usize) -> Result<()> {
        let _ = to;
        let run = self.runs.last().expect("run");
        let end = run.links[i].end;
        match &run.links[i].what {
            Link::Body { .. } => {
                let outer = self.current_link().map(|(_, j)| j);
                let body = match &self.runs.last().expect("run").links[i].what {
                    Link::Body { body, .. } => *body,
                    _ => unreachable!(),
                };
                self.enter(Some(i));
                let r = self.lower_stmts(body);
                self.terminate(Term::Goto(end));
                self.enter(outer);
                r
            }
            Link::Held { arr, elem } => {
                let (arr, elem) = (*arr, elem.clone());
                self.walk_held(i, arr, &elem)?;
                self.terminate(Term::Goto(end));
                Ok(())
            }
            Link::One { v, ty } => {
                let (v, ty) = (*v, ty.clone());
                self.deliver(i, Operand::Copy(Place::Local(v)), &ty, self.span)?;
                self.terminate(Term::Goto(end));
                Ok(())
            }
            Link::Chan { ch, elem } => {
                let (ch, elem) = (*ch, elem.clone());
                self.walk_chan(i, ch, &elem)?;
                self.terminate(Term::Goto(end));
                Ok(())
            }
            // A tap makes nothing itself: the link before it produces, and
            // each value passes through it.
            Link::Tap { .. } => {
                let r = self.runs.len() - 1;
                self.runs[r].links[i - 1].end = end;
                self.produce(i - 1, i)
            }
            _ => Err(internal("a consumer asked to produce", self.span)),
        }
    }

    /// Purpose: This function walks a held stream, giving each value to the
    /// link after it.
    fn walk_held(&mut self, i: usize, arr: Local, elem: &Ty) -> Result<()> {
        let idx = self.new_local(Ty::Int, None);
        self.emit(Stmt::Assign(Place::Local(idx), Rvalue::Use(Operand::Const(Const::Int(0)))));
        let len = self.new_local(Ty::Int, None);
        self.emit(Stmt::Assign(
            Place::Local(len),
            Rvalue::Op(Op::ArrayLen, vec![Operand::Copy(Place::Local(arr))]),
        ));
        let head = self.new_block();
        let each = self.new_block();
        let exit = self.new_block();
        self.terminate(Term::Goto(head));
        self.switch_to(head);
        let more = self.new_local(Ty::Bool, None);
        self.emit(Stmt::Assign(
            Place::Local(more),
            Rvalue::Bin(
                BinOp::Cmp(CmpOp::Lt, Ty::Int),
                Operand::Copy(Place::Local(idx)),
                Operand::Copy(Place::Local(len)),
            ),
        ));
        self.terminate(Term::If(Operand::Copy(Place::Local(more)), each, exit));
        self.switch_to(each);
        let mark = self.temps.len();
        let v = self.assign_temp(
            elem.clone(),
            Rvalue::Op(
                Op::ArrayGet(elem.clone()),
                vec![Operand::Copy(Place::Local(arr)), Operand::Copy(Place::Local(idx))],
            ),
        );
        self.emit(Stmt::Assign(
            Place::Local(idx),
            Rvalue::Bin(
                BinOp::Arith(ArithOp::Add, NumTy::Int),
                Operand::Copy(Place::Local(idx)),
                Operand::Const(Const::Int(1)),
            ),
        ));
        self.deliver(i, v, elem, self.span)?;
        self.drop_temps(mark);
        self.terminate(Term::Goto(head));
        self.switch_to(exit);
        Ok(())
    }

    /// Purpose: This function reads a handle's channel to its end, giving each
    /// value to the link after it, then raises what the producer raised.
    fn walk_chan(&mut self, i: usize, ch: Local, elem: &Ty) -> Result<()> {
        let chan = || Operand::Copy(Place::Local(ch));
        let (head, each, exit) = (self.new_block(), self.new_block(), self.new_block());
        self.terminate(Term::Goto(head));
        self.switch_to(head);
        let more = self.assign_temp(Ty::Bool, Rvalue::Op(Op::ChanNext, vec![chan()]));
        self.terminate(Term::If(more, each, exit));
        self.switch_to(each);
        let mark = self.temps.len();
        let v =
            self.assign_temp(elem.clone(), Rvalue::Op(Op::ChanTake(elem.clone()), vec![chan()]));
        self.deliver(i, v, elem, self.span)?;
        self.drop_temps(mark);
        self.terminate(Term::Goto(head));
        self.switch_to(exit);
        self.emit(Stmt::Eval(Rvalue::Op(Op::ChanDetach, vec![chan()])));
        self.emit(Stmt::Eval(Rvalue::Op(Op::ChanFinish, vec![chan()])));
        Ok(())
    }

    /// Purpose: This function lets go of a handle where the stream it heads
    /// ends, however it ended: a `break` or `return` downstream included.
    fn release_link(&mut self, r: usize, i: usize) {
        let mut i = i;
        while i > 0 && matches!(self.runs[r].links[i].what, Link::Tap { .. }) {
            i -= 1;
        }
        if let Link::Chan { ch, .. } = &self.runs[r].links[i].what {
            let ch = *ch;
            self.emit(Stmt::Eval(Rvalue::Op(
                Op::ChanDetach,
                vec![Operand::Copy(Place::Local(ch))],
            )));
        }
    }

    /// Purpose: This function drops the locals made since there were `first`: those of the
    /// stages a stream came through, which a `break` or `return` downstream left in the
    /// middle of their loops. Those already dropped hold nothing.
    fn drop_locals_from(&mut self, first: usize) {
        for k in first..self.locals.len() {
            if is_heap(&self.locals[k].ty) {
                self.emit(Stmt::Drop(Place::Local(Local(k as u32))));
            }
        }
    }

    /// Purpose: This function lowers a `yield` inside a link: the value goes
    /// on to the next link.
    pub(super) fn yield_in_link(&mut self, value: &'a Expr, span: Span) -> Result<()> {
        let (_, i) = self.current_link().ok_or_else(|| internal("yield outside a link", span))?;
        let (v, t) = self.expr(value)?;
        self.deliver(i, v, &t, span)
    }

    /// Purpose: This function lowers a `return` inside a link: its stream
    /// ends.
    pub(super) fn return_in_link(&mut self) {
        let Some((r, i)) = self.current_link() else { return };
        let end = self.runs[r].links[i].end;
        self.terminate(Term::Goto(end));
    }

    /// Purpose: This function says whether a `for` loop is the current stage's
    /// loop over the stream coming in.
    pub(super) fn reads_stream(&self, iterable: &Expr) -> bool {
        let Some((r, i)) = self.current_link() else { return false };
        match (&self.runs[r].links[i].what, &iterable.kind) {
            (Link::Body { src: Some(s), .. }, ExprKind::Identifier(n)) => s == n,
            _ => false,
        }
    }

    /// Purpose: This function lowers the current stage's loop over the stream
    /// coming in: the link before it runs here, and each value it yields runs
    /// the loop's body.
    pub(super) fn read_stream(
        &mut self,
        s: &'a ast::Stmt,
        var: &'a str,
        body: &'a [ast::Stmt],
    ) -> Result<()> {
        let (r, i) = self.current_link().ok_or_else(|| internal("a stage loop", self.span))?;
        let after = self.new_block();
        self.runs[r].links[i].reading = Some((s, var, body, after));
        self.runs[r].links[i - 1].end = after;
        let first = self.locals.len();
        self.produce(i - 1, i)?;
        self.switch_to(after);
        self.drop_locals_from(first);
        self.release_link(r, i - 1);
        Ok(())
    }

    /// Purpose: This function gives a value from link `i` to the link after
    /// it: a stage runs its loop body on it, a consumer collects, prints or
    /// drops it.
    fn deliver(&mut self, i: usize, v: Operand, t: &Ty, span: Span) -> Result<()> {
        let r = self.runs.len() - 1;
        let j = i + 1;
        let back = self.current_link().map(|(_, k)| k);
        match &self.runs[r].links[j].what {
            Link::Collect { out, elem } => {
                let (out, elem) = (*out, elem.clone());
                let v = self.coerce(v, t, &elem, span)?;
                let v = self.consume(v);
                self.emit(Stmt::Eval(Rvalue::Op(
                    Op::ArrayPush(elem),
                    vec![Operand::Copy(Place::Local(out)), v],
                )));
                Ok(())
            }
            Link::Print { fd, .. } => {
                let fd = fd.clone();
                let text = self.text_of(v, t);
                self.emit(Stmt::Eval(Rvalue::Op(Op::PrintTo, vec![fd, text])));
                Ok(())
            }
            Link::Discard => Ok(()),
            Link::Tap { to, span: tspan } => {
                let tspan = *tspan;
                let outer = std::mem::replace(&mut self.span, tspan);
                let to = match to {
                    TapTo::Var(p) => TapTo::Var(p.clone()),
                    TapTo::Fd(o) => TapTo::Fd(o.clone()),
                };
                let text = self.text_of(v.clone(), t);
                match to {
                    TapTo::Fd(fd) => {
                        self.emit(Stmt::Eval(Rvalue::Op(Op::PrintTo, vec![fd, text])));
                    }
                    TapTo::Var(place) => {
                        let joined = self.assign_temp(
                            Ty::Str,
                            Rvalue::Bin(BinOp::Concat, Operand::Copy(place.clone()), text),
                        );
                        self.store(place, &Ty::Str, joined, &Ty::Str, tspan)?;
                    }
                }
                self.span = outer;
                self.deliver(j, v, t, span)
            }
            Link::Body { .. } => {
                let Some((s, var, body, after)) = self.runs[r].links[j].reading else {
                    return Err(internal("a stage given a value outside its loop", span));
                };
                // The value is kept in a local, so it outlives the switch.
                let held = self.new_local(t.clone(), None);
                let v = self.consume(v);
                self.emit(Stmt::Assign(Place::Local(held), Rvalue::Use(v)));
                let cont = self.new_block();
                self.enter(Some(j));
                self.scopes.push(HashMap::new());
                let (vp, vty) = self.declare(var, addr(s) + 1, span)?;
                self.store(vp, &vty, Operand::Copy(Place::Local(held)), t, span)?;
                self.loops.push((cont, after, self.scopes.len()));
                let res = self.lower_stmts(body);
                self.loops.pop();
                let scope = self.scopes.pop().expect("scope");
                if res.is_ok() {
                    let mut ls: Vec<Local> = scope.into_values().collect();
                    ls.sort_by_key(|l| l.0);
                    for l in ls {
                        if is_heap(&self.locals[l.0 as usize].ty) {
                            self.emit(Stmt::Drop(Place::Local(l)));
                        }
                    }
                }
                self.terminate(Term::Goto(cont));
                self.enter(back);
                res?;
                self.switch_to(cont);
                Ok(())
            }
            _ => Err(internal("a value given to a source", span)),
        }
    }

    /// Purpose: This function finds where a tap writes: a `str` variable's
    /// place, or a `File`'s descriptor, worked out before the first piece.
    fn tap_target(&mut self, target: &'a Expr, span: Span) -> Result<TapTo> {
        let t = self.ty(target)?;
        if let (ExprKind::Identifier(n), Ty::Str) = (&target.kind, &t) {
            let (place, _) = match self.lookup(n) {
                Some(p) => p,
                None => {
                    let (g, gt) = self
                        .l
                        .globals
                        .get(n)
                        .cloned()
                        .ok_or_else(|| internal("a tap on an unknown variable", span))?;
                    (Place::Global(g), gt)
                }
            };
            return Ok(TapTo::Var(place));
        }
        let (o, ot) = self.expr(target)?;
        Ok(TapTo::Fd(self.file_fd(o, &ot, span)?))
    }

    /// Purpose: This function reads the descriptor a `File` value holds, its
    /// `fd` field.
    pub(super) fn file_fd(&mut self, o: Operand, t: &Ty, span: Span) -> Result<Operand> {
        let Ty::Struct(sn) = t else {
            return Err(internal(format!("print's to is {t}"), span));
        };
        let (index, ft) =
            self.l.field(sn, "fd").ok_or_else(|| internal("a File with no fd", span))?;
        Ok(self.assign_temp(ft, Rvalue::Field { object: o, strukt: sn.clone(), index }))
    }
}

/// Purpose: This function names an instance as a message shows it.
fn label(k: &InstKey) -> String {
    let full = super::inst_label(k);
    display_type_name(full.split('(').next().unwrap_or_default()).to_string()
}

/// Purpose: This function gives `nil` as an operand.
fn nil() -> Operand {
    Operand::Const(Const::Nil(Ty::Nil))
}
