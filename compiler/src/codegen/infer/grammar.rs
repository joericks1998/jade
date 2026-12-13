//! The program's grammars at run time: the token tables
//! `src/infer/grammar.rs` builds for the model, written in as constants, and
//! `__infer.grammars`, which reads them. The token pick that skips what a
//! grammar state rules out is `next.rs`'s.

use inkwell::module::Linkage;
use inkwell::values::{FunctionValue, PointerValue};

use crate::codegen::Cx;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns a constant table of 32-bit words, at
    /// least one long, for the model being written.
    pub(super) fn grammar_words(&self, name: &str, vals: &[u32]) -> PointerValue<'ctx> {
        let name = self.scoped(name);
        if let Some(g) = self.module.get_global(&name) {
            return g.as_pointer_value();
        }
        let mut vals: Vec<_> =
            vals.iter().map(|x| self.i32t().const_int(*x as u64, false)).collect();
        if vals.is_empty() {
            vals.push(self.i32t().const_zero());
        }
        let arr = self.i32t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, &name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.set_alignment(16);
        g.as_pointer_value()
    }

    /// Purpose: This function returns a constant table of bytes, at least one
    /// long, for the model being written.
    fn grammar_bytes(&self, name: &str, vals: &[u8]) -> PointerValue<'ctx> {
        let name = self.scoped(name);
        if let Some(g) = self.module.get_global(&name) {
            return g.as_pointer_value();
        }
        let vals = if vals.is_empty() { vec![0] } else { vals.to_vec() };
        let arr = self.ctx.const_string(&vals, false);
        let g = self.module.add_global(arr.get_type(), None, &name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function returns the grammar states' masks and which
    /// mask each state has, as constants.
    pub(super) fn grammar_masks(&self) -> (PointerValue<'ctx>, PointerValue<'ctx>) {
        let g = &self.plan().grammar;
        (
            self.grammar_words("jade.infer.grammar.masks", &g.masks),
            self.grammar_words("jade.infer.grammar.mask_of", &g.mask_of),
        )
    }

    /// Purpose: This function returns `jade.infer.grammar(op, a, b) -> int`,
    /// `__infer.grammars`: op 0 gives grammar `a`'s start state, 1 the state
    /// after token `b` from state `a`, walking the DFA over the token's bytes,
    /// 2 whether state `a` accepts, and 3 whether token `b` ends a reply in state
    /// `a`, as `GrammarTables::ends` says. A program with no grammars never asks.
    pub(super) fn infer_grammar_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.grammar", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let g = cx.plan().grammar.clone();
            let (op, a, b) = (f.param_int(0), f.param_int(1), f.param_int(2));
            let (i32t, i8t) = (cx.i32t(), cx.i8t());
            let word = |p: PointerValue<'ctx>, i| {
                f.zext(f.load(i32t, f.elem(i32t, p, i)).into_int_value(), i64t)
            };
            let starts: Vec<u32> = g.starts.clone();
            let accepting: Vec<u8> = g.accepting.iter().map(|x| *x as u8).collect();
            let starts = cx.grammar_words("jade.infer.grammar.starts", &starts);
            let accept = cx.grammar_bytes("jade.infer.grammar.accept", &accepting);
            let next = cx.grammar_words("jade.infer.grammar.next", &g.next);
            let token_at = cx.grammar_words("jade.infer.grammar.token_at", &g.token_at);
            let bytes = cx.grammar_bytes("jade.infer.grammar.bytes", &g.token_bytes);
            f.if_(f.eq(op, f.i64(0)), |f| f.ret(word(starts, a)));
            f.if_(f.eq(op, f.i64(2)), |f| {
                let v = f.load(i8t, f.elem(i8t, accept, a)).into_int_value();
                f.ret(f.zext(v, i64t));
            });
            let s = f.var(a);
            let from = word(token_at, b);
            let to = word(token_at, f.add(b, f.i64(1)));
            f.for_range(from, to, |f, i, _| {
                let byte = f.zext(f.load(i8t, f.elem(i8t, bytes, i)).into_int_value(), i64t);
                let at = f.add(f.mul(f.load_i64(s), f.i64(256)), byte);
                f.store(s, word(next, at));
            });
            let after = f.load_i64(s);
            f.if_(f.eq(op, f.i64(3)), |f| {
                let no_text = f.eq(from, to);
                f.ret(f.zext(f.or(no_text, f.eq(after, f.i64(0))), i64t));
            });
            f.ret(after);
        })
    }
}
