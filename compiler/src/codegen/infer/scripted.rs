//! The scripted model's step: no kernels, only the reply's next token.
//!
//! `src/infer/scripted.rs` builds the plan. Its tokens are bytes, so a
//! prompt's text is the ids `next` keeps in `jade.infer.kv_ids`, and its step
//! reads the reply off the program's replies file: the first line whose needle
//! the prompt holds, or else the prompt's own bytes. Token `k` of the reply is
//! the one after the prompt's `prompt_len` tokens and the reply's first `k`;
//! past the reply's end it is `<|im_end|>`, a stop token. The step leaves
//! logits of 1 for that token and 0 for every other, so `next`'s greedy pick
//! and everything after it run as they do on a GPU.

use inkwell::module::Linkage;
use inkwell::values::{FunctionValue, IntValue, PointerValue};

use super::super::{Cx, F};
use crate::codegen::libcache::shared::Slot;
use crate::infer::plan::{Addr, StateRows};

/// The token past the end of a reply: `<|im_end|>`, which stops it.
const STOP: i64 = 256;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns `jade.infer.scripted.grow(cells, states) ->
    /// int`: the scripted model's memory grows as an NVIDIA GPU's does, by its
    /// counts alone, up to what the replies file says there is; 0, or -3.
    pub(super) fn scripted_grow_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into()];
        self.support("jade.infer.scripted.grow", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (cells, states) = (f.param_int(0), f.param_int(1));
            let most = cx.plan().grows.map_or(0, |g| g.most_cells);
            f.if_(f.sgt(cells, f.i64(most)), |f| f.ret(f.i64(-3)));
            f.store(cx.grown_cells(), cells);
            f.store(cx.grown_states(), states);
            f.ret(f.i64(0));
        })
    }

    /// Purpose: This function returns where the scripted model keeps input
    /// or output `a`: in host memory of the program's own.
    pub(super) fn scripted_addr(&self, f: &F<'_, 'ctx>, a: Addr) -> PointerValue<'ctx> {
        let bytes = self.plan().scratch.max(16) as u32;
        let mem = self.infer_global("jade.infer.scripted.mem", Slot::Bytes(bytes));
        f.at(mem, f.i64(a.offset))
    }

    /// Purpose: This function returns a constant array of ints, for a line
    /// of the replies file.
    fn scripted_words(&self, name: &str, words: &[i64]) -> PointerValue<'ctx> {
        let name = self.scoped(name);
        if let Some(g) = self.module.get_global(&name) {
            return g.as_pointer_value();
        }
        let vals: Vec<_> = words.iter().map(|w| self.i64t().const_int(*w as u64, true)).collect();
        let arr = self.i64t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, &name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function writes whether the prompt, the first `plen` of
    /// `ids`, holds `needle` somewhere: 1 or 0.
    fn scripted_holds(
        &self,
        f: &F<'_, 'ctx>,
        ids: PointerValue<'ctx>,
        plen: IntValue<'ctx>,
        needle: PointerValue<'ctx>,
        len: i64,
    ) -> IntValue<'ctx> {
        let i64t = self.i64t();
        if len == 0 {
            return f.i64(1);
        }
        let found = f.var(f.i64(0));
        f.for_range(f.i64(0), f.add(f.sub(plen, f.i64(len)), f.i64(1)), |f, s, _| {
            let j = f.var(f.i64(0));
            f.while_(
                |f| {
                    let at = f.load_i64(j);
                    let more = f.slt(at, f.i64(len));
                    let at = f.select_int(more, at, f.i64(0));
                    let a = f.load_i64(f.elem(i64t, ids, f.add(s, at)));
                    let b = f.load_i64(f.elem(i64t, needle, at));
                    f.and(more, f.eq(a, b))
                },
                |f, _| f.store(j, f.add(f.load_i64(j), f.i64(1))),
            );
            f.if_(f.eq(f.load_i64(j), f.i64(len)), |f| f.store(found, f.i64(1)));
        });
        f.load_i64(found)
    }

    /// Purpose: This function works out a step's recurrent state as a Mamba
    /// layer does, from the rows the step's input names: here a hash of every
    /// token read. It fails when the row read does not hold the sequence's
    /// first `pos` ids.
    ///
    /// Inputs:
    /// - `states`: the model's rows.
    /// - `ids`: the sequence's ids, to the end of the step.
    /// - `pos`, `n`: the step's first position and its tokens.
    fn scripted_state(
        &self,
        f: &F<'_, 'ctx>,
        states: StateRows,
        ids: PointerValue<'ctx>,
        pos: IntValue<'ctx>,
        n: IntValue<'ctx>,
    ) {
        let (i32t, i64t) = (self.i32t(), self.i64t());
        let held = self.infer_global("jade.infer.script_state", Slot::Words(states.rows as u32));
        let hash = |f: &F<'_, 'ctx>, upto: IntValue<'ctx>| {
            let h = f.var(f.i64(1));
            f.for_range(f.i64(0), upto, |f, i, _| {
                let id = f.load_i64(f.elem(i64t, ids, i));
                let mixed = f.add(f.mul(f.load_i64(h), f.i64(1_000_003)), f.add(id, f.i64(1)));
                f.store(h, mixed);
            });
            f.load_i64(h)
        };
        let input = self.gpu_input(f, states.input);
        let row = |f: &F<'_, 'ctx>, k: i64| {
            f.sext(f.load(i32t, f.elem(i32t, input, f.i64(k))).into_int_value(), i64t)
        };
        let (from, to) = (row(f, 0), row(f, 1));
        let new = f.slt(from, f.i64(0));
        let at = f.select_int(new, f.i64(0), from);
        let state = f.select_int(new, f.i64(1), f.load_i64(f.elem(i64t, held, at)));
        f.if_(f.ne(state, hash(f, pos)), |f| {
            f.fail("a step started from a state that has read other tokens than its own");
        });
        f.store(f.elem(i64t, held, to), hash(f, f.add(pos, n)));
    }

    /// Purpose: This function returns `jade.infer.step(tokens, n, pos)` for
    /// the scripted model: it fills the step's inputs as a GPU's step does,
    /// then leaves logits that pick the reply's next token.
    pub(super) fn scripted_step_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        self.support("jade.infer.step", None, &[ptr.into(), i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let p = cx.plan().clone();
            let (tokens, n, pos) = (f.param_ptr(0), f.param_int(1), f.param_int(2));
            cx.infer_fill_inputs(f, tokens, n, pos);
            // The sequence's ids in order, which the script matches.
            let ids = cx.infer_global("jade.infer.script_ids", Slot::Words(p.n_ctx as u32));
            let slot = f.load_i64(cx.kv_slot());
            cx.kv_logical_ids(f, slot, f.add(pos, n), ids);
            if let Some(states) = p.states {
                cx.scripted_state(f, states, ids, pos, n);
            }
            let plen = f.load_i64(cx.infer_global("jade.infer.prompt_len", Slot::Word(0)));
            // Which token of the reply this step's logits pick.
            let k = f.sub(f.add(pos, n), plen);
            let tok = f.var(f.i64(STOP));
            let chosen = f.var(f.i64(0));
            for (i, (needle, reply)) in p.script.iter().enumerate() {
                let np = cx.scripted_words(&format!("jade.infer.script.{i}.needle"), needle);
                let rp = cx.scripted_words(&format!("jade.infer.script.{i}.reply"), reply);
                f.if_(f.eq(f.load_i64(chosen), f.i64(0)), |f| {
                    let holds = cx.scripted_holds(f, ids, plen, np, needle.len() as i64);
                    f.if_(f.ne(holds, f.i64(0)), |f| {
                        f.store(chosen, f.i64(1));
                        let inside = f.and(f.sge(k, f.i64(0)), f.slt(k, f.i64(reply.len() as i64)));
                        f.if_(inside, |f| {
                            f.store(tok, f.load_i64(f.elem(i64t, rp, k)));
                        });
                    });
                });
            }
            // No line matched: the prompt's own bytes, without its special tokens.
            f.if_(f.eq(f.load_i64(chosen), f.i64(0)), |f| {
                let seen = f.var(f.i64(0));
                f.for_range(f.i64(0), plen, |f, i, _| {
                    let id = f.load_i64(f.elem(i64t, ids, i));
                    f.if_(f.slt(id, f.i64(256)), |f| {
                        let c = f.load_i64(seen);
                        f.if_(f.eq(c, k), |f| f.store(tok, id));
                        f.store(seen, f.add(c, f.i64(1)));
                    });
                });
            });
            let f32t = cx.f32t();
            let logits = cx.scripted_addr(f, p.logits);
            f.for_range(f.i64(0), f.i64(p.n_vocab), |f, i, _| {
                f.store(f.elem(f32t, logits, i), f32t.const_float(0.0));
            });
            f.store(f.elem(f32t, logits, f.load_i64(tok)), f32t.const_float(1.0));
            f.ret_void();
        })
    }
}
