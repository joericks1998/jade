//! Which string owns which KV cache sequence. See design/dovata-paged-kv.md.
//!
//! A prompt is its text at runtime, a string, and the string object it
//! dereferences owns a sequence: its first dereference takes a new one, and
//! every later one runs on it, so a prompt's conversation stays in its pages
//! between replies. Each model keeps a table of owners, `jade.infer.owners`,
//! a string's address and its sequence's handle, guarded by the model's lock;
//! the string carries [`STR_OWNS_SEQ`] so freeing it ends the sequence,
//! through the hook `jade.prompt.hook` the program installs when it starts.
//! Assigning a prompt variable hands its old string's sequence to the new
//! one, so `p = p + reply` extends `p`'s conversation in place.
//!
//! The table only says where a conversation's cells are likely to be: `next`
//! keeps only cells whose ids match, so a sequence given to the wrong string
//! costs reading again, never a wrong answer. A string literal, which is
//! never freed, owns nothing: each of its replies runs on a sequence of its
//! own, ended with the reply.
//!
//! [`STR_OWNS_SEQ`]: crate::codegen::memory::layout::STR_OWNS_SEQ

use inkwell::AtomicOrdering;
use inkwell::AtomicRMWBinOp;
use inkwell::values::{BasicValueEnum, FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::{Slot, State};
use crate::codegen::memory::layout::{STR_OWNS_SEQ, STR_TRUST};
use crate::codegen::{Cx, F};

/// A program's owner entries for a model: the prompt strings whose sequences
/// end with them. A string past them still gets a sequence, which ends when
/// the program does.
const OWNERS: i64 = 4096;

impl<'ctx> F<'_, 'ctx> {
    /// Purpose: This function gives a pointer's address as an int.
    pub(super) fn ptr_to_int(&self, p: PointerValue<'ctx>) -> IntValue<'ctx> {
        self.b.build_ptr_to_int(p, self.cx.i64t(), "").expect("positioned")
    }
}

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns the hook freeing a string that owns a
    /// sequence calls, null in a program that runs no model.
    pub(crate) fn prompt_hook(&self) -> PointerValue<'ctx> {
        self.state("jade.prompt.hook", State::aligned(Slot::Ptr)).as_pointer_value()
    }

    /// Purpose: This function returns the model's table of owners: per entry
    /// a string's address, 0 for none, and its sequence's handle.
    fn owners(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.owners", Slot::Words((OWNERS * 2) as u32))
    }

    fn owner_at(&self, f: &F<'_, 'ctx>, e: IntValue<'ctx>, k: i64) -> PointerValue<'ctx> {
        f.elem(self.i64t(), self.owners(), f.add(f.mul(e, f.i64(2)), f.i64(k)))
    }

    /// Purpose: This function gives whether `handle` is a sequence some
    /// string owns, which a reply then leaves live when it is done.
    pub(super) fn owned(&self, f: &F<'_, 'ctx>, handle: IntValue<'ctx>) -> IntValue<'ctx> {
        let found = f.var(f.i64(0));
        f.for_range(f.i64(0), f.i64(OWNERS), |f, e, _| {
            let used = f.ne(f.load_i64(self.owner_at(f, e, 0)), f.i64(0));
            let same = f.eq(f.load_i64(self.owner_at(f, e, 1)), handle);
            f.if_(f.and(used, same), |f| f.store(found, f.i64(1)));
        });
        f.ne(f.load_i64(found), f.i64(0))
    }

    /// Purpose: This function marks a string as owning a sequence.
    fn mark_owner(&self, f: &F<'_, 'ctx>, s: PointerValue<'ctx>) {
        f.b.build_atomicrmw(
            AtomicRMWBinOp::Or,
            f.at_c(s, STR_TRUST),
            f.i64(STR_OWNS_SEQ),
            AtomicOrdering::SequentiallyConsistent,
        )
        .expect("positioned");
    }

    /// Purpose: This function returns the body of `__infer.seq(text) ->
    /// handle`, with the model's lock held: the sequence `text`'s string
    /// owns, a new one the first time; a literal's is a new one each call.
    pub(super) fn seq_of_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.seq_of", Some(i64t.into()), &[self.ptrt().into()], |f| {
            let cx = f.cx;
            let s = f.param_ptr(0);
            let addr = f.ptr_to_int(s);
            let heap = f.and(f.not(f.is_null(s)), f.sge(f.load_i64(s), f.i64(0)));
            f.if_(heap, |f| {
                f.for_range(f.i64(0), f.i64(OWNERS), |f, e, _| {
                    f.if_(f.eq(f.load_i64(cx.owner_at(f, e, 0)), addr), |f| {
                        let h = f.load_i64(cx.owner_at(f, e, 1));
                        let live = f.call_int(cx.kv_slot_of_fn(), &[h.into()]);
                        f.if_(f.sge(live, f.i64(0)), |f| f.ret(h));
                        // Taken back since: a new one in its place.
                        let h = f.call_int(cx.kv_new_fn(), &[]);
                        f.store(cx.owner_at(f, e, 1), h);
                        f.ret(h);
                    });
                });
            });
            let h = f.call_int(cx.kv_new_fn(), &[]);
            f.if_(heap, |f| {
                // An empty entry, or one whose sequence was taken back.
                f.for_range(f.i64(0), f.i64(OWNERS), |f, e, _| {
                    let old = f.load_i64(cx.owner_at(f, e, 1));
                    let empty = f.eq(f.load_i64(cx.owner_at(f, e, 0)), f.i64(0));
                    let stale = f.slt(f.call_int(cx.kv_slot_of_fn(), &[old.into()]), f.i64(0));
                    f.if_(f.or(empty, stale), |f| {
                        f.store(cx.owner_at(f, e, 0), addr);
                        f.store(cx.owner_at(f, e, 1), h);
                        cx.mark_owner(f, s);
                        f.ret(h);
                    });
                });
            });
            f.ret(h);
        })
    }

    /// Purpose: This function returns `jade.infer.owner_drop(s)`, with the
    /// model's lock held: the string at `s` is being freed, so the sequences
    /// it owns end, their pages cached for another prompt that starts the
    /// same way.
    fn owner_drop_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.owner_drop", None, &[self.ptrt().into()], |f| {
            let cx = f.cx;
            let addr = f.ptr_to_int(f.param_ptr(0));
            f.for_range(f.i64(0), f.i64(OWNERS), |f, e, _| {
                f.if_(f.eq(f.load_i64(cx.owner_at(f, e, 0)), addr), |f| {
                    f.store(cx.owner_at(f, e, 0), f.i64(0));
                    let h = f.load_i64(cx.owner_at(f, e, 1));
                    // Ending it changes the record every program shares.
                    let held = cx.infer_look_begin(f);
                    cx.kv_end(f, h);
                    cx.infer_look_end(f, held, f.bool(false));
                });
            });
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.owner_adopt(new, old)`,
    /// with the model's lock held: a prompt variable that held `old` now
    /// holds `new`, so `new` takes `old`'s sequence, unless it owns one
    /// already or is a literal.
    fn owner_adopt_fn(&self) -> FunctionValue<'ctx> {
        let ptr = self.ptrt();
        self.support("jade.infer.owner_adopt", None, &[ptr.into(), ptr.into()], |f| {
            let cx = f.cx;
            let (new, old) = (f.param_ptr(0), f.param_ptr(1));
            let (na, oa) = (f.ptr_to_int(new), f.ptr_to_int(old));
            let skip = f.or(f.or(f.is_null(new), f.is_null(old)), f.eq(na, oa));
            f.if_(skip, |f| f.ret_void());
            f.if_(f.slt(f.load_i64(new), f.i64(0)), |f| f.ret_void());
            f.for_range(f.i64(0), f.i64(OWNERS), |f, e, _| {
                f.if_(f.eq(f.load_i64(cx.owner_at(f, e, 0)), na), |f| f.ret_void());
            });
            f.for_range(f.i64(0), f.i64(OWNERS), |f, e, _| {
                f.if_(f.eq(f.load_i64(cx.owner_at(f, e, 0)), oa), |f| {
                    f.store(cx.owner_at(f, e, 0), na);
                    cx.mark_owner(f, new);
                    f.ret_void();
                });
            });
            f.ret_void();
        })
    }

    /// Purpose: This function runs `body` once for each model the program
    /// runs, each under its own lock, as model `i`'s runtime.
    fn each_model_locked(
        &self,
        f: &F<'_, 'ctx>,
        name: &str,
        args: &[BasicValueEnum<'ctx>],
        inner: impl Fn(&Self) -> FunctionValue<'ctx>,
    ) {
        let before = self.model.get();
        let params: Vec<_> = args.iter().map(|a| a.get_type()).collect();
        for i in 0..=self.more.len() {
            self.model.set(i);
            let fun = self.infer_locked_fn(name, None, &params, |f, ps| {
                f.call(inner(f.cx), ps);
                f.ret_void();
            });
            f.call(fun, args);
        }
        self.model.set(before);
    }

    /// Purpose: This function emits `__infer.adopt(new, old)`, for every model.
    pub(super) fn infer_adopt(&self, f: &F<'_, 'ctx>, args: &[BasicValueEnum<'ctx>]) {
        if self.infer.is_some() {
            self.each_model_locked(f, "adopt", args, |cx| cx.owner_adopt_fn());
        }
    }

    /// Purpose: This function returns `jade.prompt.drop(s)`, the hook a
    /// string that owns a sequence calls when it is freed, and is installed
    /// when the program starts.
    pub(crate) fn prompt_drop_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.prompt.drop", None, &[self.ptrt().into()], |f| {
            let s = f.param_ptr(0);
            f.cx.each_model_locked(f, "dropped", &[s.into()], |cx| cx.owner_drop_fn());
            f.ret_void();
        })
    }
}
