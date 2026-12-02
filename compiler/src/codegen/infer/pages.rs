//! The paged KV cache's bookkeeping, on the host: a pool of pages and a table
//! of sequences. See design/dovata-paged-kv.md.
//!
//! The cache's cells are cut into pages of [`InferPlan::page`] cells. A
//! sequence is one conversation's cache: its pages in order, so its cell `l`
//! is physical cell `pages[l / page] * page + l % page`, and how many of its
//! cells hold tokens. Positions stay logical, the sequence's own; only where
//! K and V are written, and which cells the mask lets a token see, go through
//! the table. `jade.infer.kv_ids` holds the token id of every physical cell.
//!
//! A page is shared by every sequence whose table lists it, counted in
//! `jade.infer.kv.refs`. A sequence writes only pages no other lists: a new
//! one takes whole pages from another whose ids match its own, such as the
//! pinned prefix, and writes after them. A sequence the program is done with
//! is ended, not emptied: its pages stay cached for another to take, until
//! the pool needs them.
//!
//! [`InferPlan::page`]: crate::infer::plan::InferPlan::page

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};

/// The most sequences one model holds at once. Past it, the one used least
/// recently is taken back.
pub(super) const SEQS: i64 = 128;

/// A sequence's words before its page table.
const HDR: i64 = 8;
/// Word 0: 0 free, 1 live, 2 ended (its pages cached for others).
const STATE: i64 = 0;
/// Word 1: the generation its handle carries, so a stale handle is caught.
const GEN: i64 = 1;
/// Word 2: how many of its cells hold tokens.
const LEN: i64 = 2;
/// Word 3: how many of its first cells are pure: worked out from exactly the
/// ids before them, as cells a slide moved in place are not. Only pure pages
/// are shared.
const PURE: i64 = 3;
/// Word 4: how many of its first cells are the pinned prefix.
const PINNED: i64 = 4;
/// Word 5: the tick it last ran at.
const LAST: i64 = 5;
/// Word 6: how many pages its table lists.
const NPAGES: i64 = 6;

pub(super) const LIVE: i64 = 1;
pub(super) const ENDED: i64 = 2;

impl<'ctx> Cx<'ctx> {
    fn kv_pages(&self) -> i64 {
        let p = self.plan();
        p.n_ctx / p.page
    }

    /// Purpose: This function returns the table of sequences.
    fn kv_seqs(&self) -> PointerValue<'ctx> {
        let words = SEQS * (HDR + self.kv_pages());
        self.infer_global("jade.infer.kv.seqs", Slot::Words(words as u32))
    }

    /// Purpose: This function returns how many tables list each page.
    fn kv_refs(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.refs", Slot::Words(self.kv_pages() as u32))
    }

    /// Purpose: This function returns the token id of every physical cell.
    pub(super) fn kv_ids(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv_ids", Slot::Words(self.plan().n_ctx as u32))
    }

    /// Purpose: This function returns the slot of the sequence a step runs on,
    /// which the step's inputs read.
    pub(super) fn kv_slot(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.slot", Slot::Word(0))
    }

    /// Purpose: This function returns the handle of the sequence that ran
    /// last, which `dovata::kv`'s functions act on.
    pub(super) fn kv_current(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.current", Slot::Word(0))
    }

    /// Purpose: This function returns the handle of the sequence holding the
    /// pinned prefix, 0 for none.
    pub(super) fn kv_pin(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.kv.pin", Slot::Word(0))
    }

    /// Purpose: This function returns word `k` of sequence `slot`.
    fn kv_word(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>, k: i64) -> PointerValue<'ctx> {
        let at = f.add(f.mul(slot, f.i64(HDR + self.kv_pages())), f.i64(k));
        f.elem(self.i64t(), self.kv_seqs(), at)
    }

    /// Purpose: This function returns entry `i` of sequence `slot`'s table.
    fn kv_page_at(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        i: IntValue<'ctx>,
    ) -> PointerValue<'ctx> {
        let at = f.add(f.mul(slot, f.i64(HDR + self.kv_pages())), f.add(i, f.i64(HDR)));
        f.elem(self.i64t(), self.kv_seqs(), at)
    }

    /// Purpose: This function returns the physical cell of sequence `slot`'s
    /// cell `l`.
    pub(super) fn kv_phys(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        l: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let page = self.plan().page;
        let pg = f.load_i64(self.kv_page_at(f, slot, f.udiv(l, f.i64(page))));
        f.add(f.mul(pg, f.i64(page)), f.urem(l, f.i64(page)))
    }

    /// Purpose: This function returns one past the highest physical cell of
    /// sequence `slot`'s first `upto` cells: how far attention reads. A
    /// sequence alone in the pool has its pages in order, and this is `upto`.
    pub(super) fn kv_hi(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        upto: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let page = self.plan().page;
        let hi = f.var(f.i64(0));
        f.if_(f.sgt(upto, f.i64(0)), |f| {
            let last = f.sub(upto, f.i64(1));
            f.store(hi, f.add(self.kv_phys(f, slot, last), f.i64(1)));
            f.for_range(f.i64(0), f.udiv(last, f.i64(page)), |f, i, _| {
                let pg = f.load_i64(self.kv_page_at(f, slot, i));
                let end = f.mul(f.add(pg, f.i64(1)), f.i64(page));
                let h = f.load_i64(hi);
                f.store(hi, f.select_int(f.sgt(end, h), end, h));
            });
        });
        f.load_i64(hi)
    }

    /// Purpose: This function returns `jade.infer.kv.slot_of(handle) -> int`:
    /// the handle's slot, or -1 when it names no live or ended sequence.
    pub(super) fn kv_slot_of_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.slot_of", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let h = f.param_int(0);
            f.if_(f.sle(h, f.i64(0)), |f| f.ret(f.i64(-1)));
            let slot = f.urem(f.sub(h, f.i64(1)), f.i64(SEQS));
            let generation = f.udiv(f.sub(h, f.i64(1)), f.i64(SEQS));
            let ok = f.and(
                f.ne(f.load_i64(cx.kv_word(f, slot, STATE)), f.i64(0)),
                f.eq(f.load_i64(cx.kv_word(f, slot, GEN)), generation),
            );
            f.ret(f.select_int(ok, slot, f.i64(-1)));
        })
    }

    /// Purpose: This function returns `jade.infer.kv.release(slot, keep)`:
    /// sequence `slot` keeps the first `keep` pages of its table and lets the
    /// rest go, and its counts shrink to what those pages hold.
    pub(super) fn kv_release_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.release", None, &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (slot, keep) = (f.param_int(0), f.param_int(1));
            let refs = cx.kv_refs();
            let np = cx.kv_word(f, slot, NPAGES);
            f.for_range(keep, f.load_i64(np), |f, i, _| {
                let pg = f.load_i64(cx.kv_page_at(f, slot, i));
                let r = f.elem(cx.i64t(), refs, pg);
                f.store(r, f.sub(f.load_i64(r), f.i64(1)));
            });
            let n = f.load_i64(np);
            f.store(np, f.select_int(f.slt(keep, n), keep, n));
            let cells = f.mul(f.load_i64(np), f.i64(cx.plan().page));
            for k in [LEN, PURE, PINNED] {
                let w = cx.kv_word(f, slot, k);
                let v = f.load_i64(w);
                f.store(w, f.select_int(f.slt(v, cells), v, cells));
            }
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.kv.new() -> handle`: a new,
    /// empty sequence. A free slot first, else the ended one used least
    /// recently, else the live one, whose handle is then stale.
    pub(super) fn kv_new_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.new", Some(i64t.into()), &[], |f| {
            let cx = f.cx;
            let pick = f.var(f.i64(-1));
            let best = f.var(f.i64(i64::MAX));
            let pin = f.call_int(cx.kv_slot_of_fn(), &[f.load_i64(cx.kv_pin()).into()]);
            // A slot's cost: free 0, ended 1 + its tick, live 2^40 + its tick.
            f.for_range(f.i64(0), f.i64(SEQS), |f, s, _| {
                let state = f.load_i64(cx.kv_word(f, s, STATE));
                let last = f.load_i64(cx.kv_word(f, s, LAST));
                let cost = f.select_int(
                    f.eq(state, f.i64(0)),
                    f.i64(0),
                    f.add(last, f.select_int(f.eq(state, f.i64(ENDED)), f.i64(1), f.i64(1 << 40))),
                );
                let better = f.and(f.slt(cost, f.load_i64(best)), f.ne(s, pin));
                f.if_(better, |f| {
                    f.store(best, cost);
                    f.store(pick, s);
                });
            });
            let s = f.load_i64(pick);
            f.call(cx.kv_release_fn(), &[s.into(), f.i64(0).into()]);
            let gen_at = cx.infer_global("jade.infer.kv.gen", Slot::Word(0));
            let generation = f.add(f.load_i64(gen_at), f.i64(1));
            f.store(gen_at, generation);
            f.store(cx.kv_word(f, s, STATE), f.i64(LIVE));
            f.store(cx.kv_word(f, s, GEN), generation);
            for k in [LEN, PURE, PINNED, NPAGES] {
                f.store(cx.kv_word(f, s, k), f.i64(0));
            }
            f.store(cx.kv_word(f, s, LAST), cx.kv_tick(f));
            f.ret(f.add(f.mul(generation, f.i64(SEQS)), f.add(s, f.i64(1))));
        })
    }

    /// Purpose: This function advances the tick and returns it.
    pub(super) fn kv_tick(&self, f: &F<'_, 'ctx>) -> IntValue<'ctx> {
        let at = self.infer_global("jade.infer.kv.tick", Slot::Word(0));
        let t = f.add(f.load_i64(at), f.i64(1));
        f.store(at, t);
        t
    }

    /// Purpose: This function returns `jade.infer.kv.page(slot) -> int`: a
    /// page no table lists, for sequence `slot` to write, or -1. When none is
    /// free it takes back the pages of another sequence: an ended one first,
    /// then a live one, the one used least recently, and the pinned prefix
    /// last. A page `slot` shares is not freed by that, so another is tried.
    /// A live sequence that loses its pages reads its conversation again on
    /// its next turn; moving them to RAM or disk instead is the tiers' work.
    pub(super) fn kv_page_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.kv.page", Some(i64t.into()), &[i64t.into()], |f| {
            let cx = f.cx;
            let me = f.param_int(0);
            let refs = cx.kv_refs();
            let pages = cx.kv_pages();
            let pin = f.call_int(cx.kv_slot_of_fn(), &[f.load_i64(cx.kv_pin()).into()]);
            f.while_(
                |f| f.bool(true),
                |f, _| {
                    // The lowest free page, so a sequence alone has its pages in
                    // order.
                    f.for_range(f.i64(0), f.i64(pages), |f, pg, _| {
                        f.if_(f.eq(f.load_i64(f.elem(cx.i64t(), refs, pg)), f.i64(0)), |f| {
                            f.ret(pg);
                        });
                    });
                    let pick = f.var(f.i64(-1));
                    let best = f.var(f.i64(i64::MAX));
                    f.for_range(f.i64(0), f.i64(SEQS), |f, s, _| {
                        let state = f.load_i64(cx.kv_word(f, s, STATE));
                        let has = f.sgt(f.load_i64(cx.kv_word(f, s, NPAGES)), f.i64(0));
                        let last = f.load_i64(cx.kv_word(f, s, LAST));
                        let rank = f.select_int(
                            f.eq(s, pin),
                            f.i64(2 << 40),
                            f.select_int(f.eq(state, f.i64(ENDED)), f.i64(0), f.i64(1 << 40)),
                        );
                        let cost = f.add(rank, last);
                        let ok = f.and(f.and(has, f.ne(s, me)), f.slt(cost, f.load_i64(best)));
                        f.if_(ok, |f| {
                            f.store(best, cost);
                            f.store(pick, s);
                        });
                    });
                    let s = f.load_i64(pick);
                    f.if_(f.slt(s, f.i64(0)), |f| f.ret(f.i64(-1)));
                    f.call(cx.kv_release_fn(), &[s.into(), f.i64(0).into()]);
                    f.if_(f.eq(f.load_i64(cx.kv_word(f, s, STATE)), f.i64(ENDED)), |f| {
                        f.store(cx.kv_word(f, s, STATE), f.i64(0));
                    });
                    f.if_(f.eq(s, pin), |f| f.store(cx.kv_pin(), f.i64(0)));
                },
            );
            f.ret(f.i64(-1));
        })
    }

    /// Purpose: This function returns `jade.infer.kv.claim(slot, ids, n) ->
    /// int`: where sequence `slot` must start working out `ids`, its first `n`
    /// ids, with the cells before it already held and the pages for all `n`
    /// listed in its table, or -1 when the pool could not give a page.
    ///
    /// The sequence keeps its own cells while their ids match `ids`, but
    /// never the last, whose logits the step must leave. When another
    /// sequence holds more of `ids`, whole pure pages of it, it takes those
    /// pages instead: a new prompt starts from the pinned prefix, or from
    /// what an earlier prompt read. A page it shares and must write past the
    /// start of is let go, and that page read again.
    pub(super) fn kv_claim_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [i64t.into(), ptr.into(), i64t.into()];
        self.support("jade.infer.kv.claim", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let page = cx.plan().page;
            let (slot, data, n) = (f.param_int(0), f.param_ptr(1), f.param_int(2));
            let (ids, refs) = (cx.kv_ids(), cx.kv_refs());
            let i64t = cx.i64t();
            let min = |f: &F<'_, 'ctx>, a: IntValue<'ctx>, b: IntValue<'ctx>| {
                f.select_int(f.slt(a, b), a, b)
            };
            // How many of `s`'s first `lim` cells hold `data`'s ids.
            let matching = |f: &F<'_, 'ctx>, s: IntValue<'ctx>, lim: IntValue<'ctx>| {
                let i = f.var(f.i64(0));
                f.while_(
                    |f| {
                        let at = f.load_i64(i);
                        let more = f.slt(at, lim);
                        let safe = f.select_int(more, at, f.i64(0));
                        let a = f.load_i64(f.elem(i64t, data, safe));
                        let b = f.load_i64(f.elem(i64t, ids, cx.kv_phys(f, s, safe)));
                        f.and(more, f.eq(a, b))
                    },
                    |f, _| f.store(i, f.add(f.load_i64(i), f.i64(1))),
                );
                f.load_i64(i)
            };
            let last = f.sub(n, f.i64(1));
            let own = matching(f, slot, min(f, f.load_i64(cx.kv_word(f, slot, LEN)), last));
            let from = f.var(own);
            // Another sequence's whole pure pages, when they hold more.
            f.if_(f.slt(own, last), |f| {
                let best = f.var(own);
                let donor = f.var(f.i64(-1));
                f.for_range(f.i64(0), f.i64(SEQS), |f, d, _| {
                    let alive = f.ne(f.load_i64(cx.kv_word(f, d, STATE)), f.i64(0));
                    f.if_(f.and(alive, f.ne(d, slot)), |f| {
                        let lim = min(
                            f,
                            f.load_i64(cx.kv_word(f, d, LEN)),
                            f.load_i64(cx.kv_word(f, d, PURE)),
                        );
                        let lim = f.and(min(f, lim, last), f.i64(!(page - 1)));
                        f.if_(f.sgt(lim, f.load_i64(best)), |f| {
                            let got = f.and(matching(f, d, lim), f.i64(!(page - 1)));
                            f.if_(f.sgt(got, f.load_i64(best)), |f| {
                                f.store(best, got);
                                f.store(donor, d);
                            });
                        });
                    });
                });
                let d = f.load_i64(donor);
                f.if_(f.sge(d, f.i64(0)), |f| {
                    let got = f.load_i64(best);
                    let np = f.udiv(got, f.i64(page));
                    f.call(cx.kv_release_fn(), &[slot.into(), f.i64(0).into()]);
                    f.for_range(f.i64(0), np, |f, i, _| {
                        let pg = f.load_i64(cx.kv_page_at(f, d, i));
                        f.store(cx.kv_page_at(f, slot, i), pg);
                        let r = f.elem(i64t, refs, pg);
                        f.store(r, f.add(f.load_i64(r), f.i64(1)));
                    });
                    f.store(cx.kv_word(f, slot, NPAGES), np);
                    f.store(cx.kv_word(f, slot, LEN), got);
                    f.store(cx.kv_word(f, slot, PURE), got);
                    let pinned = min(f, got, f.load_i64(cx.kv_word(f, d, PINNED)));
                    f.store(cx.kv_word(f, slot, PINNED), pinned);
                    f.store(from, got);
                });
            });
            // Let go of the pages past `from`, and of the page it lands in when
            // another sequence shares it.
            let at = f.load_i64(from);
            let whole = f.udiv(at, f.i64(page));
            let part = f.ne(f.urem(at, f.i64(page)), f.i64(0));
            f.call(cx.kv_release_fn(), &[slot.into(), f.add(whole, f.zext(part, i64t)).into()]);
            f.if_(part, |f| {
                let pg = f.load_i64(cx.kv_page_at(f, slot, whole));
                f.if_(f.sgt(f.load_i64(f.elem(i64t, refs, pg)), f.i64(1)), |f| {
                    f.call(cx.kv_release_fn(), &[slot.into(), whole.into()]);
                    f.store(from, f.mul(whole, f.i64(page)));
                });
            });
            let at = f.load_i64(from);
            f.store(cx.kv_word(f, slot, LEN), at);
            let pure = cx.kv_word(f, slot, PURE);
            f.store(pure, min(f, f.load_i64(pure), at));
            // A conversation that does not start with the pinned prefix loses it.
            let pinned = cx.kv_word(f, slot, PINNED);
            f.if_(f.slt(at, f.load_i64(pinned)), |f| f.store(pinned, f.i64(0)));
            // Pages for the rest.
            let need = f.udiv(f.add(n, f.i64(page - 1)), f.i64(page));
            let np = cx.kv_word(f, slot, NPAGES);
            f.while_(
                |f| f.slt(f.load_i64(np), need),
                |f, _| {
                    let pg = f.call_int(cx.kv_page_fn(), &[slot.into()]);
                    f.if_(f.slt(pg, f.i64(0)), |f| f.ret(f.i64(-1)));
                    let k = f.load_i64(np);
                    f.store(cx.kv_page_at(f, slot, k), pg);
                    f.store(f.elem(i64t, refs, pg), f.i64(1));
                    f.store(np, f.add(k, f.i64(1)));
                },
            );
            f.ret(f.load_i64(from));
        })
    }

    /// Purpose: This function ends sequence `handle`, unless it holds the
    /// pinned prefix: its pages stay cached for another to take until the
    /// pool needs them.
    pub(super) fn kv_end(&self, f: &F<'_, 'ctx>, handle: IntValue<'ctx>) {
        let slot = f.call_int(self.kv_slot_of_fn(), &[handle.into()]);
        let keep = f.or(f.slt(slot, f.i64(0)), f.eq(handle, f.load_i64(self.kv_pin())));
        f.if_(f.not(keep), |f| {
            f.store(self.kv_word(f, slot, STATE), f.i64(ENDED));
        });
    }

    /// Purpose: This function forgets what every sequence holds, when another
    /// program used the model's instance since this one last did: its pages
    /// stay its own, but their cells must be read again.
    pub(super) fn kv_forget_all(&self, f: &F<'_, 'ctx>) {
        f.for_range(f.i64(0), f.i64(SEQS), |f, s, _| {
            for k in [LEN, PURE, PINNED] {
                f.store(self.kv_word(f, s, k), f.i64(0));
            }
        });
    }

    /// Purpose: This function copies sequence `slot`'s first `n` ids, in
    /// order, into `dst`, for the scripted model, which reads the prompt.
    pub(super) fn kv_logical_ids(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        n: IntValue<'ctx>,
        dst: PointerValue<'ctx>,
    ) {
        let (i64t, ids) = (self.i64t(), self.kv_ids());
        f.for_range(f.i64(0), n, |f, l, _| {
            let v = f.load_i64(f.elem(i64t, ids, self.kv_phys(f, slot, l)));
            f.store(f.elem(i64t, dst, l), v);
        });
    }

    /// Purpose: This function gives sequence `slot`'s word `k`, for the
    /// operations.
    pub(super) fn kv_get(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        k: SeqWord,
    ) -> IntValue<'ctx> {
        f.load_i64(self.kv_word(f, slot, k.at()))
    }

    /// Purpose: This function sets sequence `slot`'s word `k`.
    pub(super) fn kv_set(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        k: SeqWord,
        v: IntValue<'ctx>,
    ) {
        f.store(self.kv_word(f, slot, k.at()), v);
    }

    /// Purpose: This function returns entry `i` of sequence `slot`'s table.
    pub(super) fn kv_page(
        &self,
        f: &F<'_, 'ctx>,
        slot: IntValue<'ctx>,
        i: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        f.load_i64(self.kv_page_at(f, slot, i))
    }

    /// Purpose: This function gives how many tables list page `pg`.
    pub(super) fn kv_ref(&self, f: &F<'_, 'ctx>, pg: IntValue<'ctx>) -> IntValue<'ctx> {
        f.load_i64(f.elem(self.i64t(), self.kv_refs(), pg))
    }
}

/// A sequence's words the operations read and write.
#[derive(Clone, Copy)]
pub(super) enum SeqWord {
    Len,
    Pure,
    Pinned,
    Last,
}

impl SeqWord {
    fn at(self) -> i64 {
        match self {
            SeqWord::Len => LEN,
            SeqWord::Pure => PURE,
            SeqWord::Pinned => PINNED,
            SeqWord::Last => LAST,
        }
    }
}
