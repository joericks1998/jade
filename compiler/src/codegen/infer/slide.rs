//! `kv.slide` on pages. See design/dovata-paged-kv.md.
//!
//! A slide keeps a sequence's first `keep` cells and drops the `drop` after
//! them, so the rest fits. On pages it drops whole pages from the table
//! rather than moving rows: the drop rounds up to a whole number of pages, so
//! every cell after it keeps its place in its page and only its page's place
//! in the table changes. When `keep` falls inside a page, the cells of that
//! page before `keep` are copied into the page that now follows them, at the
//! same offsets: less than a page of rows. The keys after `keep` then turn
//! back by the cells dropped, with the rope kernel, in place.
//!
//! A page another sequence lists is copied first, so a slide never changes
//! cells another conversation reads. The prelude drops from the prompt's ids
//! as many tokens as the slide says it dropped.

use inkwell::values::{FunctionValue, IntValue};

use super::pages::{NPAGES, SeqWord};
use crate::codegen::{Cx, F};
use crate::infer::plan::Gpu;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function gives whether a slide can keep the cells after
    /// the drop: the model's keys can turn back, and a page's rows can be
    /// copied, or it has none, as the scripted model's.
    fn kv_can_slide(&self) -> bool {
        let p = self.plan();
        p.gpu == Gpu::Scripted || (p.shift.is_some() && !p.cache.is_empty())
    }

    /// Purpose: This function copies `n` cells of the pool from physical cell
    /// `src` to `dst`, their rows and their ids.
    fn kv_copy_cells(
        &self,
        f: &F<'_, 'ctx>,
        src: IntValue<'ctx>,
        dst: IntValue<'ctx>,
        n: IntValue<'ctx>,
    ) {
        match self.plan().gpu {
            Gpu::Nvidia => {
                f.call(self.cu_cells_copy_fn(), &[src.into(), dst.into(), n.into()]);
            }
            Gpu::Apple => {
                f.call(self.host_cells_copy_fn(), &[src.into(), dst.into(), n.into()]);
            }
            Gpu::Scripted => {}
        }
        let (i64t, ids) = (self.i64t(), self.kv_ids(f));
        f.for_range(f.i64(0), n, |f, o, _| {
            let v = f.load_i64(f.elem(i64t, ids, f.add(src, o)));
            f.store(f.elem(i64t, ids, f.add(dst, o)), v);
        });
    }

    /// Purpose: This function turns the keys of `n` cells from physical cell
    /// `cell` by `delta` positions.
    fn kv_rope(
        &self,
        f: &F<'_, 'ctx>,
        cell: IntValue<'ctx>,
        n: IntValue<'ctx>,
        delta: IntValue<'ctx>,
    ) {
        let fun = match self.plan().gpu {
            Gpu::Nvidia => self.cu_rope_fn(),
            Gpu::Apple => self.host_rope_fn(),
            Gpu::Scripted => return,
        };
        f.call(fun, &[cell.into(), n.into(), delta.into()]);
    }

    /// Purpose: This function returns `jade.infer.kv.slide(slot, keep, drop)
    /// -> int`: sequence `slot` drops at least `drop` cells after its first
    /// `keep`, a whole number of pages or everything after `keep`, and gives
    /// how many it dropped; 0 when it could not, and the prelude reads the
    /// rest again instead. Called with the lock held, between steps.
    pub(super) fn kv_slide_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.kv.slide", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (slot, keep, drop) = (f.param_int(0), f.param_int(1), f.param_int(2));
            if !cx.kv_can_slide() {
                f.ret(f.i64(0));
                return;
            }
            // Its cells move in place, so a slide cut short leaves every page of it.
            let pages = f.load_i64(cx.kv_word(f, slot, NPAGES));
            f.for_range(f.i64(0), pages, |f, i, _| {
                cx.record_touch(f, f.load_i64(cx.kv_page_at(f, slot, i)));
            });
            let page = cx.plan().page;
            let held = cx.kv_get(f, slot, SeqWord::Len);
            let fits = f.and(
                f.sge(keep, f.i64(0)),
                f.and(f.sgt(drop, f.i64(0)), f.sge(held, f.add(keep, drop))),
            );
            f.if_(f.not(fits), |f| f.ret(f.i64(0)));
            // Its pages in the swap file come back to the pool first. A reply under
            // way slides, so it may take another's pages.
            f.store(cx.kv_takes(), f.i64(1));
            let rc = f.call_int(cx.kv_promote_fn(), &[slot.into()]);
            f.if_(f.ne(rc, f.i64(0)), |f| f.ret(f.i64(0)));
            if cx.kv_copies_ahead() {
                cx.kv_part_from(f, slot, f.i64(0));
            }
            let min = |f: &F<'_, 'ctx>, x: IntValue<'ctx>, y: IntValue<'ctx>| {
                f.select_int(f.slt(x, y), x, y)
            };
            let up = f.mul(f.udiv(f.add(drop, f.i64(page - 1)), f.i64(page)), f.i64(page));
            let r = min(f, up, f.sub(held, keep));
            let left = f.sub(held, r);
            let pages_of = |f: &F<'_, 'ctx>, cells: IntValue<'ctx>| {
                f.udiv(f.add(cells, f.i64(page - 1)), f.i64(page))
            };
            let pure = cx.kv_get(f, slot, SeqWord::Pure);
            let pinned = cx.kv_get(f, slot, SeqWord::Pinned);
            let finish = |f: &F<'_, 'ctx>| {
                cx.kv_set(f, slot, SeqWord::Len, left);
                cx.kv_set(f, slot, SeqWord::Pure, min(f, pure, keep));
                cx.kv_set(f, slot, SeqWord::Pinned, min(f, pinned, keep));
                f.call(cx.kv_release_fn(), &[slot.into(), pages_of(f, left).into()]);
            };
            // Nothing after the drop: the sequence ends at `keep`.
            f.if_(f.eq(left, keep), |f| {
                finish(f);
                f.ret(r);
            });
            let kp = f.udiv(keep, f.i64(page));
            let off = f.urem(keep, f.i64(page));
            let gone = f.udiv(r, f.i64(page));
            let np_at = cx.kv_word(f, slot, NPAGES);
            let np = f.load_i64(np_at);
            let refs = cx.kv_refs(f);
            // Its pages from the first one it keeps after the drop are written:
            // one another sequence lists is copied first.
            f.for_range(f.add(kp, gone), np, |f, i, _| {
                let at = cx.kv_page_at(f, slot, i);
                let e = f.load_i64(at);
                let r_at = f.elem(i64t, refs, e);
                f.if_(f.sgt(f.load_i64(r_at), f.i64(1)), |f| {
                    let n = f.call_int(cx.kv_page_fn(), &[slot.into()]);
                    // Making room may have let the other sequence go, and the
                    // page is this one's alone: no copy, and `n` stays free.
                    f.if_(f.sgt(f.load_i64(r_at), f.i64(1)), |f| {
                        f.if_(f.slt(n, f.i64(0)), |f| f.ret(f.i64(0)));
                        let (from, to) = (f.mul(e, f.i64(page)), f.mul(n, f.i64(page)));
                        cx.kv_copy_cells(f, from, to, f.i64(page));
                        f.store(r_at, f.sub(f.load_i64(r_at), f.i64(1)));
                        f.store(f.elem(i64t, refs, n), f.i64(1));
                        f.store(at, n);
                    });
                });
            });
            // The cells of `keep`'s page before it join the page that follows.
            f.if_(f.ne(off, f.i64(0)), |f| {
                let a = cx.kv_page(f, slot, kp);
                let b = cx.kv_page(f, slot, f.add(kp, gone));
                cx.kv_copy_cells(f, f.mul(a, f.i64(page)), f.mul(b, f.i64(page)), off);
            });
            // The dropped pages leave the table, and the rest move up.
            f.for_range(kp, f.add(kp, gone), |f, i, _| {
                let r_at = f.elem(i64t, refs, cx.kv_page(f, slot, i));
                f.store(r_at, f.sub(f.load_i64(r_at), f.i64(1)));
            });
            f.for_range(f.add(kp, gone), np, |f, i, _| {
                let e = cx.kv_page(f, slot, i);
                f.store(cx.kv_page_at(f, slot, f.sub(i, gone)), e);
            });
            f.store(np_at, f.sub(np, gone));
            finish(f);
            // The keys after `keep` turn back by the cells dropped, a page's
            // run at a time.
            let l = f.var(keep);
            f.while_(
                |f| f.slt(f.load_i64(l), left),
                |f, _| {
                    let at = f.load_i64(l);
                    let n = min(f, f.sub(f.i64(page), f.urem(at, f.i64(page))), f.sub(left, at));
                    cx.kv_rope(f, cx.kv_phys(f, slot, at), n, f.sub(f.i64(0), r));
                    f.store(l, f.add(at, n));
                },
            );
            f.ret(r);
        })
    }
}
