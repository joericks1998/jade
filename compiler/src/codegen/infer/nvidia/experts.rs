//! A mixture of experts' VRAM slots on NVIDIA, kept by how often tokens pick
//! each expert.
//!
//! dovata keeps an offloaded MoE expert tensor whole in host memory and leaves
//! VRAM free for the program to keep `slots` of its experts in
//! (`infer::plan::ExpertTensor`, `design/dovata-vram-cache.md`). At setup the
//! program allocates the slots, fills each tensor's with the first experts of
//! its layer's order, and builds a table of where every expert is, slot or host
//! memory, which the expert matmuls read through. After every prompt step and
//! every [`RERANK_EVERY`] steps of one token it re-ranks: each layer's scores
//! decay by half every [`HALF_LIFE`] tokens and gain the picks the step's
//! kernels counted, and while the best expert outside the slots scores clearly
//! more than the worst inside, it takes that one's slot, in every tensor of the
//! layer at once. The copies and the table go on the step's stream, so the next
//! step reads the new table, and a token is still one CUDA graph. An expert not
//! in a slot is read over PCIe where it is.

use inkwell::FloatPredicate;
use inkwell::module::Linkage;
use inkwell::values::{FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};

/// Steps of one token between re-rankings.
pub const RERANK_EVERY: i64 = 16;

/// The tokens over which an expert's score halves.
pub const HALF_LIFE: f64 = 256.0;

/// The most experts one layer may move into its slots in a re-ranking after a
/// step of one token, so a reply's steps never wait on much copying; after a
/// prompt step, any number.
pub const MOVES_PER_LAYER: i64 = 2;

/// How much more the best expert outside a layer's slots must score than the
/// worst inside to take its slot: this many picks, or this share of the worst's
/// score when that is more, so two experts of about the same use do not trade
/// places back and forth.
const MARGIN_PICKS: f64 = 2.0;
const MARGIN_SHARE: f64 = 0.25;

/// The words of each tensor's row in the constant table: its layer's row,
/// where its table starts, the bytes of an expert, where its slots start in the
/// slots' allocation, its host region and offset, its slots and its experts.
const WORDS: i64 = 8;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function says whether the plan has expert tensors whose
    /// experts the program keeps in slots.
    pub(super) fn cu_has_slots(&self) -> bool {
        !self.plan().expert_tensors.is_empty()
    }

    /// Purpose: This function gives the slots' places: where each tensor's
    /// start in the one allocation, 256-byte aligned, and the allocation's
    /// size.
    fn cu_slot_offsets(&self) -> (Vec<i64>, i64) {
        let mut at = 0i64;
        let offs = self
            .plan()
            .expert_tensors
            .iter()
            .map(|t| {
                let o = at;
                at += (t.slots * t.stride + 255) / 256 * 256;
                o
            })
            .collect();
        (offs, at.max(256))
    }

    /// Purpose: This function gives a constant global of i64s, made once.
    fn cu_const_words(&self, name: &str, words: &[i64]) -> PointerValue<'ctx> {
        if let Some(g) = self.module.get_global(name) {
            return g.as_pointer_value();
        }
        let vals: Vec<_> = words.iter().map(|w| self.i64t().const_int(*w as u64, true)).collect();
        let arr = self.i64t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function gives the tensors' constant table, [`WORDS`] a
    /// tensor, and every tensor's starting order at its table's places.
    fn cu_expert_consts(&self) -> (PointerValue<'ctx>, PointerValue<'ctx>) {
        let (offs, _) = self.cu_slot_offsets();
        let ts = &self.plan().expert_tensors;
        let mut words = Vec::new();
        let mut order = Vec::new();
        for (t, o) in ts.iter().zip(offs) {
            words.extend([t.row, t.table, t.stride, o, t.host.region, t.host.offset, t.slots, t.n]);
            order.extend(t.order.iter().copied());
        }
        (
            self.cu_const_words("jade.cu.ex.tensors", &words),
            self.cu_const_words("jade.cu.ex.order", &order),
        )
    }

    /// The layers whose picks are counted, their experts, and the most slots
    /// any tensor has.
    fn cu_ex_shape(&self) -> (i64, i64, i64) {
        let (rows, experts) = self.plan().expert_picks;
        let slots = self.plan().expert_tensors.iter().map(|t| t.slots).max().unwrap_or(0);
        (rows, experts, slots.max(1))
    }

    /// Purpose: This function emits the expert slots' setup, in the model's
    /// setup once its regions are open and its stream made: it allocates the
    /// slots, copies each tensor's first experts in, builds the table of where
    /// every expert is, keeps a copy of it on the host for re-ranking, and
    /// fills each layer's state, which expert is in which slot.
    pub(super) fn cu_experts_setup(&self, f: &F<'_, 'ctx>, stream: PointerValue<'ctx>) {
        if !self.cu_has_slots() {
            return;
        }
        let i64t = self.i64t();
        let ts = &self.plan().expert_tensors;
        let n_tables: i64 = ts.iter().map(|t| t.n).sum();
        let (_, bytes) = self.cu_slot_offsets();
        let (rows, experts, max_slots) = self.cu_ex_shape();
        let (consts, order) = self.cu_expert_consts();
        let slots = f.var(f.i64(0));
        self.cu_check(
            f,
            "cuMemAlloc_v2",
            &[slots.into(), f.i64(bytes).into()],
            "VRAM for the experts kept there could not be allocated: ",
        );
        let slots = f.load_i64(slots);
        f.store(self.infer_global("jade.cu.ex.slots", Slot::Word(0)), slots);
        let table = f.call_ptr(self.libc("malloc"), &[f.i64(n_tables * 8).into()]);
        f.store(self.infer_global("jade.cu.ex.host_table", Slot::Ptr), table);
        let slot_of =
            self.infer_global("jade.cu.ex.slot_of", Slot::Words((rows * experts).max(1) as u32));
        let in_slot =
            self.infer_global("jade.cu.ex.in_slot", Slot::Words((rows * max_slots).max(1) as u32));
        f.for_range(f.i64(0), f.i64(rows * experts), |f, i, _| {
            f.store(f.elem(i64t, slot_of, i), f.i64(-1));
        });
        f.for_range(f.i64(0), f.i64(ts.len() as i64), |f, t, _| {
            let w =
                |k: i64| f.load_i64(f.elem(i64t, consts, f.add(f.mul(t, f.i64(WORDS)), f.i64(k))));
            let (row, first, stride, off, n, count) = (w(0), w(1), w(2), w(3), w(7), w(6));
            let host = self.cu_ex_host(f, w(4), w(5));
            f.for_range(f.i64(0), n, |f, id, _| {
                f.store(f.elem(i64t, table, f.add(first, id)), f.add(host, f.mul(id, stride)));
            });
            f.for_range(f.i64(0), count, |f, r, _| {
                let id = f.load_i64(f.elem(i64t, order, f.add(first, r)));
                let dst = f.add(f.add(slots, off), f.mul(r, stride));
                self.cu_check(
                    f,
                    "cuMemcpyDtoDAsync_v2",
                    &[
                        dst.into(),
                        f.add(host, f.mul(id, stride)).into(),
                        stride.into(),
                        stream.into(),
                    ],
                    "an expert could not be copied into VRAM: ",
                );
                f.store(f.elem(i64t, table, f.add(first, id)), dst);
                f.if_(f.sge(row, f.i64(0)), |f| {
                    f.store(f.elem(i64t, slot_of, f.add(f.mul(row, f.i64(experts)), id)), r);
                    f.store(f.elem(i64t, in_slot, f.add(f.mul(row, f.i64(max_slots)), r)), id);
                });
            });
        });
        let dev = f.var(f.i64(0));
        self.cu_check(
            f,
            "cuMemAlloc_v2",
            &[dev.into(), f.i64(n_tables * 8).into()],
            "VRAM for where the experts are could not be allocated: ",
        );
        self.cu_check(
            f,
            "cuMemcpyHtoD_v2",
            &[f.load_i64(dev).into(), table.into(), f.i64(n_tables * 8).into()],
            "where the experts are could not be copied to the GPU: ",
        );
        f.store(self.infer_global("jade.cu.expert_addrs", Slot::Word(0)), f.load_i64(dev));
        self.cu_check(
            f,
            "cuStreamSynchronize",
            &[stream.into()],
            "the experts could not be copied into VRAM: ",
        );
    }

    /// Purpose: This function gives the device address of a host region's
    /// byte `offset`.
    fn cu_ex_host(
        &self,
        f: &F<'_, 'ctx>,
        region: IntValue<'ctx>,
        offset: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let base = f.load_ptr(f.elem(self.ptrt(), self.infer_regions("base"), region));
        f.add(f.b.build_ptr_to_int(base, self.i64t(), "").expect("positioned"), offset)
    }

    /// Purpose: This function emits what follows a step of `n` tokens, before
    /// the step function returns: a re-ranking after a prompt step, and after
    /// every [`RERANK_EVERY`] steps of one token. Called with the lock held,
    /// once the step has finished.
    pub(super) fn cu_after_step(&self, f: &F<'_, 'ctx>, n: IntValue<'ctx>) {
        if !self.cu_has_slots() || self.plan().expert_picks.0 == 0 {
            return;
        }
        let steps = self.infer_global("jade.cu.ex.steps", Slot::Word(0));
        let tokens = self.infer_global("jade.cu.ex.tokens", Slot::Word(0));
        f.store(tokens, f.add(f.load_i64(tokens), n));
        let one = f.eq(n, f.i64(1));
        f.store(steps, f.add(f.load_i64(steps), f.select_int(one, f.i64(1), f.i64(0))));
        let due = f.or(f.not(one), f.sge(f.load_i64(steps), f.i64(RERANK_EVERY)));
        f.if_(due, |f| {
            let limit = f.select_int(one, f.i64(MOVES_PER_LAYER), f.i64(i64::MAX));
            f.call(self.cu_rerank_fn(), &[f.load_i64(tokens).into(), limit.into()]);
            f.store(tokens, f.i64(0));
            f.store(steps, f.i64(0));
        });
    }

    /// Purpose: This function returns `jade.cu.rerank(tokens, limit)`: it reads
    /// the pick counts, decays each expert's score by the `tokens` since the
    /// last re-ranking and adds its new picks, and moves up to `limit` experts
    /// of each layer into its slots, the best outside for the worst inside
    /// while the best scores clearly more, copying each into the slot in every
    /// tensor of the layer and pointing the table at it, and the expert it
    /// replaces back at host memory. The copies and the table go on the step's
    /// stream, ahead of the next step.
    fn cu_rerank_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.cu.rerank", None, &[i64t.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (tokens, limit) = (f.param_int(0), f.param_int(1));
            let (rows, experts, max_slots) = cx.cu_ex_shape();
            let ts = &cx.plan().expert_tensors;
            let n_tables: i64 = ts.iter().map(|t| t.n).sum();
            let (consts, _) = cx.cu_expert_consts();
            let row_slots: Vec<i64> =
                (0..rows).map(|r| ts.iter().find(|t| t.row == r).map_or(0, |t| t.slots)).collect();
            let row_slots = cx.cu_const_words("jade.cu.ex.row_slots", &row_slots);
            let counts = cx
                .infer_global("jade.cu.ex.counts", Slot::Words(((rows * experts) / 2 + 1) as u32));
            let last = cx.infer_global("jade.cu.ex.last", Slot::Words((rows * experts) as u32));
            let score = cx.infer_global("jade.cu.ex.score", Slot::Words((rows * experts) as u32));
            let slot_of =
                cx.infer_global("jade.cu.ex.slot_of", Slot::Words((rows * experts).max(1) as u32));
            let in_slot = cx
                .infer_global("jade.cu.ex.in_slot", Slot::Words((rows * max_slots).max(1) as u32));
            let table = f.load_ptr(cx.infer_global("jade.cu.ex.host_table", Slot::Ptr));
            let slots = f.load_i64(cx.infer_global("jade.cu.ex.slots", Slot::Word(0)));
            let stream = f.load_ptr(cx.infer_global("jade.cu.stream", Slot::Ptr));
            f.if_(f.eq(cx.cu_read_picks(f, counts), f.i64(0)), |f| f.ret_void());
            // Each token's decay: a half every HALF_LIFE tokens.
            let per_token = 0.5f64.powf(1.0 / HALF_LIFE);
            let decay = f.var(f.f64(1.0));
            f.for_range(f.i64(0), tokens, |f, _, _| {
                f.store(decay, f.fmul(f.load_f64(decay), f.f64(per_token)))
            });
            let decay = f.load_f64(decay);
            let changed = f.var(f.i64(0));
            let fslot = |f: &F<'_, 'ctx>, p: PointerValue<'ctx>, i: IntValue<'ctx>| {
                f.load_f64(f.elem(i64t, p, i))
            };
            f.for_range(f.i64(0), f.i64(rows), |f, row, _| {
                let base = f.mul(row, f.i64(experts));
                f.for_range(f.i64(0), f.i64(experts), |f, e, _| {
                    let i = f.add(base, e);
                    let c = f.sext(f.load_i32(f.elem(cx.i32t(), counts, i)), i64t);
                    let picked = f.sub(c, f.load_i64(f.elem(i64t, last, i)));
                    f.store(f.elem(i64t, last, i), c);
                    let s = f.fadd(f.fmul(fslot(f, score, i), decay), f.itof(picked));
                    f.store(f.elem(i64t, score, i), s);
                });
                let n_slots = f.load_i64(f.elem(i64t, row_slots, row));
                let sbase = f.mul(row, f.i64(max_slots));
                let moves = f.var(f.i64(0));
                let go = f.var(f.i64(1));
                f.while_(
                    |f| f.and(f.ne(f.load_i64(go), f.i64(0)), f.slt(f.load_i64(moves), limit)),
                    |f, _| {
                        // The best expert outside the slots, the worst inside.
                        let best = f.var(f.i64(-1));
                        let best_s = f.var(f.f64(f64::NEG_INFINITY));
                        f.for_range(f.i64(0), f.i64(experts), |f, e, _| {
                            let i = f.add(base, e);
                            let out = f.slt(f.load_i64(f.elem(i64t, slot_of, i)), f.i64(0));
                            let s = fslot(f, score, i);
                            f.if_(
                                f.and(out, f.fcmp(FloatPredicate::OGT, s, f.load_f64(best_s))),
                                |f| {
                                    f.store(best, e);
                                    f.store(best_s, s);
                                },
                            );
                        });
                        let worst = f.var(f.i64(-1));
                        let worst_s = f.var(f.f64(f64::INFINITY));
                        f.for_range(f.i64(0), n_slots, |f, r, _| {
                            let e = f.load_i64(f.elem(i64t, in_slot, f.add(sbase, r)));
                            let s = fslot(f, score, f.add(base, e));
                            f.if_(f.fcmp(FloatPredicate::OLT, s, f.load_f64(worst_s)), |f| {
                                f.store(worst, r);
                                f.store(worst_s, s);
                            });
                        });
                        let ws = f.load_f64(worst_s);
                        let margin = f.fmul(ws, f.f64(MARGIN_SHARE));
                        let margin = f.select(
                            f.fcmp(FloatPredicate::OGT, margin, f.f64(MARGIN_PICKS)),
                            margin,
                            f.f64(MARGIN_PICKS),
                        );
                        let wins = f.fcmp(
                            FloatPredicate::OGT,
                            f.load_f64(best_s),
                            f.fadd(ws, margin.into_float_value()),
                        );
                        let can = f.and(
                            f.and(
                                f.sge(f.load_i64(best), f.i64(0)),
                                f.sge(f.load_i64(worst), f.i64(0)),
                            ),
                            wins,
                        );
                        f.if_else(
                            can,
                            |f| {
                                let (e, r) = (f.load_i64(best), f.load_i64(worst));
                                let victim = f.load_i64(f.elem(i64t, in_slot, f.add(sbase, r)));
                                // Into slot r of every tensor of the layer.
                                f.for_range(f.i64(0), f.i64(ts.len() as i64), |f, t, _| {
                                    let w = |k: i64| {
                                        f.load_i64(f.elem(
                                            i64t,
                                            consts,
                                            f.add(f.mul(t, f.i64(WORDS)), f.i64(k)),
                                        ))
                                    };
                                    f.if_(f.eq(w(0), row), |f| {
                                        let (first, stride, off) = (w(1), w(2), w(3));
                                        let host = cx.cu_ex_host(f, w(4), w(5));
                                        let dst = f.add(f.add(slots, off), f.mul(r, stride));
                                        cx.cu_check(
                                            f,
                                            "cuMemcpyDtoDAsync_v2",
                                            &[
                                                dst.into(),
                                                f.add(host, f.mul(e, stride)).into(),
                                                stride.into(),
                                                stream.into(),
                                            ],
                                            "an expert could not be copied into VRAM: ",
                                        );
                                        f.store(f.elem(i64t, table, f.add(first, e)), dst);
                                        f.store(
                                            f.elem(i64t, table, f.add(first, victim)),
                                            f.add(host, f.mul(victim, stride)),
                                        );
                                    });
                                });
                                f.store(f.elem(i64t, slot_of, f.add(base, victim)), f.i64(-1));
                                f.store(f.elem(i64t, slot_of, f.add(base, e)), r);
                                f.store(f.elem(i64t, in_slot, f.add(sbase, r)), e);
                                f.store(moves, f.add(f.load_i64(moves), f.i64(1)));
                                f.store(changed, f.i64(1));
                            },
                            |f| f.store(go, f.i64(0)),
                        );
                    },
                );
            });
            f.if_(f.ne(f.load_i64(changed), f.i64(0)), |f| {
                let dev = f.load_i64(cx.infer_global("jade.cu.expert_addrs", Slot::Word(0)));
                cx.cu_check(
                    f,
                    "cuMemcpyHtoDAsync_v2",
                    &[dev.into(), table.into(), f.i64(n_tables * 8).into(), stream.into()],
                    "where the experts are could not be copied to the GPU: ",
                );
            });
            f.ret_void();
        })
    }
}
