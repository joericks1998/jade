//! A mixture of experts' pages of VRAM on NVIDIA, filled as tokens pick experts.
//!
//! dovata keeps an offloaded MoE expert tensor whole in host memory, and holds one region
//! of VRAM, the plan's expert pool (`dovata::memplan::ExpertPool`), with pages for some of
//! each layer's experts and the tables that say which. It fills the pages as the model is
//! added, and what a program pages in stays for the next one, since the tables are in the
//! region too. See `design/dovata-vram-cache.md`.
//!
//! A step of one token does it all on the GPU, inside its CUDA graph: before a layer's
//! first expert matmul `k_expert_swap` gives every expert the token picked a page, and
//! `k_expert_fetch` copies in those that had none. The matmuls then read them through a
//! table of addresses, which is the program's own, since the region is at another address
//! in each program. A layer's list of pages to fill is cleared as the step ends, so one a
//! killed program left is filled by the next step.
//!
//! A step of more than one token picks most of a layer's experts, so it stages: before a
//! layer's first expert matmul it copies every expert of the layer not in a page into a
//! staging buffer with the copy engine, whole experts on 64 KB, and reads them through a
//! second table that points there. Two buffers take turns, even layers and odd: the copies
//! for layer l + 2 go on a stream of their own once layer l's last expert matmul is done
//! with the buffer, so they run while the layers between compute, and events order the two
//! streams. It leaves the pages as they are.

use inkwell::module::Linkage;
use inkwell::values::{IntValue, PointerValue};

use super::kernels::pool;
use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::{STAGE_ALIGN, align_to};

/// The words of each tensor's row in the constant table: its layer, where its table
/// starts, the bytes of an expert, where they go in a page, its host region and offset,
/// its experts, and where its experts not in pages start in its layer's staging buffer.
const WORDS: i64 = 8;

/// The words of each layer's row in a constant table: its experts, its pages, where they
/// start, a page's bytes, and where its tables start, all in the pool's region.
const LAYER_WORDS: i64 = 5;

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function says whether the plan has expert tensors whose
    /// experts are paged in and out of VRAM.
    pub(super) fn cu_pages_experts(&self) -> bool {
        !self.plan().expert_tensors.is_empty()
    }

    /// Purpose: This function gives a constant global of i64s, made once.
    fn cu_const_words(&self, name: &str, words: &[i64]) -> PointerValue<'ctx> {
        let name = &self.scoped(name);
        let name = name.as_str();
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

    /// Purpose: This function gives the tensors' constant table, [`WORDS`] a tensor.
    fn cu_expert_consts(&self) -> PointerValue<'ctx> {
        let mut words = Vec::new();
        let mut staged: std::collections::HashMap<i64, i64> = std::collections::HashMap::new();
        for t in &self.plan().expert_tensors {
            let at = staged.entry(t.row).or_default();
            let stage = *at;
            *at += (t.n - t.pages) * align_to(t.stride, STAGE_ALIGN);
            let host = [t.host.region, t.host.offset];
            words.extend([t.row, t.table, t.stride, t.page_at, host[0], host[1], t.n, stage]);
        }
        self.cu_const_words("jade.cu.ex.tensors", &words)
    }

    /// Purpose: This function gives the layers' constant table, [`LAYER_WORDS`] a layer.
    fn cu_layer_consts(&self) -> PointerValue<'ctx> {
        let layers = self.cu_pool().layers;
        let words: Vec<i64> = layers
            .iter()
            .flat_map(|l| {
                [
                    l.experts.into(),
                    l.pages.into(),
                    l.at as i64,
                    l.page_bytes as i64,
                    l.tables as i64,
                ]
            })
            .collect();
        self.cu_const_words("jade.cu.ex.layers", &words)
    }

    /// Purpose: This function gives the plan's expert pool.
    fn cu_pool(&self) -> dovata::memplan::ExpertPool {
        self.plan().expert_pool.clone().expect("a plan with paged experts has their pool")
    }

    /// Purpose: This function gives the device address of byte `offset` of the pool.
    fn cu_pool_at(&self, f: &F<'_, 'ctx>, offset: IntValue<'ctx>) -> IntValue<'ctx> {
        self.cu_ex_host(f, f.i64(i64::from(self.cu_pool().region)), offset)
    }

    /// Purpose: This function says whether a step of more than one token stages experts:
    /// whenever they are paged.
    pub(super) fn cu_stages(&self) -> bool {
        self.cu_pages_experts()
    }

    /// The addresses in all the tensors' tables.
    fn cu_table_len(&self) -> i64 {
        self.plan().expert_tensors.iter().map(|t| t.n).sum()
    }

    /// Purpose: This function emits the paged experts' setup, in the model's setup once its
    /// regions are open: the tables of addresses, where each layer's pool is, which the
    /// kernels read, and what staging needs. The pages are dovata's and full already.
    pub(super) fn cu_experts_setup(&self, f: &F<'_, 'ctx>) {
        if !self.cu_pages_experts() {
            return;
        }
        let bytes = f.i64(self.cu_table_len() * 8);
        for table in ["jade.cu.expert_addrs", "jade.cu.ex.prompt_addrs"] {
            let dev = f.var(f.i64(0));
            self.cu_check(
                f,
                "cuMemAlloc_v2",
                &[dev.into(), bytes.into()],
                "VRAM for where the experts are could not be allocated: ",
            );
            f.store(self.infer_global(table, Slot::Word(0)), f.load_i64(dev));
        }
        let ptable = f.call_ptr(self.libc("malloc"), &[bytes.into()]);
        f.store(self.infer_global("jade.cu.ex.host_ptable", Slot::Ptr), ptable);
        self.cu_pool_places(f);
        // The two staging buffers, a stream for their copies, and the events that order
        // it with the step's.
        let stage = self.infer_global("jade.cu.ex.stage", Slot::Words(2));
        for (i, at) in self.cu_pool().stages.into_iter().enumerate() {
            let at = self.cu_pool_at(f, f.i64(at as i64));
            f.store(f.elem(self.i64t(), stage, f.i64(i as i64)), at);
        }
        let copy = f.var(f.null());
        self.cu_check(
            f,
            "cuStreamCreate",
            &[copy.into(), f.i32(1).into()],
            "a stream to stage the experts on could not be made: ",
        );
        f.store(self.infer_global("jade.cu.ex.copy", Slot::Ptr), f.load_ptr(copy));
        let events = self.infer_global("jade.cu.ex.events", Slot::Ptrs(4));
        for i in 0..4 {
            let ev = f.var(f.null());
            // CU_EVENT_DISABLE_TIMING.
            self.cu_check(
                f,
                "cuEventCreate",
                &[ev.into(), f.i32(2).into()],
                "an event to stage the experts by could not be made: ",
            );
            f.store(f.elem(self.ptrt(), events, f.i64(i)), f.load_ptr(ev));
        }
    }

    /// Purpose: This function writes where each layer of the pool is for the kernels, the
    /// words of [`pool`] a layer, with this program's addresses, and copies them to VRAM.
    fn cu_pool_places(&self, f: &F<'_, 'ctx>) {
        let i64t = self.i64t();
        let layout = self.cu_pool();
        let addrs = f.load_i64(self.infer_global("jade.cu.expert_addrs", Slot::Word(0)));
        let bytes = f.i64(layout.layers.len() as i64 * pool::WORDS * 8);
        let host = f.call_ptr(self.libc("malloc"), &[bytes.into()]);
        for (row, l) in layout.layers.iter().enumerate() {
            let row = row as i64;
            let put = |f: &F<'_, 'ctx>, word: i64, v: IntValue<'ctx>| {
                f.store(f.elem(i64t, host, f.i64(row * pool::WORDS + word)), v);
            };
            let tensors: Vec<_> =
                self.plan().expert_tensors.iter().filter(|t| t.row == row).cloned().collect();
            put(f, pool::EXPERTS, f.i64(l.experts.into()));
            put(f, pool::PAGES, f.i64(l.pages.into()));
            put(f, pool::POPULAR, f.i64(l.popular().into()));
            put(f, pool::TABLES, self.cu_pool_at(f, f.i64(l.tables as i64)));
            put(f, pool::PENDING, self.cu_pool_at(f, f.i64(layout.pending as i64 + 4 * row)));
            put(f, pool::AT, self.cu_pool_at(f, f.i64(l.at as i64)));
            put(f, pool::PAGE_BYTES, f.i64(l.page_bytes as i64));
            put(f, pool::TENSORS, f.i64(tensors.len() as i64));
            put(f, pool::IN_PAGE, f.i64(l.in_page() as i64));
            put(f, pool::LAST, f.i64(l.last() as i64));
            put(f, pool::SCORES, f.i64(l.scores() as i64));
            for (i, t) in tensors.iter().enumerate() {
                let first = pool::FIRST_TENSOR + i as i64 * pool::TENSOR_WORDS;
                put(f, first, self.cu_dev(f, t.host));
                put(f, first + 1, f.i64(t.stride));
                put(f, first + 2, f.i64(t.page_at));
                put(f, first + 3, f.add(addrs, f.i64(t.table * 8)));
            }
        }
        let dev = f.var(f.i64(0));
        self.cu_check(
            f,
            "cuMemAlloc_v2",
            &[dev.into(), bytes.into()],
            "VRAM for where the experts' pages are could not be allocated: ",
        );
        self.cu_check(
            f,
            "cuMemcpyHtoD_v2",
            &[f.load_i64(dev).into(), host.into(), bytes.into()],
            "where the experts' pages are could not be copied to the GPU: ",
        );
        f.call(self.libc("free"), &[host.into()]);
        f.store(self.infer_global("jade.cu.ex.places", Slot::Word(0)), f.load_i64(dev));
    }

    /// Purpose: This function gives the device address of where layer `row` of the pool
    /// is, int 2 of `k_expert_swap` and `k_expert_fetch`.
    pub(super) fn cu_pool_place(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>) -> IntValue<'ctx> {
        let places = f.load_i64(self.infer_global("jade.cu.ex.places", Slot::Word(0)));
        f.add(places, f.mul(row, f.i64(pool::WORDS * 8)))
    }

    /// Purpose: This function clears every layer's count of pages to fill, on `stream`,
    /// once those before it there are full.
    pub(super) fn cu_pool_filled(
        &self,
        f: &F<'_, 'ctx>,
        stream: PointerValue<'ctx>,
    ) -> IntValue<'ctx> {
        let layout = self.cu_pool();
        let at = self.cu_pool_at(f, f.i64(layout.pending as i64));
        let n = f.i64(layout.layers.len() as i64);
        self.cu_call(f, "cuMemsetD32Async", &[at.into(), f.i32(0).into(), n.into(), stream.into()])
    }

    /// Purpose: This function readies a step of more than one token, before anything of it
    /// runs: it reads what is in the pool's pages, which another program may have changed,
    /// fills those a program that was killed left to fill, and writes the table the step
    /// reads its experts through.
    pub(super) fn cu_prompt_experts(&self, f: &F<'_, 'ctx>, stream: PointerValue<'ctx>) {
        let (i32t, i64t) = (self.i32t(), self.i64t());
        let layout = self.cu_pool();
        let last = layout.layers.last().expect("a pool has layers");
        let (start, end) = (layout.pending as i64, (last.tables + 4 * last.words()) as i64);
        let most = layout.layers.iter().map(|l| i64::from(l.experts)).max().unwrap_or(1);
        let rows = layout.layers.len() as i64;
        let name = "jade.cu.ex.tables";
        let held = self.infer_global(name, Slot::Ptr);
        f.if_(f.is_null(f.load_ptr(held)), |f| {
            let made = f.call_ptr(self.libc("malloc"), &[f.i64(end - start).into()]);
            f.store(held, made);
        });
        let tables = f.load_ptr(held);
        self.cu_check(
            f,
            "cuMemcpyDtoH_v2",
            &[tables.into(), self.cu_pool_at(f, f.i64(start)).into(), f.i64(end - start).into()],
            "which experts are in VRAM could not be read from the GPU: ",
        );
        let page_of = self.infer_global("jade.cu.ex.page_of", Slot::Words((rows * most) as u32));
        f.for_range(f.i64(0), f.i64(rows * most), |f, i, _| {
            f.store(f.elem(i64t, page_of, i), f.i64(-1));
        });
        let layers = self.cu_layer_consts();
        let left = f.var(f.i64(0));
        f.for_range(f.i64(0), f.i64(rows), |f, row, _| {
            let of = |k: i64| {
                f.load_i64(f.elem(i64t, layers, f.add(f.mul(row, f.i64(LAYER_WORDS)), f.i64(k))))
            };
            let pages = of(1);
            let own = f.at(tables, f.sub(of(4), f.i64(start)));
            let word =
                |f: &F<'_, 'ctx>, i: IntValue<'ctx>| f.sext(f.load_i32(f.elem(i32t, own, i)), i64t);
            let in_page = f.add(f.i64(1), pages);
            f.for_range(f.i64(0), pages, |f, p, _| {
                let e = word(f, f.add(in_page, p));
                f.store(f.elem(i64t, page_of, f.add(f.mul(row, f.i64(most)), e)), p);
            });
            let pending = f.sext(f.load_i32(f.elem(i32t, tables, row)), i64t);
            f.for_range(f.i64(0), pending, |f, i, _| {
                let p = word(f, f.add(f.i64(1), i));
                self.cu_fill_page(f, row, p, word(f, f.add(in_page, p)), stream);
                f.store(left, f.i64(1));
            });
        });
        f.if_(f.ne(f.load_i64(left), f.i64(0)), |f| {
            let r = self.cu_pool_filled(f, stream);
            f.if_(f.ne(r, f.i32(0)), |f| {
                self.cu_fail(f, "the experts' pages could not be marked full: ", r);
            });
        });
        self.cu_prompt_table(f, stream);
    }

    /// Purpose: This function copies expert `e` of layer `row` into page `p`, in every
    /// tensor of the layer, on `stream`.
    fn cu_fill_page(
        &self,
        f: &F<'_, 'ctx>,
        row: IntValue<'ctx>,
        p: IntValue<'ctx>,
        e: IntValue<'ctx>,
        stream: PointerValue<'ctx>,
    ) {
        self.cu_layer_tensors(f, row, |f, w| {
            let from = f.add(self.cu_ex_host(f, w(f, 4), w(f, 5)), f.mul(e, w(f, 2)));
            let to = f.add(self.cu_page(f, row, p), w(f, 3));
            self.cu_check(
                f,
                "cuMemcpyDtoDAsync_v2",
                &[to.into(), from.into(), w(f, 2).into(), stream.into()],
                "an expert could not be copied into VRAM: ",
            );
        });
    }

    /// Purpose: This function gives the device address of page `p` of layer `row`.
    fn cu_page(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>, p: IntValue<'ctx>) -> IntValue<'ctx> {
        let layers = self.cu_layer_consts();
        let of = |k: i64| {
            let at = f.add(f.mul(row, f.i64(LAYER_WORDS)), f.i64(k));
            f.load_i64(f.elem(self.i64t(), layers, at))
        };
        self.cu_pool_at(f, f.add(of(2), f.mul(p, of(3))))
    }

    /// Purpose: This function runs `body` for each expert tensor of layer `row`, with what
    /// reads a word of the tensor's row in the constant table.
    fn cu_layer_tensors(
        &self,
        f: &F<'_, 'ctx>,
        row: IntValue<'ctx>,
        body: impl FnOnce(&F<'_, 'ctx>, &dyn Fn(&F<'_, 'ctx>, i64) -> IntValue<'ctx>),
    ) {
        let consts = self.cu_expert_consts();
        let n = self.plan().expert_tensors.len() as i64;
        f.for_range(f.i64(0), f.i64(n), |f, t, _| {
            let word = |f: &F<'_, 'ctx>, k: i64| {
                f.load_i64(f.elem(self.i64t(), consts, f.add(f.mul(t, f.i64(WORDS)), f.i64(k))))
            };
            f.if_(f.eq(word(f, 0), row), |f| body(f, &word));
        });
    }

    /// Purpose: This function gives the page of expert `e` of layer `row` as
    /// [`Cx::cu_prompt_experts`] last read it, or -1.
    fn cu_page_of(
        &self,
        f: &F<'_, 'ctx>,
        row: IntValue<'ctx>,
        e: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let layers = self.cu_pool().layers;
        let most = layers.iter().map(|l| i64::from(l.experts)).max().unwrap_or(1);
        let words = Slot::Words((layers.len() as i64 * most) as u32);
        let page_of = self.infer_global("jade.cu.ex.page_of", words);
        f.load_i64(f.elem(self.i64t(), page_of, f.add(f.mul(row, f.i64(most)), e)))
    }

    /// Purpose: This function gives where the `i`th expert of a tensor not in a page is
    /// staged, for what reads a word of the tensor's row in the constant table.
    fn cu_staged(
        &self,
        f: &F<'_, 'ctx>,
        row: IntValue<'ctx>,
        (stride, part): (IntValue<'ctx>, IntValue<'ctx>),
        i: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let stage = self.infer_global("jade.cu.ex.stage", Slot::Words(2));
        let buffer = f.load_i64(f.elem(self.i64t(), stage, f.srem(row, f.i64(2))));
        let units = f.sdiv(f.add(stride, f.i64(STAGE_ALIGN - 1)), f.i64(STAGE_ALIGN));
        f.add(f.add(buffer, part), f.mul(i, f.mul(units, f.i64(STAGE_ALIGN))))
    }

    /// Purpose: This function writes the table a step of more than one token
    /// reads its experts through and copies it up on `stream`: an expert in a page is
    /// there, and one not in a page is in its layer's staging buffer, those in id order.
    fn cu_prompt_table(&self, f: &F<'_, 'ctx>, stream: PointerValue<'ctx>) {
        let i64t = self.i64t();
        let ptable = f.load_ptr(self.infer_global("jade.cu.ex.host_ptable", Slot::Ptr));
        f.for_range(f.i64(0), f.i64(self.plan().expert_picks.0), |f, row, _| {
            self.cu_layer_tensors(f, row, |f, w| {
                let cold = f.var(f.i64(0));
                f.for_range(f.i64(0), w(f, 6), |f, e, _| {
                    let at = f.elem(i64t, ptable, f.add(w(f, 1), e));
                    let p = self.cu_page_of(f, row, e);
                    f.if_else(
                        f.slt(p, f.i64(0)),
                        |f| {
                            let i = f.load_i64(cold);
                            f.store(at, self.cu_staged(f, row, (w(f, 2), w(f, 7)), i));
                            f.store(cold, f.add(i, f.i64(1)));
                        },
                        |f| f.store(at, f.add(self.cu_page(f, row, p), w(f, 3))),
                    );
                });
            });
        });
        let pdev = f.load_i64(self.infer_global("jade.cu.ex.prompt_addrs", Slot::Word(0)));
        self.cu_check(
            f,
            "cuMemcpyHtoDAsync_v2",
            &[pdev.into(), ptable.into(), f.i64(self.cu_table_len() * 8).into(), stream.into()],
            "where the staged experts are could not be copied to the GPU: ",
        );
    }

    /// Purpose: This function copies layer `row`'s experts not in pages into
    /// its staging buffer, in every tensor of the layer, on the copy stream,
    /// in the order [`Cx::cu_prompt_table`] places them.
    pub(super) fn cu_stage_row(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>) {
        let copy = f.load_ptr(self.infer_global("jade.cu.ex.copy", Slot::Ptr));
        self.cu_layer_tensors(f, row, |f, w| {
            let host = self.cu_ex_host(f, w(f, 4), w(f, 5));
            let cold = f.var(f.i64(0));
            f.for_range(f.i64(0), w(f, 6), |f, e, _| {
                f.if_(f.slt(self.cu_page_of(f, row, e), f.i64(0)), |f| {
                    let i = f.load_i64(cold);
                    let to = self.cu_staged(f, row, (w(f, 2), w(f, 7)), i);
                    let from = f.add(host, f.mul(e, w(f, 2)));
                    self.cu_check(
                        f,
                        "cuMemcpyDtoDAsync_v2",
                        &[to.into(), from.into(), w(f, 2).into(), copy.into()],
                        "an expert could not be staged in VRAM: ",
                    );
                    f.store(cold, f.add(i, f.i64(1)));
                });
            });
        });
    }

    /// Purpose: This function returns event `i` of the staging's four: 0 and 1
    /// say a buffer's copies are done, 2 and 3 that its layer's last expert
    /// matmul is.
    pub(super) fn cu_stage_event(&self, f: &F<'_, 'ctx>, i: IntValue<'ctx>) -> PointerValue<'ctx> {
        let events = self.infer_global("jade.cu.ex.events", Slot::Ptrs(4));
        f.load_ptr(f.elem(self.ptrt(), events, i))
    }

    /// Purpose: This function gives the device address of a region's byte `offset`.
    fn cu_ex_host(
        &self,
        f: &F<'_, 'ctx>,
        region: IntValue<'ctx>,
        offset: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        let base = f.load_ptr(f.elem(self.ptrt(), self.infer_regions("base"), region));
        f.add(f.b.build_ptr_to_int(base, self.i64t(), "").expect("positioned"), offset)
    }
}
