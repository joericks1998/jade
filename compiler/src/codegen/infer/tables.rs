//! The tokenizer's tables, written into the program as constants: its pieces,
//! merges and added tokens, and the Unicode classes its splitter asks about.
//! `taint` is here too: it marks a copy of text as coming from outside the
//! program, as the tokenizer's output is.

use inkwell::module::Linkage;
use inkwell::values::{FunctionValue, PointerValue};

use crate::codegen::{Cx, F};
use crate::infer::vocabulary::{EMPTY, HASH, ID_BITS, RANK_BITS};

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns an immortal string object for a large
    /// constant, built in one piece rather than byte by byte.
    fn big_lit(&self, name: &str, s: &str) -> PointerValue<'ctx> {
        let name = &self.scoped(name);
        let name = name.as_str();
        if let Some(g) = self.module.get_global(name) {
            return g.as_pointer_value();
        }
        let bytes = self.ctx.const_string(s.as_bytes(), true);
        let ty = self.ctx.struct_type(
            &[self.i64t().into(), self.i64t().into(), self.i64t().into(), bytes.get_type().into()],
            false,
        );
        let init = ty.const_named_struct(&[
            self.i64t().const_int(u64::MAX, true).into(),
            self.i64t().const_int(s.len() as u64, false).into(),
            // Its cache, filled in here: a constant is never written.
            {
                use crate::codegen::memory::layout::{STR_ASCII, STR_COUNT_SHIFT, STR_SCANNED};
                let ascii = if s.is_ascii() { STR_ASCII } else { 0 };
                let word = STR_SCANNED | ascii | ((s.chars().count() as i64) << STR_COUNT_SHIFT);
                self.i64t().const_int(word as u64, false).into()
            },
            bytes.into(),
        ]);
        let g = self.module.add_global(ty, None, name);
        g.set_initializer(&init);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.set_alignment(8);
        g.as_pointer_value()
    }

    /// Purpose: This function returns a constant holding `words`' bytes, aligned
    /// to 8, built in one piece rather than word by word.
    fn word_table(&self, name: &str, words: Vec<u8>) -> PointerValue<'ctx> {
        let name = &self.scoped(name);
        if let Some(g) = self.module.get_global(name) {
            return g.as_pointer_value();
        }
        let init = self.ctx.const_string(&words, false);
        let g = self.module.add_global(init.get_type(), None, name);
        g.set_initializer(&init);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.set_alignment(8);
        g.as_pointer_value()
    }

    /// Purpose: This function returns `jade.infer.tokens(op, a, b) -> int`, the
    /// vocabulary's operations (`InferFn::Tokens`), over the tables
    /// `src/infer/vocabulary.rs` finished at build time.
    pub(super) fn infer_tokens_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        let params = [i64t.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.tokens", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let v = cx.plan().vocabulary.clone();
            let (op, a, b) = (f.param_int(0), f.param_int(1), f.param_int(2));
            let i32t = cx.i32t();
            let words = |of: &[u32]| of.iter().flat_map(|w| w.to_le_bytes()).collect();
            let at = |f: &F<'_, 'ctx>, table, i| f.zext(f.load_i32(f.elem(i32t, table, i)), i64t);
            let inside =
                |f: &F<'_, 'ctx>, i, n: usize| f.and(f.sge(i, f.i64(0)), f.slt(i, f.i64(n as i64)));
            f.if_(f.eq(op, f.i64(0)), |f| {
                let first = cx.word_table("jade.infer.first", words(&v.first));
                f.ret(at(f, first, f.and(a, f.i64(255))));
            });
            f.if_(f.eq(op, f.i64(1)), |f| {
                let pairs = v.pairs.iter().flat_map(|w| w.to_le_bytes()).collect();
                let pairs = cx.word_table("jade.infer.pairs", pairs);
                let bits = i64::from(v.pairs.len().trailing_zeros());
                let key = f.or(f.shl(a, f.i64(i64::from(ID_BITS))), b);
                let start = f.lshr(f.mul(key, f.i64(HASH as i64)), f.i64(64 - bits));
                let place = f.var(start);
                let word = |f: &F<'_, 'ctx>| f.load_i64(f.elem(i64t, pairs, f.load_i64(place)));
                let rank_bits = f.i64(i64::from(RANK_BITS));
                // Some places are always empty, and one ends the search.
                f.while_(
                    |f| f.ne(word(f), f.i64(EMPTY as i64)),
                    |f, _| {
                        let w = word(f);
                        f.if_(f.eq(f.lshr(w, rank_bits), key), |f| {
                            let rank = f.and(w, f.i64((1 << RANK_BITS) - 1));
                            let merged = cx.word_table("jade.infer.merged", words(&v.merged));
                            f.ret(f.or(f.shl(rank, f.i64(32)), at(f, merged, rank)));
                        });
                        let next = f.add(f.load_i64(place), f.i64(1));
                        f.store(place, f.and(next, f.i64(v.pairs.len() as i64 - 1)));
                    },
                );
                f.ret(f.i64(-1));
            });
            f.if_(f.and(f.eq(op, f.i64(2)), inside(f, a, v.ends.len())), |f| {
                let ends = cx.word_table("jade.infer.ends", words(&v.ends));
                let start = f.var(f.i64(0));
                f.if_(f.sgt(a, f.i64(0)), |f| f.store(start, at(f, ends, f.sub(a, f.i64(1)))));
                let i = f.add(f.load_i64(start), b);
                f.if_(f.and(f.sge(b, f.i64(0)), f.slt(i, at(f, ends, a))), |f| {
                    let bytes = cx.word_table("jade.infer.bytes", v.bytes.clone());
                    let byte = f.load(cx.i8t(), f.elem(cx.i8t(), bytes, i)).into_int_value();
                    f.ret(f.zext(byte, i64t));
                });
            });
            f.if_(f.eq(op, f.i64(3)), |f| f.ret(f.i64(i64::from(v.tokens))));
            f.ret(f.i64(-1));
        })
    }

    /// Purpose: This function returns `jade.infer.data(k) -> str`: the added
    /// tokens for 2, and the turn format from 3 on.
    pub(super) fn infer_data_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.data", Some(self.ptrt().into()), &[self.i64t().into()], |f| {
            let k = f.param_int(0);
            let p = f.cx.plan();
            let added = f.cx.big_lit("jade.infer.added", &p.added);
            f.if_(f.eq(k, f.i64(2)), |f| f.ret(added));
            // The turn format, for dovata::promptkit, from 3 on.
            let turns: Vec<_> = p.turns.iter().map(|t| f.cx.lit(t)).collect();
            for (i, t) in turns.iter().enumerate() {
                f.if_(f.eq(k, f.i64(3 + i as i64)), |f| f.ret(*t));
            }
            f.ret(f.cx.lit(""));
        })
    }

    /// Purpose: This function returns a constant table of inclusive ranges.
    fn range_table(&self, name: &str, ranges: &[(u32, u32)]) -> PointerValue<'ctx> {
        if let Some(g) = self.module.get_global(name) {
            return g.as_pointer_value();
        }
        let vals: Vec<_> = ranges
            .iter()
            .flat_map(|(a, b)| [*a, *b])
            .map(|x| self.i32t().const_int(x as u64, false))
            .collect();
        let arr = self.i32t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function returns `jade.infer.in_ranges(table, n, c) ->
    /// bool`: a binary search of a range table.
    fn in_ranges_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t, i32t) = (self.ptrt(), self.i64t(), self.i32t());
        self.support(
            "jade.infer.in_ranges",
            Some(self.i1t().into()),
            &[ptr.into(), i64t.into(), i32t.into()],
            |f| {
                let (t, n) = (f.param_ptr(0), f.param_int(1));
                let c = f.param_int(2);
                let lo = f.var(f.i64(0));
                let hi = f.var(n);
                f.while_(
                    |f| f.slt(f.load_i64(lo), f.load_i64(hi)),
                    |f, _| {
                        let (l, h) = (f.load_i64(lo), f.load_i64(hi));
                        let mid = f.sdiv(f.add(l, h), f.i64(2));
                        let a = f.load_i32(f.elem(i32t, t, f.mul(mid, f.i64(2))));
                        let b = f.load_i32(f.elem(i32t, t, f.add(f.mul(mid, f.i64(2)), f.i64(1))));
                        f.if_else(
                            f.ult(c, a),
                            |f| f.store(hi, mid),
                            |f| {
                                f.if_else(
                                    f.icmp(inkwell::IntPredicate::UGT, c, b),
                                    |f| f.store(lo, f.add(mid, f.i64(1))),
                                    |f| f.ret(f.bool(true)),
                                );
                            },
                        );
                    },
                );
                f.ret(f.bool(false));
            },
        )
    }

    /// Purpose: This function returns `jade.infer.char_class(c) -> int`: 1 for a
    /// letter with no case, 2 a number, 3 white space, 4 an upper case letter,
    /// 5 a lower case one, 6 a mark, else 0.
    pub(super) fn infer_char_class_fn(&self) -> FunctionValue<'ctx> {
        use crate::infer::unicode::{LETTERS, LOWER, MARKS, NUMBERS, SPACES, UPPER};
        self.support(
            "jade.infer.char_class",
            Some(self.i64t().into()),
            &[self.i32t().into()],
            |f| {
                // A tainted char carries its taint in bit 31.
                let c = f.and(f.param_int(0), f.cx.i32t().const_int(0x1F_FFFF, false));
                let tables = [
                    (5, f.cx.range_table("jade.infer.lower", LOWER), LOWER.len()),
                    (4, f.cx.range_table("jade.infer.upper", UPPER), UPPER.len()),
                    (6, f.cx.range_table("jade.infer.marks", MARKS), MARKS.len()),
                    (1, f.cx.range_table("jade.infer.letters", LETTERS), LETTERS.len()),
                    (2, f.cx.range_table("jade.infer.numbers", NUMBERS), NUMBERS.len()),
                    (3, f.cx.range_table("jade.infer.spaces", SPACES), SPACES.len()),
                ];
                for (class, t, n) in tables {
                    let hit = f.call_int(
                        f.cx.in_ranges_fn(),
                        &[t.into(), f.i64(n as i64).into(), c.into()],
                    );
                    f.if_(hit, |f| f.ret(f.i64(class)));
                }
                f.ret(f.i64(0));
            },
        )
    }

    /// Purpose: This function returns `jade.infer.taint(s) -> str`: a copy of
    /// the text marked as coming from outside the program.
    pub(super) fn infer_taint_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.infer.taint", Some(self.ptrt().into()), &[self.ptrt().into()], |f| {
            let s = f.param_ptr(0);
            let len = f.str_len(s);
            let t = f.str_new(len);
            f.memcpy(f.str_data(t), f.str_data(s), len);
            f.set_trust(t, f.i64(1));
            f.ret(t);
        })
    }
}
