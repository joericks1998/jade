//! Saved prompts: what a program works out of a long prompt, kept in a folder
//! beside it so its next run does not read the prompt again. See
//! design/dovata-saved-prompts.md.
//!
//! Each whole page of a prompt is a file named by its key: the SHA-256 of the
//! key before it, the model's for the first, and the page's ids. So a key
//! stands for every token up to the page's end, and prompts that start alike
//! share files. A model with Mamba layers also has files of state, each a row
//! as it was once it had read a page, under that page's key.
//!
//! [`Cx::saved_load`] runs after a prompt has claimed its pages and puts what
//! the folder holds of the rest in them. [`Cx::saved_store`] runs when a reply
//! is over. Both are called with the model's lock and its turn held.

use inkwell::values::{FunctionValue, IntValue, PointerValue};

use super::pages::{LEN, NPAGES, PROMPT, PURE};
use crate::codegen::libcache::shared::Slot;
use crate::codegen::{Cx, F};
use crate::infer::plan::Gpu;
use crate::infer::saved::FOLDER_ENV;

/// The fewest pages left to read that are worth the disk, 2,048 tokens of the
/// usual 256 a page.
const FEWEST_PAGES: i64 = 8;

/// A row of state is saved each time a prompt passes this many pages, 16,384
/// tokens, so one whose end changed does not start from nothing.
const STATE_PAGES: i64 = 64;

/// The words before a file's data: [`MAGIC`], the bytes of data, and a checksum of
/// the rest of the file.
const HEAD: i64 = 3;
const MAGIC: i64 = i64::from_le_bytes(*b"jadekv01");

/// The bytes of a path here, with its NUL.
const PATH: i64 = 1200;

/// The folder, beside the program or in [`FOLDER_ENV`]'s.
const FOLDER: &str = ".jade-cache";

/// SHA-256's first state and its round constants.
const SHA_START: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
#[rustfmt::skip]
const SHA_ROUNDS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// What a saved file holds.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// A page's ids, then its rows of every cache tensor.
    Page,
    /// The ids of the last page the row read, then the row.
    State,
}

impl Kind {
    fn suffix(self) -> &'static str {
        match self {
            Kind::Page => "kv",
            Kind::State => "state",
        }
    }
}

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function gives whether the program saves this model's prompts.
    pub(super) fn saves(&self) -> bool {
        self.plan().saved.is_some()
    }

    /// Purpose: This function gives the bytes of a file's data after its ids. The
    /// scripted model's pages are their ids alone, and its state a word.
    fn saved_bytes(&self, kind: Kind) -> i64 {
        match kind {
            Kind::Page => self.kv_page_bytes(),
            Kind::State if self.plan().gpu == Gpu::Scripted => 8,
            Kind::State => self.plan().state_tensors.iter().map(|(_, row)| row).sum(),
        }
    }

    /// Purpose: This function returns page `i`'s key, four words, as
    /// `jade.infer.saved.keys` last left it.
    fn saved_key(&self, f: &F<'_, 'ctx>, i: IntValue<'ctx>) -> PointerValue<'ctx> {
        let words = Slot::Words((self.kv_pages() * 4) as u32);
        f.elem(self.i64t(), self.infer_global("jade.infer.saved.key", words), f.mul(i, f.i64(4)))
    }

    /// Purpose: This function returns a constant array of 32-bit words.
    fn saved_words(&self, name: &str, words: &[u32]) -> PointerValue<'ctx> {
        if let Some(g) = self.module.get_global(name) {
            return g.as_pointer_value();
        }
        let vals: Vec<_> =
            words.iter().map(|w| self.i32t().const_int(u64::from(*w), false)).collect();
        let arr = self.i32t().const_array(&vals);
        let g = self.module.add_global(arr.get_type(), None, name);
        g.set_initializer(&arr);
        g.set_constant(true);
        g.set_linkage(inkwell::module::Linkage::Private);
        g.as_pointer_value()
    }

    /// Purpose: This function returns `jade.infer.saved.sha(text, blocks, out)`:
    /// the SHA-256 of `blocks` blocks of 64 bytes, already padded, its 32 bytes
    /// written to `out`.
    fn saved_sha_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t, i32t) = (self.ptrt(), self.i64t(), self.i32t());
        let params = [ptr.into(), i64t.into(), ptr.into()];
        self.support("jade.infer.saved.sha", None, &params, |f| {
            let cx = f.cx;
            let (text, blocks, out) = (f.param_ptr(0), f.param_int(1), f.param_ptr(2));
            let rounds = cx.saved_words("jade.infer.saved.rounds", &SHA_ROUNDS);
            let state: Vec<_> = SHA_START.iter().map(|w| f.var(f.i32(i64::from(*w)))).collect();
            let w = f.alloca(i32t.array_type(64));
            let turn = |f: &F<'_, 'ctx>, x: IntValue<'ctx>, by: i64| {
                f.or(f.lshr(x, f.i32(by)), f.shl(x, f.i32(32 - by)))
            };
            // Its words are big-endian.
            let swap = |f: &F<'_, 'ctx>, x: IntValue<'ctx>| {
                let outer = f.or(f.lshr(x, f.i32(24)), f.shl(x, f.i32(24)));
                let low = f.and(f.lshr(x, f.i32(8)), f.i32(0xFF00));
                let high = f.and(f.shl(x, f.i32(8)), f.i32(0x00FF_0000));
                f.or(outer, f.or(low, high))
            };
            f.for_range(f.i64(0), blocks, |f, b, _| {
                let block = f.at(text, f.mul(b, f.i64(64)));
                f.for_range(f.i64(0), f.i64(16), |f, i, _| {
                    let word = f.load_i32(f.elem(i32t, block, i));
                    f.store(f.elem(i32t, w, i), swap(f, word));
                });
                f.for_range(f.i64(16), f.i64(64), |f, i, _| {
                    let back = |by: i64| f.load_i32(f.elem(i32t, w, f.sub(i, f.i64(by))));
                    let (x, y) = (back(15), back(2));
                    let s0 = f.xor(f.xor(turn(f, x, 7), turn(f, x, 18)), f.lshr(x, f.i32(3)));
                    let s1 = f.xor(f.xor(turn(f, y, 17), turn(f, y, 19)), f.lshr(y, f.i32(10)));
                    f.store(f.elem(i32t, w, i), f.add(f.add(back(16), s0), f.add(back(7), s1)));
                });
                let v: Vec<_> = state.iter().map(|s| f.var(f.load_i32(*s))).collect();
                f.for_range(f.i64(0), f.i64(64), |f, i, _| {
                    let x: Vec<_> = v.iter().map(|p| f.load_i32(*p)).collect();
                    let s1 = f.xor(f.xor(turn(f, x[4], 6), turn(f, x[4], 11)), turn(f, x[4], 25));
                    let choose = f.xor(f.and(x[4], x[5]), f.and(f.not(x[4]), x[6]));
                    let k = f.load_i32(f.elem(i32t, rounds, i));
                    let t1 = f.add(
                        f.add(x[7], s1),
                        f.add(choose, f.add(k, f.load_i32(f.elem(i32t, w, i)))),
                    );
                    let s0 = f.xor(f.xor(turn(f, x[0], 2), turn(f, x[0], 13)), turn(f, x[0], 22));
                    let most =
                        f.xor(f.xor(f.and(x[0], x[1]), f.and(x[0], x[2])), f.and(x[1], x[2]));
                    for j in (1..8).rev() {
                        f.store(v[j], x[j - 1]);
                    }
                    f.store(v[4], f.add(x[3], t1));
                    f.store(v[0], f.add(t1, f.add(s0, most)));
                });
                for (s, x) in state.iter().zip(&v) {
                    f.store(*s, f.add(f.load_i32(*s), f.load_i32(*x)));
                }
            });
            for (i, s) in state.iter().enumerate() {
                f.store(f.at_c(out, i as i64 * 4), swap(f, f.load_i32(*s)));
            }
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.saved.keys(ids, pages)`: the
    /// keys of the first `pages` pages of `ids`.
    fn saved_keys_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        self.support("jade.infer.saved.keys", None, &[ptr.into(), i64t.into()], |f| {
            let cx = f.cx;
            let (ids, pages) = (f.param_ptr(0), f.param_int(1));
            let page = cx.plan().page;
            // The key before, the ids, and SHA-256's padding: a 1 bit, zeros
            // and the length in bits, big-endian.
            let said = 32 + page * 8;
            let padded = (said + 9 + 63) / 64 * 64;
            let text = cx.infer_global("jade.infer.saved.text", Slot::Bytes(padded as u32));
            f.store(f.at_c(text, said), cx.i8t().const_int(0x80, false));
            let bits = ((said * 8) as u64).swap_bytes() as i64;
            f.store(f.at_c(text, padded - 8), f.i64(bits));
            let model = cx.plan().saved.expect("checked by saves");
            for (i, word) in model.chunks(8).enumerate() {
                let word = i64::from_le_bytes(word.try_into().expect("eight bytes"));
                f.store(f.at_c(text, i as i64 * 8), f.i64(word));
            }
            f.for_range(f.i64(0), pages, |f, i, _| {
                let from = f.elem(i64t, ids, f.mul(i, f.i64(page)));
                f.b.build_memcpy(f.at_c(text, 32), 8, from, 8, f.i64(page * 8))
                    .expect("positioned");
                let key = cx.saved_key(f, i);
                f.call(cx.saved_sha_fn(), &[text.into(), f.i64(padded / 64).into(), key.into()]);
                f.b.build_memcpy(text, 8, key, 8, f.i64(32)).expect("positioned");
            });
            f.ret_void();
        })
    }

    /// Purpose: This function returns `jade.infer.saved.folder() -> int`: 1 once
    /// `jade.infer.saved.dir` holds the path of this model's folder, or 0
    /// when the program cannot tell where it is. It makes nothing.
    fn saved_folder_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.saved.folder", Some(i64t.into()), &[], |f| {
            let cx = f.cx;
            let (ptr, i32t) = (cx.ptrt(), cx.i32t());
            let known = cx.infer_global("jade.infer.saved.known", Slot::Word(-1));
            f.if_(f.sge(f.load_i64(known), f.i64(0)), |f| f.ret(f.load_i64(known)));
            f.store(known, f.i64(0));
            let beside = f.alloca(cx.i8t().array_type(PATH as u32));
            let from = f.var(f.call_ptr(cx.libc("getenv"), &[cx.cstr(FOLDER_ENV).into()]));
            f.if_(f.is_null(f.load_ptr(from)), |f| {
                // The program's own path, up to its last slash.
                if cfg!(target_os = "macos") {
                    let size = f.var(f.i32(PATH));
                    let ty = i32t.fn_type(&[ptr.into(), ptr.into()], false);
                    let path = cx.ext("_NSGetExecutablePath", ty);
                    let rc = f.call_int(path, &[beside.into(), size.into()]);
                    f.if_(f.ne(rc, f.i32(0)), |f| f.ret(f.i64(0)));
                } else {
                    let ty = i64t.fn_type(&[ptr.into(), ptr.into(), i64t.into()], false);
                    let link = cx.cstr("/proc/self/exe");
                    let args = [link.into(), beside.into(), f.i64(PATH - 1).into()];
                    let n = f.call_int(cx.ext("readlink", ty), &args);
                    f.if_(f.sle(n, f.i64(0)), |f| f.ret(f.i64(0)));
                    f.store(f.at(beside, n), cx.i8t().const_zero());
                }
                let ty = ptr.fn_type(&[ptr.into(), i32t.into()], false);
                let slash = [beside.into(), f.i32(i64::from(b'/')).into()];
                let slash = f.call_ptr(cx.ext("strrchr", ty), &slash);
                f.if_(f.is_null(slash), |f| f.ret(f.i64(0)));
                f.store(slash, cx.i8t().const_zero());
                f.store(from, beside);
            });
            let model = cx.plan().saved.expect("checked by saves");
            let name: String = model[..8].iter().map(|b| format!("{b:02x}")).collect();
            for (global, format) in
                [("root", format!("%s/{FOLDER}")), ("dir", format!("%s/{FOLDER}/{name}"))]
            {
                let to = cx.saved_path(global);
                let args =
                    [to.into(), f.i64(PATH).into(), cx.cstr(&format).into(), f.load(ptr, from)];
                let n = f.call_int(cx.libc("snprintf"), &args);
                // Room for a file's name after it.
                f.if_(f.sge(n, f.i32(PATH - 120)), |f| f.ret(f.i64(0)));
            }
            f.store(known, f.i64(1));
            f.ret(f.i64(1));
        })
    }

    /// Purpose: This function returns one of the paths kept here: `root`, the
    /// folder, `dir`, this model's in it, and `file`, the last file's.
    fn saved_path(&self, what: &str) -> PointerValue<'ctx> {
        self.infer_global(&format!("jade.infer.saved.{what}"), Slot::Bytes(PATH as u32))
    }

    /// Purpose: This function writes the path of page `i`'s file to
    /// `jade.infer.saved.file` and returns it.
    fn saved_file(&self, f: &F<'_, 'ctx>, i: IntValue<'ctx>, kind: Kind) -> PointerValue<'ctx> {
        let to = self.saved_path("file");
        let key = self.saved_key(f, i);
        let format = format!("%s/%016llx%016llx%016llx%016llx.{}", kind.suffix());
        let mut args = vec![
            to.into(),
            f.i64(PATH).into(),
            self.cstr(&format).into(),
            self.saved_path("dir").into(),
        ];
        // The key's bytes in order, as SHA-256 is written.
        let swap = self.ext("llvm.bswap.i64", self.i64t().fn_type(&[self.i64t().into()], false));
        for w in 0..4 {
            args.push(f.call_int(swap, &[f.load_i64(f.at_c(key, w * 8)).into()]).into());
        }
        f.call(self.libc("snprintf"), &args);
        to
    }

    /// Purpose: This function gives whether page `i` has a file of this kind.
    fn saved_has(&self, f: &F<'_, 'ctx>, i: IntValue<'ctx>, kind: Kind) -> IntValue<'ctx> {
        let path = self.saved_file(f, i, kind);
        let ty = self.i32t().fn_type(&[self.ptrt().into(), self.i32t().into()], false);
        let rc = f.call_int(self.ext("access", ty), &[path.into(), f.i32(0).into()]);
        f.eq(rc, f.i32(0))
    }

    /// Purpose: This function returns `jade.infer.saved.sum(at, bytes, sum) ->
    /// int`: a checksum of whole words, going on from `sum`, which a file cut
    /// short or changed on disk does not keep.
    fn saved_sum_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [ptr.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.saved.sum", Some(i64t.into()), &params, |f| {
            let (at, bytes) = (f.param_ptr(0), f.param_int(1));
            let sum = f.var(f.param_int(2));
            f.for_range(f.i64(0), f.udiv(bytes, f.i64(8)), |f, i, _| {
                let mixed = f.xor(f.load_i64(sum), f.load_i64(f.elem(i64t, at, i)));
                let mixed = f.mul(mixed, f.i64(0x9E37_79B9_7F4A_7C15_u64 as i64));
                f.store(sum, f.xor(mixed, f.lshr(mixed, f.i64(29))));
            });
            f.ret(f.load_i64(sum));
        })
    }

    /// Purpose: This function returns `jade.infer.saved.read.<kind>(i, ids, data)
    /// -> int`: 1 once `data` holds page `i`'s file's, whose page is `ids`, or 0
    /// when the file is missing, cut short, changed or another page's.
    fn saved_read_fn(&self, kind: Kind) -> FunctionValue<'ctx> {
        let (ptr, i64t, i32t) = (self.ptrt(), self.i64t(), self.i32t());
        let name = format!("jade.infer.saved.read.{}", kind.suffix());
        let params = [i64t.into(), ptr.into(), ptr.into()];
        self.support(&name, Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let (i, ids, data) = (f.param_int(0), f.param_ptr(1), f.param_ptr(2));
            let (page, bytes) = (cx.plan().page, cx.saved_bytes(kind));
            let path = cx.saved_file(f, i, kind);
            let o_cloexec = if cfg!(target_os = "macos") { 0x0100_0000 } else { 0o2000000 };
            let fd = f.call_int(cx.objc_fn("open"), &[path.into(), f.i32(o_cloexec).into()]);
            f.if_(f.slt(fd, f.i32(0)), |f| f.ret(f.i64(0)));
            let words = HEAD + page;
            let head = cx.infer_global("jade.infer.saved.head", Slot::Words(words as u32));
            let good = f.var(f.i64(0));
            let whole = |f: &F<'_, 'ctx>, to: PointerValue<'ctx>, bytes: i64| {
                let got = f.call_int(cx.libc("read"), &[fd.into(), to.into(), f.i64(bytes).into()]);
                f.eq(got, f.i64(bytes))
            };
            f.if_(whole(f, head, words * 8), |f| {
                let word = |k: i64| f.load_i64(f.elem(i64t, head, f.i64(k)));
                let held = f.elem(i64t, head, f.i64(HEAD));
                let same = [held.into(), ids.into(), f.i64(page * 8).into()];
                let same = f.eq(f.call_int(cx.libc("memcmp"), &same), i32t.const_zero());
                let ours = f.and(f.eq(word(0), f.i64(MAGIC)), f.eq(word(1), f.i64(bytes)));
                let read = f.var(f.i64(1));
                f.if_(f.and(ours, same), |f| {
                    if bytes > 0 {
                        let all = whole(f, data, bytes);
                        f.store(read, f.zext(all, i64t));
                    }
                    let sum = cx.saved_sum(f, held, data, bytes);
                    let kept = f.and(f.eq(sum, word(2)), f.ne(f.load_i64(read), f.i64(0)));
                    f.store(good, f.zext(kept, i64t));
                });
            });
            f.call(cx.libc("close"), &[fd.into()]);
            f.ret(f.load_i64(good));
        })
    }

    /// Purpose: This function gives the checksum of a file with these ids and
    /// this data.
    fn saved_sum(
        &self,
        f: &F<'_, 'ctx>,
        ids: PointerValue<'ctx>,
        data: PointerValue<'ctx>,
        bytes: i64,
    ) -> IntValue<'ctx> {
        let start = [ids.into(), f.i64(self.plan().page * 8).into(), f.i64(1).into()];
        let sum = f.call_int(self.saved_sum_fn(), &start);
        f.call_int(self.saved_sum_fn(), &[data.into(), f.i64(bytes).into(), sum.into()])
    }

    /// Purpose: This function returns `jade.infer.saved.write.<kind>(i, ids,
    /// data)`: page `i`'s file, written under another name and then given its
    /// own, so no program finds a part of one. A write that fails, as on a full
    /// disk, leaves nothing and ends the program's saving.
    fn saved_write_fn(&self, kind: Kind) -> FunctionValue<'ctx> {
        let (ptr, i64t, i32t) = (self.ptrt(), self.i64t(), self.i32t());
        let name = format!("jade.infer.saved.write.{}", kind.suffix());
        self.support(&name, None, &[i64t.into(), ptr.into(), ptr.into()], |f| {
            let cx = f.cx;
            let (i, ids, data) = (f.param_int(0), f.param_ptr(1), f.param_ptr(2));
            let (page, bytes) = (cx.plan().page, cx.saved_bytes(kind));
            let path = cx.saved_file(f, i, kind);
            let part = cx.saved_path("part");
            let pid = f.call_int(cx.libc("getpid"), &[]);
            let args =
                [part.into(), f.i64(PATH).into(), cx.cstr("%s.%d").into(), path.into(), pid.into()];
            f.call(cx.libc("snprintf"), &args);
            let (create, truncate, cloexec) = if cfg!(target_os = "macos") {
                (0x200, 0x400, 0x0100_0000)
            } else {
                (0o100, 0o1000, 0o2000000)
            };
            let flags = f.i32(1 | create | truncate | cloexec);
            let fd =
                f.call_int(cx.objc_fn("open"), &[part.into(), flags.into(), f.i32(0o600).into()]);
            let failed = |f: &F<'_, 'ctx>| f.store(cx.saved_off(), f.i64(1));
            f.if_(f.slt(fd, f.i32(0)), |f| {
                failed(f);
                f.ret_void();
            });
            let words = HEAD + page;
            let head = cx.infer_global("jade.infer.saved.head", Slot::Words(words as u32));
            let held = f.elem(i64t, head, f.i64(HEAD));
            f.b.build_memcpy(held, 8, ids, 8, f.i64(page * 8)).expect("positioned");
            let sum = cx.saved_sum(f, ids, data, bytes);
            for (k, v) in [f.i64(MAGIC), f.i64(bytes), sum].into_iter().enumerate() {
                f.store(f.elem(i64t, head, f.i64(k as i64)), v);
            }
            let whole = |f: &F<'_, 'ctx>, from: PointerValue<'ctx>, bytes: i64| {
                let put =
                    f.call_int(cx.libc("write"), &[fd.into(), from.into(), f.i64(bytes).into()]);
                f.eq(put, f.i64(bytes))
            };
            let first = whole(f, head, words * 8);
            let ok = f.and(first, if bytes > 0 { whole(f, data, bytes) } else { f.bool(true) });
            let closed = f.eq(f.call_int(cx.libc("close"), &[fd.into()]), i32t.const_zero());
            f.if_else(
                f.and(ok, closed),
                |f| {
                    f.call(cx.libc("rename"), &[part.into(), path.into()]);
                },
                |f| {
                    f.call(cx.libc("unlink"), &[part.into()]);
                    failed(f);
                },
            );
            f.ret_void();
        })
    }

    /// Purpose: This function returns the word that is 1 once the program has
    /// given up saving.
    fn saved_off(&self) -> PointerValue<'ctx> {
        self.infer_global("jade.infer.saved.off", Slot::Word(0))
    }

    /// Purpose: This function makes the folder, for its owner only, with a
    /// `.gitignore` that leaves out everything in it.
    fn saved_make_folder(&self, f: &F<'_, 'ctx>) {
        let made = self.infer_global("jade.infer.saved.made", Slot::Word(0));
        f.if_(f.eq(f.load_i64(made), f.i64(0)), |f| {
            f.store(made, f.i64(1));
            let (root, path) = (self.saved_path("root"), self.saved_path("part"));
            f.call(self.libc("mkdir"), &[root.into(), f.i32(0o700).into()]);
            f.call(self.libc("mkdir"), &[self.saved_path("dir").into(), f.i32(0o700).into()]);
            let args =
                [path.into(), f.i64(PATH).into(), self.cstr("%s/.gitignore").into(), root.into()];
            f.call(self.libc("snprintf"), &args);
            let file = f.call_ptr(self.libc("fopen"), &[path.into(), self.cstr("w").into()]);
            f.if_(f.not(f.is_null(file)), |f| {
                let text = [self.cstr("*\n").into(), f.i64(1).into(), f.i64(2).into(), file.into()];
                f.call(self.libc("fwrite"), &text);
                f.call(self.libc("fclose"), &[file.into()]);
            });
        });
    }

    /// Purpose: This function returns the host memory a file's data passes
    /// through on its way to or from the model's.
    fn saved_data(&self, f: &F<'_, 'ctx>, kind: Kind) -> PointerValue<'ctx> {
        match (self.plan().gpu, kind) {
            (Gpu::Nvidia, Kind::Page) => self.cu_page_stage(f),
            (Gpu::Nvidia, Kind::State) => self.cu_state_stage(f),
            _ => self.infer_global("jade.infer.saved.word", Slot::Word(0)),
        }
    }

    /// Purpose: This function copies row `row` of state to [`Cx::saved_data`], or
    /// from it.
    fn saved_copy_state(&self, f: &F<'_, 'ctx>, row: IntValue<'ctx>, out: bool) {
        if self.plan().gpu == Gpu::Nvidia {
            f.call(self.cu_state_copy_fn(), &[row.into(), f.i64(i64::from(out)).into()]);
            return;
        }
        let word = self.saved_data(f, Kind::State);
        let rows = Slot::Words(self.rs_rows() as u32);
        let held = f.elem(self.i64t(), self.infer_global("jade.infer.script_state", rows), row);
        let (from, to) = if out { (held, word) } else { (word, held) };
        f.store(to, f.load_i64(from));
    }

    /// Purpose: This function writes the file of row `row` of state, which has
    /// read `ids` to the end of page `i`, unless there is one.
    fn saved_write_state(
        &self,
        f: &F<'_, 'ctx>,
        row: IntValue<'ctx>,
        ids: PointerValue<'ctx>,
        i: IntValue<'ctx>,
    ) {
        f.if_(f.not(self.saved_has(f, i, Kind::State)), |f| {
            self.saved_copy_state(f, row, true);
            let page = f.elem(self.i64t(), ids, f.mul(i, f.i64(self.plan().page)));
            let data = self.saved_data(f, Kind::State);
            f.call(self.saved_write_fn(Kind::State), &[i.into(), page.into(), data.into()]);
        });
    }

    /// Purpose: This function returns `jade.infer.saved.load(handle, slot, ids, n,
    /// from) -> int`: where sequence `slot`, which claimed its pages to read
    /// `ids` from cell `from` on, must start now that its pages hold what the
    /// folder does of them: `from` when that is no more.
    ///
    /// A model with Mamba layers starts only where a state was saved, and the
    /// sequence gets a row holding it.
    pub(super) fn saved_load_fn(&self) -> FunctionValue<'ctx> {
        let (ptr, i64t) = (self.ptrt(), self.i64t());
        let params = [i64t.into(), i64t.into(), ptr.into(), i64t.into(), i64t.into()];
        self.support("jade.infer.saved.load", Some(i64t.into()), &params, |f| {
            let cx = f.cx;
            let page = f.i64(cx.plan().page);
            let (handle, slot, ids) = (f.param_int(0), f.param_int(1), f.param_ptr(2));
            let (n, from) = (f.param_int(3), f.param_int(4));
            f.if_(f.eq(f.call_int(cx.saved_folder_fn(), &[]), f.i64(0)), |f| f.ret(from));
            // The last token is always read, for its logits.
            let whole = f.udiv(f.sub(n, f.i64(1)), page);
            f.call(cx.saved_keys_fn(), &[ids.into(), whole.into()]);
            let first = f.udiv(from, page);
            let end = f.var(whole);
            if cx.rs_rows() > 0 {
                // The last page with a state, of those before the first missing.
                f.store(end, first);
                f.for_range(first, whole, |f, i, done| {
                    f.if_(f.not(cx.saved_has(f, i, Kind::Page)), |f| f.br(done));
                    f.if_(cx.saved_has(f, i, Kind::State), |f| {
                        f.store(end, f.add(i, f.i64(1)));
                    });
                });
                f.if_(f.sle(f.mul(f.load_i64(end), page), from), |f| f.ret(from));
            }
            let end = f.load_i64(end);
            let held = f.var(first);
            f.for_range(first, end, |f, i, done| {
                let data = cx.saved_data(f, Kind::Page);
                let at = f.elem(i64t, ids, f.mul(i, page));
                let args = [i.into(), at.into(), data.into()];
                let read = f.call_int(cx.saved_read_fn(Kind::Page), &args);
                f.if_(f.eq(read, f.i64(0)), |f| f.br(done));
                if cx.plan().gpu == Gpu::Nvidia {
                    let to = f.load_i64(cx.kv_page_at(f, slot, i));
                    let rc = f.call_int(
                        cx.cu_page_copy_fn(),
                        &[f.i64(-1).into(), to.into(), f.i64(0).into()],
                    );
                    f.if_(f.ne(rc, f.i64(0)), |f| f.br(done));
                }
                f.store(held, f.add(i, f.i64(1)));
            });
            let held = f.load_i64(held);
            let cells = f.mul(held, page);
            f.if_(f.sle(cells, from), |f| f.ret(from));
            if cx.rs_rows() > 0 {
                f.if_(f.slt(held, end), |f| f.ret(from));
                let last = f.sub(end, f.i64(1));
                let at = f.elem(i64t, ids, f.mul(last, page));
                let args = [last.into(), at.into(), cx.saved_data(f, Kind::State).into()];
                let read = f.call_int(cx.saved_read_fn(Kind::State), &args);
                f.if_(f.eq(read, f.i64(0)), |f| f.ret(from));
                let row = cx.rs_adopt(f, handle, ids, cells);
                cx.saved_copy_state(f, row, false);
            }
            let kv_ids = cx.kv_ids(f);
            f.for_range(from, cells, |f, i, _| {
                let id = f.load_i64(f.elem(i64t, ids, i));
                f.store(f.elem(i64t, kv_ids, cx.kv_phys(f, slot, i)), id);
            });
            // Cells after ones a slide moved are not worked out from them alone.
            let pure = cx.kv_word(f, slot, PURE);
            f.if_(f.eq(f.load_i64(pure), from), |f| f.store(pure, cells));
            f.store(cx.kv_word(f, slot, LEN), cells);
            f.ret(cells);
        })
    }

    /// Purpose: This function gives where a sequence that claimed its pages must
    /// start reading `ids`, its first `n`: at `from`, or further when the program
    /// saves prompts and enough is left to read that a file may hold some.
    pub(super) fn saved_load(
        &self,
        f: &F<'_, 'ctx>,
        (handle, slot): (IntValue<'ctx>, IntValue<'ctx>),
        ids: PointerValue<'ctx>,
        n: IntValue<'ctx>,
        from: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        if !self.saves() {
            return from;
        }
        let start = f.var(from);
        f.if_(self.saved_worth(f, f.sub(n, from)), |f| {
            let args = [handle.into(), slot.into(), ids.into(), n.into(), from.into()];
            f.store(start, f.call_int(self.saved_load_fn(), &args));
        });
        f.load_i64(start)
    }

    /// Purpose: This function gives whether `cells` tokens are worth a look on
    /// disk, or a write.
    fn saved_worth(&self, f: &F<'_, 'ctx>, cells: IntValue<'ctx>) -> IntValue<'ctx> {
        f.sgt(cells, f.i64(FEWEST_PAGES * self.plan().page))
    }

    /// Purpose: This function gives where a prompt step must end, at most at
    /// `end`, so a model with Mamba layers has a state to save there: each
    /// [`STATE_PAGES`].
    pub(super) fn saved_stop(
        &self,
        f: &F<'_, 'ctx>,
        at: IntValue<'ctx>,
        end: IntValue<'ctx>,
    ) -> IntValue<'ctx> {
        if !self.saves() || self.rs_rows() == 0 {
            return end;
        }
        let every = f.i64(STATE_PAGES * self.plan().page);
        let next = f.mul(f.add(f.udiv(at, every), f.i64(1)), every);
        f.select_int(f.slt(next, end), next, end)
    }

    /// Purpose: This function saves the state a prompt step left, once it has
    /// read the first `at` of `ids` since `from`, when [`Cx::saved_stop`] ended the
    /// step for it.
    pub(super) fn saved_passed(
        &self,
        f: &F<'_, 'ctx>,
        ids: PointerValue<'ctx>,
        from: IntValue<'ctx>,
        at: IntValue<'ctx>,
    ) {
        if !self.saves() || self.rs_rows() == 0 {
            return;
        }
        let every = f.i64(STATE_PAGES * self.plan().page);
        let on = f.eq(f.urem(at, every), f.i64(0));
        let on = f.and(on, f.eq(f.load_i64(self.saved_off()), f.i64(0)));
        // A reply a token at a time passes one too, but its ids' keys are not
        // worked out.
        f.if_(f.and(on, f.sgt(f.sub(at, from), f.i64(self.plan().page))), |f| {
            f.if_(f.ne(f.call_int(self.saved_folder_fn(), &[]), f.i64(0)), |f| {
                self.saved_make_folder(f);
                let pages = f.udiv(at, f.i64(self.plan().page));
                f.call(self.saved_keys_fn(), &[ids.into(), pages.into()]);
                let [_, to] = self.rs_step_rows();
                self.saved_write_state(f, f.load_i64(to), ids, f.sub(pages, f.i64(1)));
            });
        });
    }

    /// Purpose: This function writes the files of sequence `slot`'s last prompt
    /// that are not there yet, when it is long enough: its whole pages, and the
    /// state left at the end of them.
    pub(super) fn saved_store(&self, f: &F<'_, 'ctx>, slot: IntValue<'ctx>) {
        if !self.saves() {
            return;
        }
        let prompt = self.kv_word(f, slot, PROMPT);
        let worth = self.saved_worth(f, f.load_i64(prompt));
        f.if_(f.and(worth, f.eq(f.load_i64(self.saved_off()), f.i64(0))), |f| {
            f.call(self.saved_store_fn(), &[slot.into()]);
        });
        f.store(prompt, f.i64(0));
    }

    /// Purpose: This function returns `jade.infer.saved.store(slot)`, which
    /// [`Cx::saved_store`] calls.
    fn saved_store_fn(&self) -> FunctionValue<'ctx> {
        let i64t = self.i64t();
        self.support("jade.infer.saved.store", None, &[i64t.into()], |f| {
            let cx = f.cx;
            let page = f.i64(cx.plan().page);
            let slot = f.param_int(0);
            f.if_(f.eq(f.call_int(cx.saved_folder_fn(), &[]), f.i64(0)), |f| f.ret_void());
            // What it still holds of the prompt, pure, but its last token.
            let cells = f.var(f.sub(f.load_i64(cx.kv_word(f, slot, PROMPT)), f.i64(1)));
            for k in [LEN, PURE] {
                let (most, now) = (f.load_i64(cx.kv_word(f, slot, k)), f.load_i64(cells));
                f.store(cells, f.select_int(f.slt(most, now), most, now));
            }
            let pages = f.udiv(f.load_i64(cells), page);
            let listed = f.load_i64(cx.kv_word(f, slot, NPAGES));
            let pages = f.select_int(f.slt(listed, pages), listed, pages);
            f.if_(f.slt(pages, f.i64(FEWEST_PAGES)), |f| f.ret_void());
            cx.saved_make_folder(f);
            let ids = cx.infer_global("jade.infer.saved.ids", Slot::Words(cx.plan().n_ctx as u32));
            let cells = f.mul(pages, page);
            cx.kv_logical_ids(f, slot, cells, ids);
            f.call(cx.saved_keys_fn(), &[ids.into(), pages.into()]);
            f.for_range(f.i64(0), pages, |f, i, _| {
                f.if_(f.ne(f.load_i64(cx.saved_off()), f.i64(0)), |f| f.ret_void());
                f.if_(f.not(cx.saved_has(f, i, Kind::Page)), |f| {
                    let data = cx.saved_data(f, Kind::Page);
                    if cx.plan().gpu == Gpu::Nvidia {
                        let from = f.load_i64(cx.kv_page_at(f, slot, i));
                        let rc = f.call_int(
                            cx.cu_page_copy_fn(),
                            &[from.into(), f.i64(-1).into(), f.i64(0).into()],
                        );
                        f.if_(f.ne(rc, f.i64(0)), |f| f.ret_void());
                    }
                    let at = f.elem(i64t, ids, f.mul(i, page));
                    f.call(cx.saved_write_fn(Kind::Page), &[i.into(), at.into(), data.into()]);
                });
            });
            if cx.rs_rows() > 0 {
                let row = cx.rs_holding(f, ids, cells);
                f.if_(f.sge(row, f.i64(0)), |f| {
                    cx.saved_write_state(f, row, ids, f.sub(pages, f.i64(1)));
                });
            }
            f.ret_void();
        })
    }
}
