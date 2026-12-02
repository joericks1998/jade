//! Reference counting, emitted per type.
//!
//! Retaining is the same for every heap object: add one to the count at offset
//! 0, unless the object is immortal. Releasing differs by type, because the
//! last release frees what the object holds: a string frees itself, an array of
//! strings releases each string first, and a struct releases each field that
//! needs it. So each heap type gets its own `jade.release.<type>`, generated the
//! first time a program releases a value of that type.
//!
//! A struct value may hold any struct descending from its static type, so
//! struct release dispatches on the object's type id to that struct's own
//! `jade.destroy.<name>`.
//!
//! Counts are atomic because tasks will share one heap.

use inkwell::values::{BasicValueEnum, FunctionValue, IntValue, PointerValue};

use crate::codegen::libcache::shared::SharedFn;
use crate::codegen::memory::layout::{
    ARR_DATA, DICT_INDEX, DICT_KEYS, DICT_VALS, DROPPED, LEN, STR_OWNS_SEQ, STR_TRUST, TYPE_ID,
};
use crate::codegen::{Cx, F};
use crate::mir::{Ty, is_heap};

/// Purpose: This function names a type uniquely for a support function's name.
///
/// Inputs:
/// - `t`: the type.
///
/// Outputs: a string no other type produces.
pub fn key(t: &Ty) -> String {
    format!("{t:?}")
}

/// Purpose: This function strips an optional down to the type it holds, for
/// release: a nil pointer releases as nothing.
fn base(t: &Ty) -> &Ty {
    match t {
        Ty::Opt(inner) => inner,
        other => other,
    }
}

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns `jade.retain(p)`.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the function. It ignores null and immortal objects.
    pub fn retain_fn(&self) -> FunctionValue<'ctx> {
        self.support("jade.retain", None, &[self.ptrt().into()], |f| {
            let p = f.param_ptr(0);
            f.if_(f.not(f.is_null(p)), |f| {
                let rc = f.load_i64_atomic(p);
                f.if_(f.sge(rc, f.i64(0)), |f| {
                    f.atomic_add(p, 1);
                });
            });
            f.ret_void();
        })
    }

    /// Purpose: This function returns the release function for a heap type.
    ///
    /// Inputs:
    /// - `t`: the type; an optional releases as the type it holds.
    ///
    /// Outputs: `jade.release.<type>(p)`.
    pub fn release_fn(&self, t: &Ty) -> FunctionValue<'ctx> {
        let t = base(t).clone();
        let body = |f: &F<'_, 'ctx>| {
            let p = f.param_ptr(0);
            f.if_(f.is_null(p), |f| f.ret_void());
            let rc = f.load_i64_atomic(p);
            f.if_(f.slt(rc, f.i64(0)), |f| f.ret_void());
            let old = f.atomic_add(p, -1);
            f.if_(f.eq(old, f.i64(1)), |f| f.destroy(&t, p));
            f.ret_void();
        };
        let name = match &t {
            // Freeing a class value reads the program's classes, so a library
            // object calls the program's copy; see `shared.rs`.
            Ty::Struct(_) | Ty::Error => {
                return self.shared_fn(SharedFn::ReleaseStruct, None, &[self.ptrt().into()], body);
            }
            Ty::Future(_) => "jade.release.future".to_string(),
            other => format!("jade.release.{}", key(other)),
        };
        self.support(&name, None, &[self.ptrt().into()], body)
    }

    /// Purpose: This function returns the function that frees one struct type's
    /// object, releasing its fields first.
    ///
    /// Inputs:
    /// - `name`: the struct.
    ///
    /// Outputs: `jade.destroy.<name>(p)`.
    fn destroy_struct_fn(&self, name: &str) -> FunctionValue<'ctx> {
        let fields = self.struct_fields(name);
        let st = self.struct_ty(name);
        let drops = self.drops.get(name).cloned().unwrap_or_default();
        self.support(&format!("jade.destroy.{name}"), None, &[self.ptrt().into()], |f| {
            let p = f.param_ptr(0);
            if !drops.is_empty() {
                // Run the destructors once, holding a reference so the object
                // is alive while they run, then give it back. If a destructor
                // stored `self` somewhere, the count stays above zero, the
                // object lives on, and the mark keeps its destructors from
                // running a second time when it is finally freed.
                let tid_p = f.at_c(p, TYPE_ID);
                let word = f.load_i64(tid_p);
                let fresh = f.eq(f.and(word, f.i64(DROPPED)), f.i64(0));
                f.if_(fresh, |f| {
                    f.store(tid_p, f.or(word, f.i64(DROPPED)));
                    f.store(p, f.i64(1));
                    for d in &drops {
                        f.call(*d, &[p.into()]);
                    }
                    // An error raised in a destructor has no caller to go to.
                    f.call(f.cx.report_uncaught_fn(), &[]);
                    let old = f.atomic_add(p, -1);
                    f.if_(f.ne(old, f.i64(1)), |f| f.ret_void());
                });
            }
            for (i, ft) in fields.iter().enumerate() {
                if is_heap(ft) {
                    let fp = f.field(st, p, i as u32 + 2);
                    let v = f.load(f.cx.llty(ft), fp);
                    f.release(ft, v);
                }
            }
            f.call(f.cx.libc("free"), &[p.into()]);
            f.ret_void();
        })
    }
}

impl<'a, 'ctx> F<'a, 'ctx> {
    /// Purpose: This function takes a reference to a value, when its type has one.
    ///
    /// Inputs:
    /// - `t`: the value's type.
    /// - `v`: the value.
    ///
    /// Outputs: none.
    pub fn retain(&self, t: &Ty, v: BasicValueEnum<'ctx>) {
        if is_heap(t) {
            self.call(self.cx.retain_fn(), &[v]);
        }
    }

    /// Purpose: This function gives up a reference to a value, freeing it when
    /// it was the last.
    ///
    /// Inputs:
    /// - `t`: the value's type.
    /// - `v`: the value.
    ///
    /// Outputs: none.
    pub fn release(&self, t: &Ty, v: BasicValueEnum<'ctx>) {
        if is_heap(t) {
            self.call(self.cx.release_fn(t), &[v]);
        }
    }

    /// Purpose: This function frees an object whose count reached zero.
    ///
    /// Inputs:
    /// - `t`: its type, not optional.
    /// - `p`: the object.
    ///
    /// Outputs: none.
    fn destroy(&self, t: &Ty, p: PointerValue<'ctx>) {
        let free = self.cx.libc("free");
        match t {
            Ty::Str | Ty::Bytes => {
                // A string a prompt dereferenced ends its KV cache sequence,
                // through the hook a program that runs a model installs.
                let word = self.load_i64(self.at_c(p, STR_TRUST));
                let owns = self.ne(self.and(word, self.i64(STR_OWNS_SEQ)), self.i64(0));
                self.if_(owns, |f| {
                    let hook = f.load_ptr(f.cx.prompt_hook());
                    f.if_(f.not(f.is_null(hook)), |f| {
                        let ty = f.cx.ctx.void_type().fn_type(&[f.cx.ptrt().into()], false);
                        f.b.build_indirect_call(ty, hook, &[p.into()], "").expect("positioned");
                    });
                });
                self.call(free, &[p.into()]);
            }
            Ty::Array(el) => {
                let data = self.load_ptr(self.at_c(p, ARR_DATA));
                if is_heap(el) {
                    let len = self.load_i64(self.at_c(p, LEN));
                    let et = self.cx.llty(el);
                    self.for_range(self.i64(0), len, |f, i, _| {
                        let v = f.load(et, f.elem(et, data, i));
                        f.release(el, v);
                    });
                }
                self.call(free, &[data.into()]);
                self.call(free, &[p.into()]);
            }
            Ty::Map(vt) => {
                let len = self.load_i64(self.at_c(p, LEN));
                let keys = self.load_ptr(self.at_c(p, DICT_KEYS));
                let vals = self.load_ptr(self.at_c(p, DICT_VALS));
                let et = self.cx.llty(vt);
                self.for_range(self.i64(0), len, |f, i, _| {
                    let k = f.load(f.cx.ptrt(), f.elem(f.cx.ptrt(), keys, i));
                    f.release(&Ty::Str, k);
                    if is_heap(vt) {
                        let v = f.load(et, f.elem(et, vals, i));
                        f.release(vt, v);
                    }
                });
                for off in [DICT_KEYS, DICT_VALS, DICT_INDEX] {
                    let b = self.load_ptr(self.at_c(p, off));
                    self.call(free, &[b.into()]);
                }
                self.call(free, &[p.into()]);
            }
            Ty::Struct(_) | Ty::Error => {
                let tid = self.type_id(p);
                let default = self.block();
                let end = self.block();
                let names: Vec<String> = self.cx.structs.iter().map(|s| s.name.clone()).collect();
                let mut cases: Vec<(IntValue, inkwell::basic_block::BasicBlock)> = Vec::new();
                let mut bodies = Vec::new();
                for (i, n) in names.iter().enumerate() {
                    let b = self.block();
                    cases.push((self.i64(i as i64), b));
                    bodies.push((b, n.clone()));
                }
                self.switch(tid, default, &cases);
                for (b, n) in bodies {
                    self.position(b);
                    let d = self.cx.destroy_struct_fn(&n);
                    self.call(d, &[p.into()]);
                    self.br(end);
                }
                self.position(default);
                self.call(free, &[p.into()]);
                self.br(end);
                self.position(end);
            }
            Ty::Handle(el) => {
                self.call(self.cx.chan_free_fn(el), &[p.into()]);
            }
            Ty::Future(_) => {
                // A job frees itself through the function it carries, which
                // knows its result type.
                let free = self.load_ptr(self.at_c(p, crate::codegen::tasks::FREE));
                let ty = self.cx.ctx.void_type().fn_type(&[self.cx.ptrt().into()], false);
                self.b.build_indirect_call(ty, free, &[p.into()], "").expect("positioned");
            }
            _ => {}
        }
    }
}
