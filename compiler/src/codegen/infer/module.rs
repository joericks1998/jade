//! The inference module: the code that runs a model, compiled apart from the
//! program that calls it.
//!
//! A program that dereferences a prompt carries the prelude, the `dovata`
//! library functions it calls, the model's tables and the code behind
//! `__infer`. None of it changes when the program is edited, and it takes
//! LLVM seconds, so a build with the library cache puts it in a module of its
//! own and keeps the object under the SHA-256 of the module's IR, as it keeps
//! a std library instance's (`libcache/`).
//!
//! The module is built like a library instance's: it declares the shared
//! state and the class-dependent functions it uses, and the program defines
//! them (`libcache/shared.rs`). It may also call a function or read a global
//! that stays in the program, such as `pinned_text`, which holds the
//! program's own text. [`Outside`] declares each one as it is asked for, and
//! the program then exports exactly those.

use std::cell::RefCell;
use std::collections::BTreeSet;

use inkwell::module::Linkage;
use inkwell::values::{BasicValueEnum, FunctionValue, GlobalValue};
use inkwell::{GlobalVisibility, ThreadLocalMode};

use crate::codegen::libcache::plan::{self, Kind, LibPlan};
use crate::codegen::{Cx, func};
use crate::mir::{self, InferFn, Ty};

/// The prelude function that gives the program's own text, so it compiles
/// with the program: in the inference module it would change the key with
/// every edit of a prompt.
const PROGRAM_TEXT: &str = "pinned_text";

/// Purpose: This function says whether a function goes in the inference
/// module: it is the prelude's or a `dovata` package's, and holds none of the
/// program's text.
///
/// Inputs:
/// - `f`: the function.
///
/// Outputs: true when it does.
pub(in crate::codegen) fn belongs(f: &mir::Func) -> bool {
    let name = f.name.split('(').next().unwrap_or(&f.name);
    let Some((name, id)) = name.rsplit_once('$') else { return false };
    let Ok(id) = id.parse::<u32>() else { return false };
    if id == crate::infer::rewrite::PRELUDE_ID {
        return name != PROGRAM_TEXT;
    }
    crate::stdlib::by_id(id).is_some_and(|l| l.root == "dovata")
}

/// Purpose: This struct declares, in the inference module, what its functions
/// use of the rest of the program, the first time each is asked for.
pub(in crate::codegen) struct Outside<'a, 'ctx> {
    cx: &'a Cx<'ctx>,
    prog: &'a mir::Program,
    funcs: RefCell<BTreeSet<usize>>,
    globals: RefCell<BTreeSet<usize>>,
}

impl<'ctx> Outside<'_, 'ctx> {
    /// Purpose: This function returns the declaration of a function another
    /// module defines.
    pub(in crate::codegen) fn func(&self, id: usize) -> FunctionValue<'ctx> {
        let f = &self.prog.funcs[id];
        let name = plan::symbol(&f.name);
        self.funcs.borrow_mut().insert(id);
        let made = self.cx.module.get_function(&name);
        made.unwrap_or_else(|| self.cx.declare_lib(&name, self.cx.fn_type(f)))
    }

    /// Purpose: This function returns the declaration of a Jade global, which
    /// the program's module defines.
    pub(in crate::codegen) fn global(&self, id: usize) -> GlobalValue<'ctx> {
        let g = &self.prog.globals[id];
        let name = format!("jade.global.{}", g.name);
        self.globals.borrow_mut().insert(id);
        if let Some(made) = self.cx.module.get_global(&name) {
            return made;
        }
        let made = self.cx.module.add_global(self.cx.llty(&g.ty), None, &name);
        made.set_linkage(Linkage::External);
        made.set_visibility(GlobalVisibility::Hidden);
        made
    }
}

/// Purpose: This struct holds the ids of the program's functions and globals
/// the inference module uses, for the program's module to export.
pub(in crate::codegen) struct Used {
    pub funcs: BTreeSet<usize>,
    pub globals: BTreeSet<usize>,
}

/// Purpose: This function makes the inference module and lowers into it every
/// function the plan puts there. What the program asks of it later, through
/// [`Cx::inference_fn`], is added then.
///
/// Inputs:
/// - `cx`: the program's module.
/// - `prog`, `plan`: the program and how each function is compiled.
///
/// Outputs: the module, and what it uses of the program's.
pub(in crate::codegen) fn build<'ctx>(
    cx: &Cx<'ctx>,
    prog: &mir::Program,
    plan: &LibPlan,
) -> (Cx<'ctx>, Used) {
    let inner = Cx::inference(cx.ctx, prog);
    let mut funcs: Vec<Option<FunctionValue>> = vec![None; prog.funcs.len()];
    for (i, f) in prog.funcs.iter().enumerate() {
        if plan.kind(i) == Kind::Inference {
            funcs[i] = Some(inner.declare_lib(&plan::symbol(&f.name), inner.fn_type(f)));
        }
    }
    let used = {
        let outside = Outside {
            cx: &inner,
            prog,
            funcs: RefCell::new(BTreeSet::new()),
            globals: RefCell::new(BTreeSet::new()),
        };
        let env = func::Env { prog, funcs: &funcs, globals: &[], outside: Some(&outside) };
        for (i, f) in prog.funcs.iter().enumerate() {
            if plan.kind(i) == Kind::Inference
                && let Some(fv) = funcs[i]
            {
                func::lower(&inner, &env, f, fv);
            }
        }
        Used { funcs: outside.funcs.take(), globals: outside.globals.take() }
    };
    inner.model.set(0);
    (inner, used)
}

/// Purpose: This function makes a global or function one module defines
/// visible to the program's other objects, and to nothing outside the binary.
pub(in crate::codegen) fn export(g: GlobalValue<'_>) {
    g.set_linkage(Linkage::External);
    g.set_visibility(GlobalVisibility::Hidden);
    if g.is_thread_local() {
        g.set_thread_local_mode(Some(ThreadLocalMode::InitialExecTLSModel));
    }
}

impl<'ctx> Cx<'ctx> {
    /// Purpose: This function returns one of inference's functions to the
    /// program's code: built in this module, or built in the inference module
    /// and declared here when the program has one.
    ///
    /// Inputs:
    /// - `get`: returns the function from the module it is given.
    ///
    /// Outputs: the function, to call from this module.
    pub(in crate::codegen) fn inference_fn(
        &self,
        get: impl FnOnce(&Cx<'ctx>) -> FunctionValue<'ctx>,
    ) -> FunctionValue<'ctx> {
        let Some(inner) = self.inference.as_deref() else { return get(self) };
        let before = inner.model.replace(self.model.get());
        let made = get(inner);
        inner.model.set(before);
        export(made.as_global_value());
        let name = made.get_name().to_string_lossy().into_owned();
        let here = self.module.get_function(&name);
        here.unwrap_or_else(|| self.declare_lib(&name, made.get_type()))
    }

    /// Purpose: This function returns `jade.infer.op.<m>`, which performs one
    /// of the prelude's operations in the inference module for code outside it.
    ///
    /// Inputs:
    /// - `m`: the operation.
    /// - `ret`: the type of its value.
    /// - `args`: its operands, for their types.
    ///
    /// Outputs: the function.
    pub(super) fn infer_op_fn(
        &self,
        m: InferFn,
        ret: &Ty,
        args: &[BasicValueEnum<'ctx>],
    ) -> FunctionValue<'ctx> {
        let params: Vec<_> = args.iter().map(|a| a.get_type()).collect();
        self.inference_fn(|cx| {
            cx.support(&format!("jade.infer.op.{m:?}"), Some(cx.llty(ret)), &params, |f| {
                let args: Vec<_> = (0..params.len() as u32).map(|i| f.param(i)).collect();
                let (v, _) = f.cx.infer_op(f, m, &args);
                f.ret(v);
            })
        })
    }

    /// Purpose: This function defines, in the program's module, the shared
    /// state and functions the inference module has declared so far.
    pub(in crate::codegen) fn define_for_inference(&self) {
        let Some(inner) = self.inference.as_deref() else { return };
        for (name, shared) in inner.take_refs() {
            self.define_shared(&name, shared);
            let global = self.module.get_global(&name);
            let func = self.module.get_function(&name).map(|f| f.as_global_value());
            if let Some(g) = global.or(func) {
                export(g);
            }
        }
    }
}
