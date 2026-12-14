//! The driver: one file's tree in, a binary out.
//!
//! `cli/build.rs` lexes and parses the entry file and runs the per-file pass,
//! `typechecker/resolve.rs`. `compile` takes it from there, one step per
//! directory:
//!
//! 1. `mir::imports` merges every file the program imports into one tree,
//!    then the class rules run, struct defaults are filled, and each `?p` is
//!    rewritten into a call into the inference prelude.
//! 2. `typechecker::infer` gives every value one static type.
//! 3. `mir::lower` lowers the tree and the checker's answer into MIR, and
//!    `mir::taskcheck` refuses tasks that would race.
//! 4. `codegen` turns MIR into LLVM IR, and LLVM turns that into object
//!    files, taking the std library's compiled instances from the cache under
//!    `~/.jade/lib` when the caller names one.
//! 5. `link` joins the object files and the C library into the binary.
//!
//! `would_build` runs steps 1 to 3, for `jade check`. `--emit ir`, `--emit
//! mir` and `--emit asm` stop before linking and print the text instead.
//!
//! All of it runs in-process. This used to be a client for a build daemon on
//! `$HOME/.jade/build.sock`, when code generation lived in another
//! repository; a daemon built from an older commit resolved imports
//! differently from the CLI calling it, and stayed silent until the two
//! disagreed. Now there is one resolver, one code path and one version. The
//! cost is that building `jade` needs LLVM 18; running a released binary
//! does not, since LLVM is linked in.

use std::collections::HashMap;
use std::path::Path;

use crate::frontend::ast::Program;
use crate::mir::imports;
use crate::typechecker::infer::native::NativeSig;

/// What a build produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Emit {
    /// A native executable linked against the C library alone.
    #[default]
    Binary,
    /// The LLVM IR, unoptimized.
    Ir,
    /// The MIR, as text.
    Mir,
    /// The assembly LLVM writes for this machine, optimized as a binary is.
    Asm,
    /// The GPU kernels a program that runs a model carries: PTX for an
    /// NVIDIA GPU, optimized, or the Metal source on a Mac.
    Kernels,
}

/// What `compile` produces besides the artifact.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompileOutcome {
    /// The IR, MIR or assembly text, when that was asked for.
    pub text: Option<String>,
}

/// Purpose: This struct holds a program with its imports merged and its
/// defaults filled, ready for the checker.
pub(crate) struct Merged {
    program: Program,
    /// The Rust packages' staticlib, when the program calls one.
    rust: Option<crate::rustpkg::Link>,
    sigs: HashMap<String, NativeSig>,
    /// The start each promptkit model's prompts share, which that model's
    /// copy of the prelude pins.
    pinned: HashMap<String, String>,
    /// The program's grammars, by id, which become token tables for each
    /// model once its plan is read.
    pub(crate) grammars: Vec<crate::gbnf::Dfa>,
}

/// Purpose: This function merges a program's imports and applies the rules
/// that run before the checker.
///
/// Inputs:
/// - `program`: the entry file's tree, after the per-file pass.
/// - `source_path`: where it is, which imports resolve from; `None` for a
///   program with no file.
///
/// Outputs: the merged program, or why import resolution or the class rules
/// refused it.
pub(crate) fn merge(
    program: Program,
    source_path: Option<&Path>,
) -> Result<Merged, imports::ResolveError> {
    let (mut program, rust, sigs) = match source_path {
        Some(src) => {
            let r = imports::resolve_and_namespace(program.stmts, src)?;
            (Program { stmts: r.stmts }, r.rust, r.native_sigs)
        }
        // A program with no file has no imports to resolve, but a std package
        // written in Jade that it uses is loaded all the same.
        None if imports::uses_library(&program.stmts) => {
            let stmts = imports::namespace_program(program.stmts)?;
            (Program { stmts }, None, HashMap::new())
        }
        None => (program, None, HashMap::new()),
    };
    // Class member rules read what literals wrote, so they run before the
    // defaults are filled in. See `typechecker::infer::members`.
    crate::typechecker::infer::check_members(&program)
        .map_err(|e| imports::ResolveError::Program(e.to_string()))?;
    crate::typechecker::resolve::fill_struct_literal_defaults(&mut program)
        .map_err(|e| imports::ResolveError::Program(e.to_string()))?;
    // Each `?p` becomes a call into the inference prelude, added here.
    let injected = crate::infer::rewrite::inject_routed(program.stmts)
        .map_err(imports::ResolveError::Program)?;
    program.stmts = injected.stmts;
    let (pinned, grammars) = (injected.pinned, injected.grammars);
    // The prelude's library modules, if it used one the program uses too,
    // are defined once.
    program.stmts = crate::stdlib::dedupe(program.stmts);
    Ok(Merged { program, rust, sigs, pinned, grammars })
}

/// Purpose: This function lowers a merged program to MIR and runs the passes
/// over it.
///
/// Inputs:
/// - `m`: the merged program.
///
/// Outputs: the MIR, or the first error.
pub(crate) fn lower(m: &Merged) -> Result<crate::mir::Program, String> {
    let mut program = m.program.clone();
    let mut typed = crate::typechecker::infer::check_program_with(&program, &m.sigs)
        .map_err(|e| e.to_string())?;
    // A program whose prompts name models sends each dereference to the
    // prelude's copy for its prompt's model, which the types say, by node, and
    // is checked again with the copies.
    if !typed.models.is_empty() {
        let mut by_node: HashMap<usize, Vec<crate::typechecker::infer::Ty>> = HashMap::new();
        for ((_, a), t) in &typed.types {
            by_node.entry(*a).or_default().push(t.clone());
        }
        if crate::infer::rewrite::route(&mut program.stmts, &by_node, &m.pinned)? {
            typed = crate::typechecker::infer::check_program_with(&program, &m.sigs)
                .map_err(|e| e.to_string())?;
        }
    }
    let program = &program;
    crate::typechecker::movecheck::check(program, &typed).map_err(|e| e.to_string())?;
    let mir = crate::mir::lower_program_with(program, &typed, m.rust.clone(), &m.sigs)
        .map_err(|e| e.to_string())?;
    crate::mir::taskcheck::check(&mir).map_err(|e| e.to_string())?;
    Ok(mir)
}

/// Purpose: This function says whether a program would build, running every
/// step of `compile` short of LLVM.
///
/// Inputs:
/// - `program`: the entry file's tree, after the per-file pass.
/// - `source_path`: where it is.
///
/// Outputs: `Ok(())`, or the error `jade build` would report. An import that
/// does not resolve is not reported here: it means a dependency is not
/// installed yet, which `jade check`'s import walk says in better words.
pub fn would_build(program: &Program, source_path: Option<&Path>) -> Result<(), String> {
    let merged = match merge(program.clone(), source_path) {
        Ok(m) => m,
        Err(imports::ResolveError::Unresolved(_)) => return Ok(()),
        Err(imports::ResolveError::Program(m)) => return Err(m),
    };
    lower(&merged).map(|_| ())
}

/// Purpose: This function compiles a program.
///
/// Inputs:
/// - `program`: the entry file's tree, after the per-file pass.
/// - `source_path`: where it is, which imports resolve from.
/// - `output_path`: the binary to write.
/// - `emit`: what to produce.
/// - `lib_cache`: where compiled std library instances are kept and reused,
///   `crate::codegen::default_lib_cache()` for `jade build`; `None` compiles
///   the library with the program every time. `--emit ir`, `--emit mir`,
///   `--emit asm` and `--emit kernels` never use it.
///
/// Outputs: the IR, MIR or assembly text when asked for it, or the first
/// error.
pub fn compile(
    program: Program,
    source_path: Option<&Path>,
    output_path: &Path,
    emit: Emit,
    lib_cache: Option<&Path>,
) -> Result<CompileOutcome, String> {
    let merged = merge(program, source_path).map_err(|e| e.to_string())?;
    let mut mir = lower(&merged)?;
    if emit != Emit::Mir && mir.runs_a_model() {
        let (mut plan, mut more) = model_plans(&mir, source_path)?;
        for p in std::iter::once(&mut plan).chain(more.iter_mut()) {
            let n_vocab = p.n_vocab as usize;
            p.grammar = crate::infer::grammar::tables(
                &merged.grammars,
                &p.pieces,
                &p.added,
                &p.stops,
                n_vocab,
            );
        }
        mir.infer = Some(plan);
        mir.more = more;
    }
    match emit {
        Emit::Mir => Ok(CompileOutcome { text: Some(mir.to_string()) }),
        Emit::Ir => Ok(CompileOutcome { text: Some(crate::codegen::ir(&mir)?) }),
        Emit::Asm => Ok(CompileOutcome { text: Some(crate::codegen::asm(&mir)?) }),
        Emit::Kernels => Ok(CompileOutcome { text: Some(crate::codegen::kernels(&mir)?) }),
        Emit::Binary => {
            binary(&mir, output_path, lib_cache)?;
            Ok(CompileOutcome { text: None })
        }
    }
}

/// Purpose: This function turns MIR into a binary: codegen writes the object
/// files, through LLVM, and the linker joins them and the C library into the
/// program.
///
/// Inputs:
/// - `mir`: the program.
/// - `out`: the binary to write.
/// - `lib_cache`: where compiled std library instances are kept, or `None`
///   to compile the library into the program's own object.
///
/// Outputs: what the build did with the library cache, or the first error.
pub fn binary(
    mir: &crate::mir::Program,
    out: &Path,
    lib_cache: Option<&Path>,
) -> Result<crate::codegen::Report, String> {
    let objects = crate::codegen::objects(mir, out, lib_cache)?;
    let linked = crate::link::link(&objects.files, out, mir.rust.as_ref());
    objects.remove();
    let mut report = objects.report;
    if let Err(e) = linked {
        if report.hits() == 0 {
            return Err(e);
        }
        // A cached object that does not link may be damaged, the one thing a
        // cache adds, so the build tries once more with the library compiled
        // into the program's object.
        let whole = crate::codegen::objects(mir, out, None)?;
        let again = crate::link::link(&whole.files, out, mir.rust.as_ref());
        whole.remove();
        again?;
        report.relinked = Some(e);
    }
    if let Some(root) = lib_cache {
        report.warn(root);
    }
    Ok(report)
}

/// Purpose: This function reads the plan of the model a program runs.
///
/// Inputs:
/// - `source_path`: the program's file, whose project may name the model.
///
/// Outputs: the plan, or a message: the machine cannot run a model yet, dovata
/// is not running, or its plan describes what the kernels cannot run.
fn model_plan(
    source_path: Option<&Path>,
    named: Option<&str>,
) -> Result<crate::infer::plan::InferPlan, String> {
    let mut plan = model_plan_of(source_path, named)?;
    // jade.toml's `evict`, for the program's own model.
    let section = source_path.and_then(|p| p.parent()).and_then(|d| {
        let d = if d.as_os_str().is_empty() { Path::new(".") } else { d };
        crate::project::find_model_section_from(&std::path::absolute(d).ok()?)
    });
    let ours = section.as_ref().is_some_and(|s| named.is_none() || s.name.as_deref() == named);
    if ours && section.as_ref().is_some_and(|s| s.save_prompts == Some(true)) {
        plan.saved = Some(crate::infer::saved::model_key(&plan)?);
    }
    if let Some(e) = section.and_then(|s| s.evict).filter(|_| ours) {
        plan.evict = match e.as_str() {
            "lru" => crate::infer::plan::Evict::Lru,
            "none" => crate::infer::plan::Evict::None,
            other => {
                return Err(format!(
                    "jade.toml's [model] evict is \"lru\" or \"none\", not {other:?}"
                ));
            }
        };
    }
    Ok(plan)
}

/// Purpose: This function reads the plan of the model a program runs, as
/// the scripted model or dovata gives it.
fn model_plan_of(
    source_path: Option<&Path>,
    named: Option<&str>,
) -> Result<crate::infer::plan::InferPlan, String> {
    use crate::infer::plan::Gpu;
    // Tests build against the scripted model, on any machine, with no dovata.
    if crate::infer::scripted::enabled() {
        let name = source_path.and_then(|p| p.parent()).and_then(|d| {
            let d = if d.as_os_str().is_empty() { Path::new(".") } else { d };
            crate::project::find_model_name_from(&std::path::absolute(d).ok()?)
        });
        let name = named.map(str::to_string).or(name).unwrap_or_else(|| "scripted".to_string());
        return crate::infer::scripted::plan(&name);
    }
    let apple = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let linux = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    if !apple && !linux {
        return Err("this program dereferences a prompt, and prompts compile for Apple \
                    Silicon Macs and for NVIDIA GPUs on x86-64 Linux only so far"
            .to_string());
    }
    // The nearest jade.toml that names a model, a project's or a config-only one. A
    // bare file name's parent is empty: the current directory.
    let name = source_path.and_then(|p| p.parent()).and_then(|d| {
        let d = if d.as_os_str().is_empty() { Path::new(".") } else { d };
        crate::project::find_model_name_from(&std::path::absolute(d).ok()?)
    });
    let name = named.map(str::to_string).or(name);
    let plan = crate::infer::plan::from_dovata(name.as_deref())?;
    match plan.gpu {
        Gpu::Apple if !apple => Err(format!(
            "dovata holds {} in host memory, and on Linux a program runs a model on an NVIDIA \
             GPU only; add it to dovata without --cpu to hold it in VRAM",
            plan.model
        )),
        Gpu::Nvidia if !linux => Err(format!(
            "dovata holds {} in VRAM on an NVIDIA GPU, which a program runs on Linux only",
            plan.model
        )),
        Gpu::Scripted => unreachable!("dovata gives no scripted plan"),
        _ => Ok(plan),
    }
}

/// Purpose: This function words the error reading a program's own model gave.
///
/// Inputs:
/// - `e`: the error.
/// - `named`: the other models the program names.
///
/// Outputs: the error, saying it is the program's own model when it names others.
fn own_model_error(e: String, named: &[String]) -> String {
    if named.is_empty() {
        e
    } else {
        format!(
            "this program runs its own model too, for an undecorated prompt or a \
             dovata::kv or dovata::experts call without model =: {e}"
        )
    }
}

/// Purpose: This function reads the plan of every model a program runs: its
/// own, the one jade.toml names, when an undecorated prompt or a `dovata::kv`
/// call without `model =` runs it, and each model `promptkit.model` named.
/// Each runs in the program on a runtime of its own, in one GPU context.
///
/// Inputs:
/// - `mir`: the program.
/// - `source_path`: the program's file, whose project may name its model.
///
/// Outputs: the first model's plan and the others', or a message: a model
/// dovata does not hold, one on another GPU, or one whose chat template
/// promptkit cannot use.
fn model_plans(
    mir: &crate::mir::Program,
    source_path: Option<&Path>,
) -> Result<(crate::infer::plan::InferPlan, Vec<crate::infer::plan::InferPlan>), String> {
    let (own, named) = mir.models_run();
    let mut plans = Vec::new();
    if own || named.is_empty() {
        let p = model_plan(source_path, None).map_err(|e| own_model_error(e, &named))?;
        plans.push(p);
    }
    for n in &named {
        if plans.iter().any(|p: &crate::infer::plan::InferPlan| p.model == *n) {
            continue;
        }
        plans.push(model_plan(source_path, Some(n))?);
    }
    for n in &named {
        let p = plans.iter().find(|p| p.model == *n).expect("read above");
        if let Some(why) = &p.turns_why {
            return Err(format!("dovata::promptkit cannot build prompts for {n}: {why}"));
        }
    }
    let first = plans.remove(0);
    if let Some(other) = plans.iter().find(|p| p.gpu != first.gpu) {
        return Err(format!(
            "{} and {} are held for different GPUs; a program runs its models on one",
            first.model, other.model
        ));
    }
    Ok((first, plans))
}

/// Compile `program` to `out`.
///
/// `source_path` anchors import resolution: imports resolve relative to the file
/// being compiled, not the working directory. `lib_cache` is where compiled std
/// library instances are kept, `crate::codegen::default_lib_cache()` for the
/// CLI; tests pass a directory of their own, or `None` for no cache. An IR,
/// MIR or assembly emit is written to stdout.
pub fn build(
    program: &Program,
    source_path: &Path,
    out: &Path,
    emit: Emit,
    lib_cache: Option<&Path>,
) -> Result<(), String> {
    let outcome = compile(program.clone(), Some(source_path), out, emit, lib_cache)?;
    if let Some(text) = outcome.text {
        crate::stdio::write_str(&text);
        crate::stdio::flush();
    }
    Ok(())
}

#[cfg(test)]
mod tests;
