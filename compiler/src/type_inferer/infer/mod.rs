//! Whole-program type inference for Jade 2.0's static values.
//!
//! The inferer works out one concrete type for every value in a program, so the
//! backend can compile ints to registers and structs to fixed layouts with no
//! type tags. It needs no annotations. A function's parameter types come from
//! each call: `add(1, 2)` checks `add`'s body with both parameters `int`, and
//! `add(1.5, 2.0)` checks it again with both `float`. Each distinct set of
//! argument types is an *instance*, and the backend compiles one copy per
//! instance.
//!
//! ## How it settles
//!
//! Types flow in every direction: `let xs = []` learns its element type from a
//! `push` three functions away. So the inferer does not try to get everything
//! right in one walk. Every value lives in a slot in [`ty::Store`], slots only
//! ever widen, and the inferer repeats a pass over `main` and every instance it
//! reaches until a whole pass changes no slot. Errors are collected only on the
//! last pass, once every type has settled; a type that is merely not known yet
//! on an early pass is not an error.
//!
//! Slots are cached per instance by the ID of the IR node that made
//! them, so a second pass reuses the first pass's slots instead of making new
//! ones. That is what makes "nothing changed" mean the types have settled.
//!
//! ## Where it sits
//!
//! It runs on the whole program after imports are merged and struct defaults
//! are filled, in `build::compile`, and a program it rejects does not build.
//! See `design/v2-static-values.md` for the rules it enforces and why.

mod builtins;
pub(crate) mod check;
mod members;
pub mod native;
mod ty;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};

use crate::frontend::error::{JadeError, Span};
use crate::ir::{Expr, ExprKind, FnKind, Ir, Stmt, StructFieldDef};

pub(crate) use builtins::canonical;
pub use members::check_members;
use ty::Store;
pub use ty::{FnTy, FuncRef, SizedNum, Ty, display_name as display_type_name, with_article};

/// The most instances one function may have. A function that calls itself with
/// a different type every time, such as `f(x)` calling `f([x])`, would make
/// instances forever; this is where that is refused.
const MAX_INSTANCES_PER_FN: usize = 64;

/// The most passes the inferer makes before it calls the types unsettled.
const MAX_PASSES: usize = 200;

/// Purpose: This enum names the code an instance checks.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FnKey {
    /// The program's top-level statements.
    Main,
    /// A top-level `fn` or `async fn`, by its global name.
    Named(String),
    /// A method, by the struct whose `extend` block defines it and its name.
    Method(String, String),
}

/// Purpose: This struct holds an instance's identity: the code and the
/// argument types it was checked with.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct InstKey {
    pub func: FnKey,
    pub args: Vec<Ty>,
}

/// Purpose: This struct holds one function's definition, as the inferer reads it.
#[derive(Debug, Clone)]
struct FnInfo<'a> {
    /// The name as the program wrote it, possibly mangled by the import pass.
    name: String,
    params: &'a [(String, Option<Expr>)],
    body: &'a [Stmt],
    is_async: bool,
    is_generator: bool,
    /// `fn`, `decorator fn` or `pipe fn`.
    kind: FnKind,
}

/// Purpose: This struct holds what the inferer knows about one struct type.
#[derive(Debug, Clone, Default)]
struct StructInfo {
    /// Every field, inherited ones included, in layout order.
    fields: Vec<String>,
    /// Fields declared `prompt`.
    prompt_fields: HashSet<String>,
    /// Direct parents, as written.
    parents: Vec<String>,
    /// Members marked `pub`, or `None` for a built-in struct, whose
    /// members are all public.
    public: Option<HashSet<String>>,
    /// Methods the body declares without defining.
    declared: Vec<String>,
}

struct DeclaredSignature {
    params: Vec<(usize, String, Ty)>,
    result: Option<Ty>,
    span: Span,
}

/// Purpose: This struct holds one instance's state across passes.
#[derive(Debug, Clone)]
struct Instance {
    /// The parameter types, slots shared with the call that made the instance.
    params: Vec<Ty>,
    /// The return slot. For a generator it holds nil and `elem` is the stream.
    ret: Ty,
    /// For a generator, the slot every `yield` joins into.
    elem: Option<Ty>,
    /// Slots made while checking this instance, by syntax node ID.
    slots: HashMap<usize, Ty>,
    /// The pass this instance was last checked in.
    checked_in: usize,
}

/// Purpose: This struct holds what a call or name resolved to, for the backend.
#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    /// A direct call to one instance.
    Instance(InstKey),
    /// A method call dispatched on the receiver's actual struct type: one
    /// instance per type the receiver may hold.
    Dispatch(Vec<(String, InstKey)>),
    /// A builtin or std package function, by its name.
    Builtin(String),
}

/// Purpose: This struct holds one struct type's layout as the backend needs it.
#[derive(Debug, Clone)]
pub struct StructType {
    /// Every field, inherited ones first, with its resolved type. A prompt
    /// field's type is `Ty::Prompt`.
    pub fields: Vec<(String, Ty)>,
    /// Every ancestor, nearest first.
    pub ancestors: Vec<String>,
    /// Direct parents, as written.
    pub parents: Vec<String>,
}

/// Purpose: This struct holds the whole checker's state.
pub struct TypeInferer<'a> {
    annotations: Vec<(String, Ty, Ty, Span)>,
    signatures: HashMap<FnKey, DeclaredSignature>,
    typed_definitions: Vec<InstKey>,
    store: Store,
    /// What each Rust package function takes and returns, by its
    /// `__native$<pkg>$<fn>` name. See `native.rs`.
    natives: HashMap<String, native::NativeSig>,
    fns: HashMap<String, FnInfo<'a>>,
    /// Methods by (defining struct, method name).
    methods: HashMap<(String, String), FnInfo<'a>>,
    structs: HashMap<String, StructInfo>,
    /// The slot of each field, by the struct that owns it and its name. An
    /// inherited field shares its owner's slot, so a child and its parent
    /// always agree on a field's type.
    field_slots: HashMap<(String, String), Ty>,
    /// Struct types some literal or decode constructs, for method dispatch.
    constructed: HashSet<String>,
    /// Literal field defaults, joined into their field's slot: a declared
    /// default is a value the field can hold, even where every literal sets it.
    field_defaults: Vec<(String, String, Ty)>,
    /// Each field's declared default, by class and field. A copy-with literal
    /// whose base's class lacks a field takes the field's default instead.
    default_exprs: HashMap<(String, String), &'a Expr>,
    /// Global variable slots.
    globals: HashMap<String, Ty>,
    /// Each class member's decorators, with whether the member is a field and
    /// where its class is: `(class, member, decorators, is_field, span)`.
    member_decorators: Vec<(String, String, Vec<String>, bool, Span)>,
    /// Std package names, which a variable or function of the same name shadows.
    packages: HashSet<String>,
    instances: HashMap<InstKey, Instance>,
    instance_count: HashMap<FnKey, usize>,
    worklist: Vec<InstKey>,
    top: &'a [Stmt],
    pass: usize,
    final_pass: bool,
    /// Slots a number literal met while they were still empty, each with the
    /// type the literal has when nothing else decides: `int`, or `float` for a
    /// literal with a decimal point. A literal takes the type of a sized slot,
    /// so it waits for the rest of the program to fill the slot first. Rebuilt
    /// each pass; see `TypeInferer::accept`.
    pending_literals: Vec<(Ty, Ty)>,
    /// Every model `promptkit.model` names, which the build checks against
    /// the model dovata holds.
    pub(super) kit_models: std::collections::BTreeSet<String>,
    /// The value slot of each dict `toDict` returns, and of each dict or array
    /// nested in one. A use fills one, and once the passes settle, one nothing
    /// filled is a str; see `builtins.rs`. Kept across passes, since each slot
    /// is cached by its node.
    todict_slots: Vec<Ty>,
    /// Whether a pass left an `==` between an unknown side and a string or
    /// char, in case the code that settles the side has not been checked yet.
    deferred_eq: bool,
    /// Whether such comparisons make their sides one type now, because the
    /// passes have settled and nothing else will.
    force_eq: bool,
    error: Option<JadeError>,
    out: Ir,
    /// Where a program first calls each instance of library code, and what it
    /// called, such as `path.join(int, int)`. An instance one library function
    /// makes for another takes its caller's.
    lib_sites: HashMap<InstKey, (Span, String)>,
    /// The call site of the library instance being checked, if it is one. A
    /// type error inside library code is reported there, naming the function,
    /// since the program's call is what made it.
    lib_site: Option<(Span, String)>,
}

pub fn infer_program(program: Ir) -> Result<Ir, JadeError> {
    infer_program_with(program, &HashMap::new())
}

pub fn infer_program_with(
    program: Ir,
    natives: &HashMap<String, native::NativeSig>,
) -> Result<Ir, JadeError> {
    let mut program = infer_pass(program, natives)?;
    fill_declarations(&mut program);
    Ok(program)
}

pub(crate) fn infer_routed(
    program: Ir,
    natives: &HashMap<String, native::NativeSig>,
    pinned: &HashMap<String, String>,
) -> Result<Ir, String> {
    let mut program = infer_pass(program, natives).map_err(|e| e.to_string())?;
    if !program.models.is_empty() && crate::infer::rewrite::route(&mut program, pinned)? {
        program = infer_pass(program, natives).map_err(|e| e.to_string())?;
    }
    fill_declarations(&mut program);
    Ok(program)
}

fn infer_pass(
    mut program: Ir,
    natives: &HashMap<String, native::NativeSig>,
) -> Result<Ir, JadeError> {
    program.index_nodes();
    let mut c = TypeInferer::new(program.stmts());
    c.natives = natives.clone();
    c.register(program.stmts())?;
    let mut result = c.run()?;
    result.stmts = program.into_stmts();
    let mut bindings = HashMap::new();
    for ((_, id), ty) in &result.slots {
        let common = bindings.entry(*id).or_insert(Some(ty));
        if *common != Some(ty) {
            *common = None;
        }
    }
    crate::ir::visit_nodes(
        &mut result.stmts,
        &mut |stmt| {
            if !matches!(stmt, Stmt::Let { .. }) {
                return;
            }
            let slot = bindings.get(&stmt.binding_id());
            if let (Some(common), Stmt::Let { typ3: ty, .. }) = (slot, stmt) {
                *ty = common.cloned();
            }
        },
        &mut |e| e.typ3 = take_common_type(&mut result.instance_types, e.id),
    );
    result.instance_types.shrink_to_fit();
    Ok(result)
}

// Leave only the expressions that need a different type for each call.
fn take_common_type(types: &mut HashMap<usize, HashMap<InstKey, Ty>>, id: usize) -> Option<Ty> {
    let entries = types.get(&id)?;
    let first = entries.values().next()?;
    if entries.values().any(|ty| ty != first) {
        return None;
    }
    types.remove(&id)?.into_values().next()
}

fn fill_declarations(program: &mut Ir) {
    let mut signatures = InferredSignatures::new();
    for (key, params, result) in &program.instances {
        let signature = signatures.entry(key.func.clone()).or_insert_with(|| {
            let args: Vec<_> = params.iter().cloned().map(Some).collect();
            (args, Some(result.clone()))
        });
        for (slot, ty) in signature.0.iter_mut().zip(params) {
            if slot.as_ref() != Some(ty) {
                *slot = None;
            }
        }
        if signature.1.as_ref() != Some(result) {
            signature.1 = None;
        }
    }
    for stmt in &mut program.stmts {
        match stmt {
            Stmt::Let { name, typ3: ty, value, .. } => {
                *ty = program.globals.get(name).cloned();
                let mut expr = value;
                loop {
                    match &mut expr.kind {
                        crate::ir::ExprKind::Decorator { target, .. } => expr = target,
                        crate::ir::ExprKind::Function(def) => {
                            fill_signature(def, None, &signatures);
                            break;
                        }
                        _ => break,
                    }
                }
            }
            Stmt::StructDef { name, members, .. } => {
                if let Some(layout) = program.structs.get(name) {
                    members.field_types = layout.fields.clone();
                }
            }
            Stmt::ExtendBlock { type_name, methods, .. } => {
                for method in methods {
                    fill_signature(method, Some(type_name), &signatures);
                }
            }
            _ => fill_signature(stmt, None, &signatures),
        }
    }
}

type InferredSignatures = HashMap<FnKey, (Vec<Option<Ty>>, Option<Ty>)>;

fn fill_signature(stmt: &mut Stmt, owner: Option<&str>, signatures: &InferredSignatures) {
    let (name, signature) = match stmt {
        Stmt::FnDef { name, signature, .. } | Stmt::AsyncFnDef { name, signature, .. } => {
            (name, signature)
        }
        _ => return,
    };
    let key = match owner {
        Some(class) => FnKey::Method(class.into(), name.clone()),
        None => FnKey::Named(name.clone()),
    };
    let Some((params, result)) = signatures.get(&key) else { return };
    for (slot, ty) in signature.params.iter_mut().zip(params) {
        if slot.is_none() {
            *slot = ty.clone();
        }
    }
    if signature.result.is_none() {
        signature.result = result.clone();
    }
}

impl<'a> TypeInferer<'a> {
    /// Purpose: This function makes an empty checker for a program's statements.
    ///
    /// Inputs:
    /// - `top`: the program's top-level statements.
    ///
    /// Outputs: the inferer.
    fn new(top: &'a [Stmt]) -> Self {
        TypeInferer {
            annotations: Vec::new(),
            signatures: HashMap::new(),
            typed_definitions: Vec::new(),
            store: Store::default(),
            natives: HashMap::new(),
            fns: HashMap::new(),
            methods: HashMap::new(),
            structs: HashMap::new(),
            field_slots: HashMap::new(),
            constructed: HashSet::new(),
            field_defaults: Vec::new(),
            default_exprs: HashMap::new(),
            globals: HashMap::new(),
            member_decorators: Vec::new(),
            packages: HashSet::new(),
            instances: HashMap::new(),
            instance_count: HashMap::new(),
            worklist: Vec::new(),
            top,
            pass: 0,
            final_pass: false,
            pending_literals: Vec::new(),
            kit_models: Default::default(),
            todict_slots: Vec::new(),
            deferred_eq: false,
            force_eq: false,
            error: None,
            out: Ir::default(),
            lib_sites: HashMap::new(),
            lib_site: None,
        }
    }

    /// Purpose: This function records every top-level definition before checking.
    ///
    /// Inputs:
    /// - `stmts`: the program's top-level statements.
    ///
    /// Outputs: `Ok(())`, or an error for a definition the inferer cannot accept.
    fn register(&mut self, stmts: &'a [Stmt]) -> Result<(), JadeError> {
        builtins::register_builtin_structs(self);
        // The import pass drops a std `use` once it has checked it, so every
        // package name is available here; a variable of the same name still
        // shadows it.
        for pkg in crate::builtins::all_packages() {
            self.packages.insert(pkg.global_name.to_string());
        }
        // Only library code can name the hooks; the per-file pass refuses a
        // program that does.
        self.packages.insert(crate::stdlib::SYS.to_string());
        for s in stmts {
            let declaration = s.definition();
            match declaration {
                Stmt::FnDef { name, params, body, kind, .. }
                | Stmt::AsyncFnDef { name, params, body, kind, .. } => {
                    let is_async = matches!(declaration, Stmt::AsyncFnDef { .. });
                    let kind = *kind;
                    self.store
                        .arities
                        .insert(FuncRef::Named(name.clone()), (params.len(), is_async));
                    self.fns.insert(
                        name.clone(),
                        FnInfo {
                            name: name.clone(),
                            params,
                            body,
                            is_async,
                            is_generator: body_yields(body),
                            kind,
                        },
                    );
                    if matches!(s, Stmt::Let { .. }) {
                        let slot = self.store.fresh();
                        self.globals.insert(name.clone(), slot);
                    }
                }
                Stmt::StructDef { name, fields, parents, members, span } => {
                    for (member, decs) in &members.decorators {
                        let is_field = fields.iter().any(|fd| fd.name() == member);
                        self.member_decorators.push((
                            name.clone(),
                            member.clone(),
                            decs.clone(),
                            is_field,
                            *span,
                        ));
                    }
                    for fd in fields {
                        if let StructFieldDef::Let { name: fname, default } = fd
                            && let Some(t) = default_type(default)
                        {
                            self.field_defaults.push((name.clone(), fname.clone(), t));
                        }
                        if let StructFieldDef::Let { name: fname, default }
                        | StructFieldDef::Prompt { name: fname, default } = fd
                        {
                            self.default_exprs.insert((name.clone(), fname.clone()), default);
                        }
                    }
                    let info = StructInfo {
                        fields: fields.iter().map(|f| f.name().to_string()).collect(),
                        prompt_fields: fields
                            .iter()
                            .filter(|f| matches!(f, StructFieldDef::Prompt { .. }))
                            .map(|f| f.name().to_string())
                            .collect(),
                        parents: parents.clone(),
                        public: Some(members.public.iter().cloned().collect()),
                        declared: members.declared.clone(),
                    };
                    self.structs.insert(name.clone(), info);
                }
                Stmt::ExtendBlock { type_name, methods, span, .. } => {
                    for m in methods {
                        if let Stmt::FnDef { name, params, .. }
                        | Stmt::AsyncFnDef { name, params, .. } = m
                            && name == "drop"
                            && (params.len() != 1 || matches!(m, Stmt::AsyncFnDef { .. }))
                        {
                            return Err(JadeError::TypeError {
                                message: format!(
                                    "{}'s destructor `drop` takes no arguments and is not async; \
                                     the language calls it when the last reference goes",
                                    ty::display_name(type_name)
                                ),
                                span: *span,
                            });
                        }
                        if let Stmt::FnDef { name, params, body, .. }
                        | Stmt::AsyncFnDef { name, params, body, .. } = m
                        {
                            self.methods.insert(
                                (type_name.clone(), name.clone()),
                                FnInfo {
                                    name: name.clone(),
                                    params,
                                    body,
                                    is_async: matches!(m, Stmt::AsyncFnDef { .. }),
                                    is_generator: body_yields(body),
                                    kind: FnKind::Plain,
                                },
                            );
                        }
                    }
                }
                Stmt::Let { name, .. }
                | Stmt::Assign { name, .. }
                | Stmt::PromptDecl { name, .. }
                    if !self.globals.contains_key(name) =>
                {
                    let slot = self.store.fresh();
                    self.globals.insert(name.clone(), slot);
                }
                _ => {}
            }
        }
        self.build_hierarchy();
        self.apply_member_decorators()?;
        self.register_types(stmts, None)
    }

    fn declared_type(&self, ty: &Ty, span: Span) -> Result<Ty, JadeError> {
        if let Ty::Struct(name) = ty
            && !self.structs.contains_key(name)
        {
            return Err(JadeError::TypeError { message: format!("unknown type '{name}'"), span });
        }
        Ok(ty.clone())
    }

    // Resolve names after every class, including forward references, is registered.
    fn register_types(&mut self, stmts: &[Stmt], owner: Option<&str>) -> Result<(), JadeError> {
        for stmt in stmts {
            match stmt.definition() {
                Stmt::Let { name, typ3: Some(ty), span, .. } => {
                    let slot = self.globals[name].clone();
                    self.declare_slot(name.clone(), slot, ty, *span)?;
                }
                Stmt::StructDef { name, members, span, .. } => {
                    for (field, ty) in &members.field_types {
                        if let Some(slot) = self.field_slot(name, field) {
                            self.declare_slot(format!("{name}.{field}"), slot, ty, *span)?;
                        }
                    }
                }
                Stmt::ExtendBlock { type_name, methods, .. } => {
                    self.register_types(methods, Some(type_name))?;
                }
                Stmt::FnDef { name, params, signature, span, .. }
                | Stmt::AsyncFnDef { name, params, signature, span, .. } => {
                    let entry = owner.is_none() && name == "main" && params.is_empty();
                    let inferred =
                        signature.params.iter().all(Option::is_none) && signature.result.is_none();
                    if inferred && !entry {
                        continue;
                    }
                    let key = match owner {
                        Some(class) => FnKey::Method(class.into(), name.clone()),
                        None => FnKey::Named(name.clone()),
                    };
                    if self.signatures.contains_key(&key) {
                        return Err(JadeError::TypeError {
                            message: format!("duplicate definition of '{name}'"),
                            span: *span,
                        });
                    }
                    let mut declared = Vec::new();
                    for (index, (ty, (param, default))) in
                        signature.params.iter().zip(params).enumerate()
                    {
                        let Some(ty) = ty else { continue };
                        let want = self.declared_type(ty, *span)?;
                        if let Some(have) = default.as_ref().and_then(default_type) {
                            Self::verify_type(&mut self.store, param, &have, &want, *span)?;
                        }
                        declared.push((index, param.clone(), want));
                    }
                    let result = signature
                        .result
                        .as_ref()
                        .map(|ty| self.declared_type(ty, *span))
                        .transpose()?;
                    // A complete parameter list lets us check the body even without a caller.
                    if declared.len() + usize::from(owner.is_some()) == params.len() {
                        let mut args = Vec::with_capacity(params.len());
                        if let Some(class) = owner {
                            args.push(Ty::Struct(class.to_string()));
                        }
                        args.extend(declared.iter().map(|(_, _, ty)| ty.clone()));
                        if let Some(instance) = self.instantiate(key.clone(), args, *span) {
                            self.typed_definitions.push(instance);
                        }
                    }
                    self.signatures
                        .insert(key, DeclaredSignature { params: declared, result, span: *span });
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn declare_slot(
        &mut self,
        name: String,
        slot: Ty,
        ty: &Ty,
        span: Span,
    ) -> Result<(), JadeError> {
        let want = self.declared_type(ty, span)?;
        if self.store.join(&slot, &want).is_err() {
            return Self::verify_type(&mut self.store, &name, &slot, &want, span);
        }
        self.annotations.push((name, slot, want, span));
        Ok(())
    }

    fn verify_type(
        store: &mut Store,
        name: &str,
        slot: &Ty,
        want: &Ty,
        span: Span,
    ) -> Result<(), JadeError> {
        let have = store.resolve(slot);
        if have == *want {
            return Ok(());
        }
        if let (Ty::Struct(child), Ty::Struct(parent)) = (&have, want)
            && store.ancestors.get(child).is_some_and(|parents| parents.contains(parent))
        {
            return Ok(());
        }
        Err(JadeError::TypeError { message: format!("{name} expects {want}, got {have}"), span })
    }

    fn check_annotations(&mut self) -> Result<(), JadeError> {
        for (name, slot, want, span) in std::mem::take(&mut self.annotations) {
            Self::verify_type(&mut self.store, &name, &slot, &want, span)?;
        }
        for (key, inst) in &self.instances {
            if inst.checked_in != self.pass {
                continue;
            }
            let Some(sig) = self.signatures.get(&key.func) else { continue };
            let name = self.fn_display(&key.func);
            for (i, param, want) in &sig.params {
                let label = format!("parameter '{param}' of {name}");
                let Some(actual) = inst.params.get(*i) else {
                    return Err(JadeError::TypeError {
                        message: format!("missing {label}"),
                        span: sig.span,
                    });
                };
                Self::verify_type(&mut self.store, &label, actual, want, sig.span)?;
            }
            if let Some(want) = &sig.result {
                let result = inst.elem.as_ref().unwrap_or(&inst.ret);
                Self::verify_type(
                    &mut self.store,
                    &format!("return value of {name}"),
                    result,
                    want,
                    sig.span,
                )?;
            }
        }
        Ok(())
    }

    /// Purpose: This function applies the decorators on class members: a
    /// type decorator gives a field its type, and `pub` was already read.
    ///
    /// Inputs: none.
    ///
    /// Outputs: `Ok(())`, or an error for a decorator a member cannot take.
    fn apply_member_decorators(&mut self) -> Result<(), JadeError> {
        for (class, member, decs, is_field, span) in std::mem::take(&mut self.member_decorators) {
            let c = ty::display_name(&class).to_string();
            for d in &decs {
                let t = match d.as_str() {
                    "int" | "long" => Ty::Int,
                    "float" | "double" => Ty::Float,
                    "str" => Ty::Str,
                    "bool" => Ty::Bool,
                    "char" => Ty::Char,
                    other if SizedNum::from_name(other).is_some() => {
                        Ty::Sized(SizedNum::from_name(other).unwrap_or(SizedNum::Byte))
                    }
                    other if self.structs.contains_key(other) => Ty::Struct(other.to_string()),
                    // A type no program can spell as a decorator, such as `[str]`,
                    // which a Rust struct's class gives its fields.
                    other
                        if let Ok(t) = native::parse_type_in(
                            other,
                            &self.structs.keys().map(|k| (k.clone(), k.clone())).collect(),
                        ) =>
                    {
                        t
                    }
                    other => {
                        return Err(JadeError::TypeError {
                            message: format!(
                                "@{other} on {c}.{member} is not a field type. Use a type such as @int or a class name"
                            ),
                            span,
                        });
                    }
                };
                if !is_field {
                    return Err(JadeError::TypeError {
                        message: format!(
                            "@{d} on the method {c}.{member}: a type decorator goes on a field or a \
                             `let`, and a method takes only pub"
                        ),
                        span,
                    });
                }
                if let Some(slot) = self.field_slot(&class, &member)
                    && self.store.join(&slot, &t).is_err()
                {
                    let have = self.store.resolve(&slot);
                    return Err(JadeError::TypeError {
                        message: format!(
                            "{c}.{member} is declared @{d}, but its default is a {have}"
                        ),
                        span,
                    });
                }
            }
        }
        Ok(())
    }

    /// Purpose: This function works out each struct's ancestors and gives each
    /// field one slot, owned by the struct that declares it.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn build_hierarchy(&mut self) {
        let names: Vec<String> = self.structs.keys().cloned().collect();
        for n in &names {
            let mut line = Vec::new();
            let mut stack: Vec<String> = self.structs[n].parents.clone();
            while let Some(p) = stack.first().cloned() {
                stack.remove(0);
                if line.contains(&p) || &p == n {
                    continue;
                }
                line.push(p.clone());
                if let Some(info) = self.structs.get(&p) {
                    stack.extend(info.parents.clone());
                }
            }
            self.store.ancestors.insert(n.clone(), line);
        }
        for n in &names {
            let fields = self.structs[n].fields.clone();
            for f in fields {
                let owner = self.field_owner(n, &f);
                if !self.field_slots.contains_key(&(owner.clone(), f.clone())) {
                    let slot = self.store.fresh();
                    self.field_slots.insert((owner, f), slot);
                }
            }
        }
        for (s, f, t) in std::mem::take(&mut self.field_defaults) {
            if let Some(slot) = self.field_slot(&s, &f) {
                let _ = self.store.join(&slot, &t);
            }
        }
    }

    /// Purpose: This function finds which struct declares a field: the
    /// furthest ancestor that has it.
    ///
    /// Inputs:
    /// - `s`: the struct the field is read on.
    /// - `field`: the field name.
    ///
    /// Outputs: the owning struct's name, which is `s` when no ancestor has the field.
    fn field_owner(&self, s: &str, field: &str) -> String {
        let ancestors = self.store.ancestors.get(s).cloned().unwrap_or_default();
        ancestors
            .iter()
            .rev()
            .find(|a| self.structs.get(*a).is_some_and(|i| i.fields.iter().any(|f| f == field)))
            .cloned()
            .unwrap_or_else(|| s.to_string())
    }

    /// Purpose: This function returns a struct field's slot, or `None` when the
    /// struct has no such field.
    ///
    /// Inputs:
    /// - `s`: the struct type name.
    /// - `field`: the field name.
    ///
    /// Outputs: the field's slot.
    fn field_slot(&self, s: &str, field: &str) -> Option<Ty> {
        if !self.structs.get(s)?.fields.iter().any(|f| f == field) {
            return None;
        }
        let owner = self.field_owner(s, field);
        self.field_slots.get(&(owner, field.to_string())).cloned()
    }

    /// Purpose: This function runs passes until the types settle, then a final
    /// pass that reports errors and records every type.
    ///
    /// Inputs: none.
    ///
    /// Outputs: the program's types, or its first type error.
    fn run(mut self) -> Result<Ir, JadeError> {
        let mut settled = false;
        for _ in 0..MAX_PASSES {
            let before = self.store.version;
            self.deferred_eq = false;
            self.pending_literals.clear();
            self.one_pass();
            if let Some(e) = self.error.take() {
                return Err(e);
            }
            if self.store.version == before {
                // A comparison waited on a side nothing else settled; one
                // more pass makes both sides one type.
                if self.deferred_eq && !self.force_eq {
                    self.force_eq = true;
                    continue;
                }
                // A literal waited on a slot nothing else filled; it takes
                // its own type there, and the passes go on from that.
                let waiting = std::mem::take(&mut self.pending_literals);
                let mut filled = false;
                for (slot, t) in waiting {
                    if matches!(self.store.shallow(&slot), Ty::Var(_)) {
                        let _ = self.store.join(&slot, &t);
                        filled = true;
                    }
                }
                if filled {
                    continue;
                }
                // A value `toDict` reads that nothing used is a str.
                if self.default_todict_values() {
                    continue;
                }
                settled = true;
                break;
            }
        }
        if !settled {
            return Err(JadeError::TypeError {
                message: "the program's types never settle; a function probably calls itself \
                          with a different type each time"
                    .to_string(),
                span: Span { line: 0, col: 0 },
            });
        }
        // Whatever no part of the program constrained is nil: an empty array
        // nothing pushes into, or a function that only ever raises.
        self.store.default_empty_slots();
        self.final_pass = true;
        self.one_pass();
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        self.check_annotations()?;
        self.finish();
        self.out.models = self.kit_models.iter().cloned().collect();
        Ok(self.out)
    }

    /// Purpose: This function checks `main` and every instance it reaches, once each.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn one_pass(&mut self) {
        self.pass += 1;
        let main = InstKey { func: FnKey::Main, args: vec![] };
        if !self.instances.contains_key(&main) {
            let ret = self.store.fresh();
            self.instances.insert(
                main.clone(),
                Instance { params: vec![], ret, elem: None, slots: HashMap::new(), checked_in: 0 },
            );
        }
        self.worklist.extend(self.typed_definitions.iter().cloned());
        self.worklist.push(main);
        self.instantiate_drops();
        loop {
            while let Some(key) = self.worklist.pop() {
                let Some(inst) = self.instances.get_mut(&key) else { continue };
                if inst.checked_in == self.pass {
                    continue;
                }
                inst.checked_in = self.pass;
                self.check_instance(&key);
                if self.error.is_some() {
                    return;
                }
            }
            // Settling a function type checks its members at its parameter
            // types. A member nothing in the program calls directly, such as a
            // function only a C library calls back, is reached only here, so
            // it is checked in this same pass rather than left for the next.
            self.settle_fn_members();
            let pass = self.pass;
            let instances = &self.instances;
            self.worklist.retain(|k| instances.get(k).is_some_and(|i| i.checked_in != pass));
            if self.worklist.is_empty() {
                break;
            }
        }
    }

    /// Purpose: This function lists the `drop` methods a value of a class runs
    /// when it is freed: the class's own, then each ancestor's that defines
    /// one, nearest first.
    ///
    /// Inputs:
    /// - `class`: the class.
    ///
    /// Outputs: the classes whose `drop` runs, in order.
    fn drop_chain(&self, class: &str) -> Vec<String> {
        std::iter::once(class.to_string())
            .chain(self.store.ancestors.get(class).cloned().unwrap_or_default())
            .filter(|c| self.methods.contains_key(&(c.clone(), "drop".to_string())))
            .collect()
    }

    /// Purpose: This function checks every destructor a constructed class will
    /// run. Nothing calls `drop`; the language does, when a value is freed, so
    /// each one is instantiated here for each class that may be freed.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn instantiate_drops(&mut self) {
        let mut kinds: Vec<String> = self.constructed.iter().cloned().collect();
        kinds.sort();
        for kind in kinds {
            for owner in self.drop_chain(&kind) {
                let span = Span { line: 0, col: 0 };
                let _ = self.instantiate(
                    FnKey::Method(owner, "drop".to_string()),
                    vec![Ty::Struct(kind.clone())],
                    span,
                );
            }
        }
    }

    /// Purpose: This function instantiates the functions that flowed into each
    /// joined function type, once its parameter types are known.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn settle_fn_members(&mut self) {
        let entries: Vec<(Ty, Vec<FuncRef>)> = self.store.fn_members.clone();
        for (fn_ty, members) in entries {
            let Ty::Fn(f) = self.store.resolve(&fn_ty) else { continue };
            if f.params.iter().any(|p| self.store.has_empty_slot(p)) {
                continue;
            }
            for m in members {
                let span = Span { line: 0, col: 0 };
                if let Some(r) = self.call_func_ref(&m, f.params.clone(), span, None) {
                    let _ = self.store.join(&f.ret, &r);
                }
            }
        }
    }

    /// Purpose: This function returns the instance for a function at some
    /// argument types, making it the first time, and marks it reached.
    ///
    /// Inputs:
    /// - `func`: the code to instantiate.
    /// - `args`: the argument types, one per parameter, defaults already applied.
    /// - `span`: where the call is, for errors.
    ///
    /// Outputs: the instance's key, or `None` after reporting an error.
    fn instantiate(&mut self, func: FnKey, args: Vec<Ty>, span: Span) -> Option<InstKey> {
        let canon: Vec<Ty> = args.iter().map(|a| self.store.resolve(a)).collect();
        let key = InstKey { func: func.clone(), args: canon };
        if let Some(inst) = self.instances.get(&key) {
            // Share slots with the instance's first caller, so a reference type
            // seen by both is typed the same in both.
            let params = inst.params.clone();
            for (a, p) in args.iter().zip(&params) {
                let _ = self.store.join(a, p);
            }
        } else {
            let n = self.instance_count.entry(func.clone()).or_insert(0);
            *n += 1;
            if *n > MAX_INSTANCES_PER_FN {
                self.report(
                    span,
                    format!(
                        "{} is called with too many different argument types; it probably \
                         calls itself with a different type each time",
                        self.fn_display(&func)
                    ),
                );
                return None;
            }
            let ret = self.store.fresh();
            let elem = self.is_generator(&func).then(|| self.store.fresh());
            self.instances.insert(
                key.clone(),
                Instance { params: args, ret, elem, slots: HashMap::new(), checked_in: 0 },
            );
        }
        if is_library_fn(&func) && !self.lib_sites.contains_key(&key) {
            let site = self.lib_site.clone().unwrap_or_else(|| {
                let args: Vec<String> = key.args.iter().map(|t| t.to_string()).collect();
                (span, format!("{}({})", self.fn_name(&func), args.join(", ")))
            });
            self.lib_sites.insert(key.clone(), site);
        }
        if self.instances[&key].checked_in != self.pass {
            self.worklist.push(key.clone());
        }
        Some(key)
    }

    /// Purpose: This function returns the type a call to an instance produces.
    ///
    /// Inputs:
    /// - `key`: the instance.
    ///
    /// Outputs: its return type, wrapped as a future for an async function and
    /// as a stream for a generator.
    fn instance_result(&mut self, key: &InstKey) -> Ty {
        let inst = &self.instances[key];
        let base = match &inst.elem {
            // An `async pipe fn` runs on its own thread; its call gives a
            // handle to what it yields.
            Some(e) if self.is_async(&key.func) => return Ty::Handle(Box::new(e.clone())),
            Some(e) => Ty::Stream(Box::new(e.clone())),
            None => inst.ret.clone(),
        };
        if self.is_async(&key.func) { Ty::Future(Box::new(base)) } else { base }
    }

    /// Purpose: This function says whether a function's body yields.
    ///
    /// Inputs:
    /// - `f`: the code.
    ///
    /// Outputs: true for a generator.
    fn is_generator(&self, f: &FnKey) -> bool {
        match f {
            FnKey::Named(n) => self.fns.get(n).is_some_and(|i| i.is_generator),
            FnKey::Method(t, n) => {
                self.methods.get(&(t.clone(), n.clone())).is_some_and(|i| i.is_generator)
            }
            FnKey::Main => false,
        }
    }

    /// Purpose: This function says whether a function was declared `async`.
    ///
    /// Inputs:
    /// - `f`: the code.
    ///
    /// Outputs: true for an async function.
    fn is_async(&self, f: &FnKey) -> bool {
        match f {
            FnKey::Named(n) => self.fns.get(n).is_some_and(|i| i.is_async),
            FnKey::Method(t, n) => {
                self.methods.get(&(t.clone(), n.clone())).is_some_and(|i| i.is_async)
            }
            _ => false,
        }
    }

    /// Purpose: This function names a function the way an error message should.
    ///
    /// Inputs:
    /// - `f`: the code.
    ///
    /// Outputs: a short description.
    fn fn_display(&self, f: &FnKey) -> String {
        match f {
            FnKey::Main => "the program".to_string(),
            _ => format!("'{}'", self.fn_name(f)),
        }
    }

    /// Purpose: This function names a function or method, a library one as a
    /// program calls it.
    ///
    /// Inputs:
    /// - `f`: the code.
    ///
    /// Outputs: such as `path.join` or `Dog.speak`.
    fn fn_name(&self, f: &FnKey) -> String {
        match f {
            FnKey::Main => "the program".to_string(),
            FnKey::Named(n) => callable_display(n),
            FnKey::Method(t, n) => format!("{}.{}", ty::display_name(t), n),
        }
    }

    /// Purpose: This function records a type error, on the final pass only.
    ///
    /// Inputs:
    /// - `span`: where the error is.
    /// - `message`: what is wrong and how to fix it.
    ///
    /// Outputs: none.
    fn report(&mut self, span: Span, message: String) {
        if self.final_pass && self.error.is_none() {
            let (span, message) = match &self.lib_site {
                Some((site, called)) => (*site, format!("in {called}: {message}")),
                None => (span, message),
            };
            self.error = Some(JadeError::TypeError { message, span });
        }
    }

    /// Purpose: This function copies the settled types into the answer.
    ///
    /// Inputs: none.
    ///
    /// Outputs: none.
    fn finish(&mut self) {
        let keys: Vec<InstKey> = self.instances.keys().cloned().collect();
        for k in keys {
            if self.instances[&k].checked_in != self.pass {
                continue;
            }
            let inst = self.instances[&k].clone();
            let params = inst.params.iter().map(|p| self.store.resolve(p)).collect();
            let ret = self.instance_result(&k);
            let ret = self.store.resolve(&ret);
            for (node, slot) in &inst.slots {
                let r = self.store.resolve(slot);
                self.out.slots.insert((k.clone(), *node), r);
            }
            self.out.instances.push((k, params, ret));
        }
        let names: Vec<String> = self.structs.keys().cloned().collect();
        for n in names {
            let info = self.structs[&n].clone();
            let mut fields = Vec::with_capacity(info.fields.len());
            for f in &info.fields {
                let t = if info.prompt_fields.contains(f) {
                    Ty::Prompt(None)
                } else {
                    match self.field_slot(&n, f) {
                        Some(slot) => self.store.resolve(&slot),
                        None => Ty::Nil,
                    }
                };
                fields.push((f.clone(), t));
            }
            let ancestors = self.store.ancestors.get(&n).cloned().unwrap_or_default();
            self.out.structs.insert(n, StructType { fields, ancestors, parents: info.parents });
        }
        let globals: Vec<(String, Ty)> =
            self.globals.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        for (n, t) in globals {
            let r = self.store.resolve(&t);
            self.out.globals.insert(n, r);
        }
        let mut kinds: Vec<String> = self.constructed.iter().cloned().collect();
        kinds.sort();
        for kind in kinds {
            let chain: Vec<InstKey> = self
                .drop_chain(&kind)
                .into_iter()
                .map(|owner| InstKey {
                    func: FnKey::Method(owner, "drop".to_string()),
                    args: vec![Ty::Struct(kind.clone())],
                })
                .filter(|k| self.instances.contains_key(k))
                .collect();
            if !chain.is_empty() {
                self.out.drops.insert(kind, chain);
            }
        }
        let fields: Vec<((String, String), Ty)> =
            self.field_slots.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        for (k, t) in fields {
            let r = self.store.resolve(&t);
            self.out.fields.insert(k, r);
        }
    }
}

/// Purpose: This function names the type a type test on a built-in type asks
/// about, as in `x is int`.
///
/// Inputs:
/// - `name`: the name after `is`.
///
/// Outputs: the type, or `None` for a name that is not a built-in type.
pub fn builtin_test_type(name: &str) -> Option<Ty> {
    Ty::builtin(name)
}

/// Purpose: This function says whether an instance's code is the std
/// library's, written in Jade under `src/lib/`.
///
/// Library code may test a value's built-in type with `x is int`, which the
/// checker answers for each instance it checks, so a function such as
/// `math.abs` keeps one branch for an int and another for a float. A program's
/// own code cannot, so its language stays what it was.
///
/// Inputs:
/// - `key`: the code.
///
/// Outputs: true for a library function or a library class's method.
pub fn is_library_fn(key: &FnKey) -> bool {
    match key {
        FnKey::Named(n) | FnKey::Method(n, _) => crate::stdlib::is_library_name(n),
        FnKey::Main => false,
    }
}

/// What a condition made of built-in type tests comes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticTest {
    /// The condition is not made of type tests alone, or one of them asks
    /// whether a `T?` holds its value, which only the running program knows.
    NotOne,
    /// It is, but a type it tests is not known yet.
    Unknown,
    /// It is, and this is its answer.
    Known(bool),
}

/// Purpose: This function answers one built-in type test from the tested
/// value's type: `x is int` is true for an int and false for a float, and is
/// asked at run time for an `int?`, as `x is nil` is for any `T?`.
///
/// Inputs:
/// - `t`: the value's type.
/// - `want`: the type the test names.
///
/// Outputs: the answer, `NotOne` when the program must ask it while running.
pub fn type_test(t: &Ty, want: &Ty) -> StaticTest {
    match t {
        t if t == want => StaticTest::Known(true),
        Ty::Opt(inner) if **inner == *want || *want == Ty::Nil => StaticTest::NotOne,
        _ => StaticTest::Known(false),
    }
}

/// Purpose: This function works out a condition made of built-in type tests,
/// `x is int`, joined by `and`, `or` and `not`, from the types of the
/// variables it tests. Each instance has one type per variable, so such a
/// condition has one answer per instance, and an `if` on it keeps one branch.
///
/// Inputs:
/// - `e`: the condition.
/// - `type_of`: the type of a tested variable, given its identifier node, or
///   `None` when it is not known yet.
///
/// Outputs: the answer, as [`StaticTest`] says.
pub fn static_test(e: &Expr, type_of: &mut dyn FnMut(&Expr) -> Option<Ty>) -> StaticTest {
    use crate::ir::{BinOpKind, UnaryOpKind};
    match &e.kind {
        ExprKind::Is { value, class } => {
            let (Some(want), ExprKind::Identifier(_)) = (builtin_test_type(class), &value.kind)
            else {
                return StaticTest::NotOne;
            };
            match type_of(value) {
                Some(t) => type_test(&t, &want),
                None => StaticTest::Unknown,
            }
        }
        ExprKind::UnaryOp { op: UnaryOpKind::Not, operand } => {
            match static_test(operand, type_of) {
                StaticTest::Known(b) => StaticTest::Known(!b),
                other => other,
            }
        }
        ExprKind::BinOp { op: op @ (BinOpKind::And | BinOpKind::Or), left, right } => {
            let is_and = matches!(op, BinOpKind::And);
            match (static_test(left, type_of), static_test(right, type_of)) {
                (StaticTest::NotOne, _) | (_, StaticTest::NotOne) => StaticTest::NotOne,
                (StaticTest::Known(a), _) if a != is_and => StaticTest::Known(a),
                (_, StaticTest::Known(b)) if b != is_and => StaticTest::Known(b),
                (StaticTest::Known(_), StaticTest::Known(_)) => StaticTest::Known(is_and),
                _ => StaticTest::Unknown,
            }
        }
        _ => StaticTest::NotOne,
    }
}

/// Purpose: This function names a function the way a message should: a
/// library function as a program calls it, `path.join`, and any other by its
/// own name.
///
/// Inputs:
/// - `name`: the function's name, possibly mangled.
///
/// Outputs: the name to show.
pub(crate) fn callable_display(name: &str) -> String {
    crate::stdlib::display(name).unwrap_or_else(|| ty::display_name(name).to_string())
}

/// Purpose: This function gives a struct field default's type when it is a
/// plain literal.
///
/// Inputs:
/// - `e`: the default expression, as written.
///
/// Outputs: its type, or `None` for anything that is not a scalar literal.
fn default_type(e: &Expr) -> Option<Ty> {
    match &e.kind {
        ExprKind::Integer(_) => Some(Ty::Int),
        ExprKind::Float(_) => Some(Ty::Float),
        ExprKind::Str(_) => Some(Ty::Str),
        ExprKind::Bool(_) => Some(Ty::Bool),
        ExprKind::Identifier(name) if matches!(name.as_str(), "nil" | "None" | "null") => {
            Some(Ty::Nil)
        }
        _ => None,
    }
}

/// Purpose: This function says whether a function body contains a `yield`,
/// outside any closure.
///
/// Inputs:
/// - `body`: the statements.
///
/// Outputs: true when the function is a generator.
fn body_yields(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::Yield { .. } => true,
        Stmt::If { then_body, else_body, .. } => {
            body_yields(then_body) || else_body.as_deref().is_some_and(body_yields)
        }
        Stmt::While { body, .. } | Stmt::For { body, .. } => body_yields(body),
        Stmt::TryCatch { body, arms, .. } => {
            body_yields(body) || arms.iter().any(|a| body_yields(&a.body))
        }
        _ => false,
    })
}

/// Purpose: This function says whether an expression is the literal `nil`.
///
/// Inputs:
/// - `e`: the expression.
///
/// Outputs: true for `nil`, `None` or `null`.
fn is_nil_literal(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Identifier(n) if n == "nil" || n == "None" || n == "null")
}
