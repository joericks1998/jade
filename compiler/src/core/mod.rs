//! The globals every program has without an import: `print`, `len`,
//! `input`, the task controls, and the type functions and their converters.

use crate::type_inferer::resolve::{NameKind, Names};

/// Every global a program can name without importing anything.
///
/// The static checker keeps its own list of the callable ones, in
/// `is_builtin_value` in `type_inferer/infer/builtins.rs`.
pub const GLOBAL_NAMES: &[&str] = &[
    "print",
    "len",
    // Removed in 2.0.23; kept as a name so the checker can say what replaced it.
    "write",
    "input",
    "cancelled",
    "max_tasks",
    "set_max_tasks",
    // Removed in 2.0.32, and kept for the same reason.
    "max_tokens",
    "set_max_tokens",
    "wait",
    "route",
    "int",
    "float",
    "bool",
    "str",
    "char",
    "toInt",
    "toFloat",
    "toString",
    "toBool",
    "toChar",
    "toDict",
    "byte",
    "short",
    "ushort",
    "int32",
    "uint32",
    "long",
    "ulong",
    "float32",
    "double",
    "toByte",
    "toShort",
    "toUshort",
    "toInt32",
    "toUint32",
    "toLong",
    "toUlong",
    "toFloat32",
    "toDouble",
    "func",
];

// ── Name registration ─────────────────────────────────────────────────────────

/// Purpose: This function binds every global in the per-file pass's name
/// table, so a call to one is not an undefined name.
///
/// Inputs:
/// - `names`: the table a file starts with.
///
/// Outputs: none.
pub fn register_names(names: &mut Names) {
    // `join` is a builtin the checker types, though not one a program lists.
    for name in GLOBAL_NAMES.iter().chain(&["join"]) {
        names.define(name.to_string(), NameKind::Function);
    }
    // nil / None / null literals — all three spellings are valid
    for name in ["nil", "None", "null"] {
        names.define(name.to_string(), NameKind::Value);
    }
}
