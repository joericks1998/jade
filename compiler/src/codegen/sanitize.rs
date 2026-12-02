//! AddressSanitizer builds, for the memory check in CI.
//!
//! `JADE_SANITIZE=address jade build` instruments the program the way
//! `clang -fsanitize=address` does: every function it defines is marked
//! `sanitize_address`, and LLVM's ASan pass runs after the optimization
//! pipeline, so each load and store checks shadow memory and each stack and
//! global object gets poisoned red zones around it. `link/` then links
//! compiler-rt's ASan runtime, which replaces `malloc` and `free` and reports
//! the first bad access with a stack trace.
//!
//! It is a developer switch, not a flag, because nothing but
//! `src/scripts/memcheck.sh` should want it: the runtime comes from LLVM's
//! compiler-rt, which `jade build` otherwise never needs, and an instrumented
//! binary is two to three times slower. The library cache is bypassed, so every
//! std instance is compiled into the program's module and instrumented too, and
//! nothing instrumented is ever cached for an ordinary build to pick up.

use inkwell::attributes::{Attribute, AttributeLoc};
use inkwell::module::Module;

/// Purpose: This function says whether this build is instrumented with
/// AddressSanitizer.
///
/// Outputs: `Ok(true)` when `JADE_SANITIZE` is `address`, `Ok(false)` when it
/// is unset or empty, or an error for any other value, so a typo is never a
/// silently uninstrumented build.
pub fn address() -> Result<bool, String> {
    match std::env::var("JADE_SANITIZE").as_deref() {
        Err(_) | Ok("") => Ok(false),
        Ok("address") => Ok(true),
        Ok(other) => Err(format!("JADE_SANITIZE={other}: the only sanitizer is `address`")),
    }
}

/// The pipeline an instrumented module runs: the ordinary one, then the ASan
/// pass, where clang puts it, so the checks see the optimized code.
pub const PIPELINE: &str = "default<O2>,asan";

/// Purpose: This function marks every function a module defines for ASan
/// instrumentation; the pass leaves unmarked functions alone.
pub fn mark(module: &Module<'_>) {
    let kind = Attribute::get_named_enum_kind_id("sanitize_address");
    let attr = module.get_context().create_enum_attribute(kind, 0);
    for f in module.get_functions().filter(|f| f.count_basic_blocks() > 0) {
        f.add_attribute(AttributeLoc::Function, attr);
    }
}
