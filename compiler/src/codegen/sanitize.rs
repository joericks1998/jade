//! Sanitizer builds, for the memory check and the thread check.
//!
//! `JADE_SANITIZE=address jade build` instruments the program the way
//! `clang -fsanitize=address` does: every function it defines is marked
//! `sanitize_address`, and LLVM's ASan pass runs after the optimization
//! pipeline, so each load and store checks shadow memory and each stack and
//! global object gets poisoned red zones around it. `link/` then links
//! compiler-rt's ASan runtime, which replaces `malloc` and `free` and reports
//! the first bad access with a stack trace.
//!
//! `JADE_SANITIZE=thread` does the same for ThreadSanitizer, as
//! `clang -fsanitize=thread` does: functions are marked `sanitize_thread`, the
//! TSan passes record each load, store and atomic, and the runtime, which also
//! watches every `pthread` lock and condition variable, reports two threads
//! that reach the same memory with nothing ordering them, one of them writing.
//!
//! It is a developer switch, not a flag, because nothing but
//! `src/scripts/memcheck.sh` and `src/scripts/threadcheck.sh` should want it:
//! the runtime comes from LLVM's compiler-rt, which `jade build` otherwise
//! never needs, and an instrumented binary is several times slower. The library
//! cache is bypassed, so every std instance is compiled into the program's
//! module and instrumented too, and nothing instrumented is ever cached for an
//! ordinary build to pick up.

use inkwell::attributes::{Attribute, AttributeLoc};
use inkwell::module::Module;

/// Purpose: This enum lists the sanitizers a build can be instrumented with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sanitizer {
    /// AddressSanitizer: memory used out of bounds, after it was freed, or leaked.
    Address,
    /// ThreadSanitizer: memory two threads reach at once, unordered.
    Thread,
}

/// Purpose: This function says which sanitizer this build is instrumented with.
///
/// Outputs: `Ok(Some(_))` when `JADE_SANITIZE` is `address` or `thread`,
/// `Ok(None)` when it is unset or empty, or an error for any other value, so a
/// typo is never a silently uninstrumented build.
pub fn chosen() -> Result<Option<Sanitizer>, String> {
    match std::env::var("JADE_SANITIZE").as_deref() {
        Err(_) | Ok("") => Ok(None),
        Ok("address") => Ok(Some(Sanitizer::Address)),
        Ok("thread") => Ok(Some(Sanitizer::Thread)),
        Ok(other) => {
            Err(format!("JADE_SANITIZE={other}: the sanitizers are `address` and `thread`"))
        }
    }
}

impl Sanitizer {
    /// Purpose: This function gives the pipeline an instrumented module runs:
    /// the ordinary one, then the sanitizer's passes, where clang puts them, so
    /// the checks see the optimized code.
    pub fn pipeline(self) -> &'static str {
        match self {
            Sanitizer::Address => "default<O2>,asan",
            Sanitizer::Thread => "default<O2>,tsan-module,function(tsan)",
        }
    }

    /// Purpose: This function gives the sanitizer's short name, as compiler-rt
    /// names its runtime, `libclang_rt.<name>-x86_64.a`, and as
    /// `JADE_SANITIZE` names it.
    pub fn name(self) -> &'static str {
        match self {
            Sanitizer::Address => "asan",
            Sanitizer::Thread => "tsan",
        }
    }

    /// Purpose: This function gives the value of `JADE_SANITIZE` that chose it.
    pub fn setting(self) -> &'static str {
        match self {
            Sanitizer::Address => "address",
            Sanitizer::Thread => "thread",
        }
    }

    /// Purpose: This function marks every function a module defines for the
    /// sanitizer's instrumentation; its passes leave unmarked functions alone.
    pub fn mark(self, module: &Module<'_>) {
        let attribute = match self {
            Sanitizer::Address => "sanitize_address",
            Sanitizer::Thread => "sanitize_thread",
        };
        let kind = Attribute::get_named_enum_kind_id(attribute);
        let attr = module.get_context().create_enum_attribute(kind, 0);
        for f in module.get_functions().filter(|f| f.count_basic_blocks() > 0) {
            f.add_attribute(AttributeLoc::Function, attr);
        }
    }
}
