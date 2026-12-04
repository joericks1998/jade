//! Checks the target and records where LLVM's tools are.
//!
//! `jade build` links programs with LLD run as its own program (see
//! `src/link/mod.rs`). A release ships it in `<prefix>/lib/jade/`; a build from
//! source finds it in the LLVM 18 install it was built against, which this
//! script records as `JADE_LLVM_BIN`.

use std::path::PathBuf;

fn main() {
    // Jade is Unix-only (see the matching `compile_error!` in src/lib.rs). The
    // check runs here too, first, so a Windows build says why it stops.
    //
    // `cfg!(unix)` would describe the *host*, which is wrong when cross-compiling
    // — CARGO_CFG_TARGET_FAMILY is the target's, which is what matters.
    let family = std::env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    if !family.split(',').any(|f| f == "unix") {
        panic!(
            "Jade supports Unix-like platforms only (macOS and Linux); on Windows, build \
             inside WSL2."
        );
    }
    record_llvm_bin();
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LLVM_SYS_181_PREFIX");
    println!("cargo:rerun-if-env-changed=LLVM_SYS_180_PREFIX");
}

/// Purpose: This function records the `bin/` directory of the LLVM 18 install
/// `llvm-sys` builds against, so a `jade` built from source can find LLD there.
///
/// The install is the one `LLVM_SYS_181_PREFIX` or `LLVM_SYS_180_PREFIX` names,
/// the variables `llvm-sys` reads. With neither set, nothing is recorded and
/// `jade` looks for LLD on `PATH`.
fn record_llvm_bin() {
    let prefix = ["LLVM_SYS_181_PREFIX", "LLVM_SYS_180_PREFIX"].iter().find_map(std::env::var_os);
    let Some(prefix) = prefix else {
        return;
    };
    let bin = PathBuf::from(prefix).join("bin");
    println!("cargo:rustc-env=JADE_LLVM_BIN={}", bin.display());
}
