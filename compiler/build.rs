//! Checks the target and records where LLVM's tools are.
//!
//! `jade build` links programs with LLD run as its own program (see
//! `src/link/mod.rs`). A release ships it in `<prefix>/lib/jade/`; a build from
//! source finds it in the LLVM 18 install it was built against, which this
//! script records as `JADE_LLVM_BIN`.
//!
//! It also records a hash of the compiler's sources as `JADE_SOURCE_HASH`, which
//! tells one build of the compiler's GPU kernels from another's.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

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
    record_source_hash();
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

/// Purpose: This function records a hash of every Rust source the kernels could
/// come from, the compiler's and dovata's, and of the versions they build with.
fn record_source_hash() {
    let mut files = vec![PathBuf::from("../Cargo.lock")];
    for dir in ["src", "../dovata/src"] {
        println!("cargo:rerun-if-changed={dir}");
        rust_files(Path::new(dir), &mut files);
    }
    println!("cargo:rerun-if-changed=../Cargo.lock");
    files.sort();
    let mut h = DefaultHasher::new();
    for f in files {
        f.hash(&mut h);
        std::fs::read(&f).unwrap_or_default().hash(&mut h);
    }
    println!("cargo:rustc-env=JADE_SOURCE_HASH={:016x}", h.finish());
}

/// Purpose: This function adds every `.rs` file under a directory to `files`.
fn rust_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, files);
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push(path);
        }
    }
}
