use std::path::{Path, PathBuf};
use std::process::Command;

use crate::codegen::sanitize::Sanitizer;
use crate::rustpkg::Link;

/// Purpose: This function links object files into a program.
///
/// Inputs:
/// - `objs`: the object files: the program's first, then the cached library
///   instances it uses, whose shared state the program's defines.
/// - `out`: the program to write.
/// - `rust`: the Rust packages' staticlib and its system libraries, when the
///   program calls one.
///
/// Outputs: `Ok(())`, or what the linker said.
pub fn link(objs: &[PathBuf], out: &Path, rust: Option<&Link>) -> Result<(), String> {
    let first = objs.first().ok_or("internal compiler error: nothing to link")?;
    if cfg!(target_os = "macos") {
        if let Some(s) = crate::codegen::sanitize::chosen()? {
            return Err(format!("JADE_SANITIZE={} links only on Linux", s.setting()));
        }
        link_macho(first, objs, out, rust)
    } else {
        link_elf(objs, out, rust)
    }
}

/// Purpose: This function links on macOS: against a `libSystem` stub written
/// for these objects, or with a Rust staticlib, against the SDK.
///
/// Inputs:
/// - `first`: the program's object, beside which the stubs are written.
/// - `objs`: every object, the first included.
/// - `out`, `rust`: as for [`link`].
fn link_macho(
    first: &Path,
    objs: &[PathBuf],
    out: &Path,
    rust: Option<&Link>,
) -> Result<(), String> {
    // What the objects import from the system is what one of them leaves
    // undefined and none defines: a library object's call into the program's
    // error slot is not an import.
    let mut undefined = std::collections::BTreeSet::new();
    let mut defined = std::collections::BTreeSet::new();
    for obj in objs {
        let bytes =
            std::fs::read(obj).map_err(|e| format!("cannot read {}: {e}", obj.display()))?;
        let syms = macho_symbols(&bytes)?;
        undefined.extend(syms.undefined);
        defined.extend(syms.defined);
    }
    let imports: Vec<String> = undefined.difference(&defined).cloned().collect();
    let arch = if cfg!(target_arch = "aarch64") { "arm64" } else { "x86_64" };
    let version = macos_version();
    let mut args = vec![
        "ld64.lld".to_string(),
        "-arch".into(),
        arch.into(),
        "-platform_version".into(),
        "macos".into(),
        version.clone(),
        version,
        "-o".into(),
        out.display().to_string(),
    ];
    args.extend(objs.iter().map(|o| o.display().to_string()));
    if let Some(r) = rust {
        args.push(r.staticlib.display().to_string());
        args.extend(["-syslibroot".to_string(), macos_sdk()?, "-lSystem".to_string()]);
        for (install, _) in by_library(&imports).iter().skip(1) {
            if install.ends_with("libobjc.A.dylib") {
                args.push("-lobjc".into());
            } else if install.contains("Metal.framework") {
                args.extend(["-framework".to_string(), "Metal".to_string()]);
            }
        }
        args.extend(r.native_libs.iter().cloned());
        return run_lld(&args);
    }
    // One stub per library the object reaches into: the C library always, and
    // for a program that runs a model, the Objective-C runtime and Metal.
    let mut stubs = Vec::new();
    for (i, (install, symbols)) in by_library(&imports).iter().enumerate() {
        let stub = first.with_extension(format!("{i}.tbd"));
        std::fs::write(&stub, stub_tbd(arch, install, symbols))
            .map_err(|e| format!("cannot write {}: {e}", stub.display()))?;
        args.push(stub.display().to_string());
        stubs.push(stub);
    }
    let r = run_lld(&args);
    for s in stubs {
        std::fs::remove_file(&s).ok();
    }
    r
}

/// Purpose: This function sorts imported symbols by the system library that
/// exports them.
///
/// Inputs:
/// - `symbols`: the symbol names, with Mach-O's leading underscore.
///
/// Outputs: each library's install name and its symbols; `libSystem` first,
/// and always present.
fn by_library(symbols: &[String]) -> Vec<(&'static str, Vec<String>)> {
    const OBJC: &str = "/usr/lib/libobjc.A.dylib";
    const METAL: &str = "/System/Library/Frameworks/Metal.framework/Versions/A/Metal";
    let mut system = Vec::new();
    let mut objc = Vec::new();
    let mut metal = Vec::new();
    for s in symbols {
        if s.starts_with("_objc_") || s.starts_with("_sel_") {
            objc.push(s.clone());
        } else if s.starts_with("_MTL") {
            metal.push(s.clone());
        } else {
            system.push(s.clone());
        }
    }
    let mut out = vec![("/usr/lib/libSystem.B.dylib", system)];
    if !objc.is_empty() {
        out.push((OBJC, objc));
    }
    if !metal.is_empty() {
        out.push((METAL, metal));
    }
    out
}

/// Purpose: This function writes a stub for one system library exporting the
/// given symbols, for one architecture.
///
/// Inputs:
/// - `arch`: `arm64` or `x86_64`.
/// - `install`: the library's install name, where the loader finds it.
/// - `symbols`: the symbol names, with Mach-O's leading underscore.
///
/// Outputs: the stub, in Apple's text format, version 4.
fn stub_tbd(arch: &str, install: &str, symbols: &[String]) -> String {
    let target = format!("{arch}-macos");
    let system = install.ends_with("libSystem.B.dylib");
    let mut names: Vec<String> = symbols.iter().map(|s| format!("'{s}'")).collect();
    // Lazy binding asks libSystem for the stub binder when the loader does not
    // use chained fixups; listing it costs nothing when it is not needed.
    if system && !symbols.iter().any(|s| s == "dyld_stub_binder") {
        names.push("'dyld_stub_binder'".into());
    }
    let version = if system { 1351 } else { 1 };
    format!(
        "--- !tapi-tbd\n\
         tbd-version:     4\n\
         targets:         [ {target} ]\n\
         install-name:    '{install}'\n\
         current-version: {version}\n\
         exports:\n  \
         - targets:         [ {target} ]\n    \
         symbols:         [ {} ]\n\
         ...\n",
        names.join(", ")
    )
}

/// Purpose: This struct holds a Mach-O object's external symbols.
#[derive(Debug, Default)]
struct MachoSymbols {
    /// What it leaves undefined: what it imports.
    undefined: Vec<String>,
    /// What it defines, hidden symbols included.
    defined: Vec<String>,
}

/// Purpose: This function reads a little-endian `u32` from bytes.
///
/// Inputs:
/// - `b`: the bytes.
/// - `o`: the offset to read at.
///
/// Outputs: the value, or `None` when the bytes end first.
fn u32_le_at(b: &[u8], o: usize) -> Option<u32> {
    let x = b.get(o..o + 4)?;
    Some(u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

/// Purpose: This function lists the external symbols a 64-bit Mach-O object
/// leaves undefined and the ones it defines.
///
/// Inputs:
/// - `b`: the object file's bytes.
///
/// Outputs: both lists, sorted, or a message when the file is not one.
fn macho_symbols(b: &[u8]) -> Result<MachoSymbols, String> {
    let bad = || "the object file is not a 64-bit Mach-O file".to_string();
    let u32_at = |o: usize| u32_le_at(b, o);
    if u32_at(0) != Some(0xfeed_facf) {
        return Err(bad());
    }
    let ncmds = u32_at(16).ok_or_else(bad)? as usize;
    // The 64-bit header is 32 bytes; load commands follow it.
    let mut at = 32usize;
    for _ in 0..ncmds {
        let cmd = u32_at(at).ok_or_else(bad)?;
        let size = u32_at(at + 4).ok_or_else(bad)? as usize;
        // LC_SYMTAB: where the symbol table and its strings are.
        if cmd == 0x2 {
            let symoff = u32_at(at + 8).ok_or_else(bad)? as usize;
            let nsyms = u32_at(at + 12).ok_or_else(bad)? as usize;
            let stroff = u32_at(at + 16).ok_or_else(bad)? as usize;
            let mut out = MachoSymbols::default();
            for i in 0..nsyms {
                // `nlist_64 { u32 n_strx; u8 n_type; u8 n_sect; u16 n_desc; u64 n_value }`.
                let e = symoff + 16 * i;
                let strx = u32_at(e).ok_or_else(bad)? as usize;
                let ty = *b.get(e + 4).ok_or_else(bad)?;
                let value = b.get(e + 8..e + 16).ok_or_else(bad)?;
                // N_STAB, then N_TYPE: N_UNDF is 0 and N_SECT is 0xe; N_EXT.
                let debug = ty & 0xe0 != 0;
                let undefined = ty & 0x0e == 0;
                let in_section = ty & 0x0e == 0x0e;
                let external = ty & 0x01 != 0;
                // A common symbol is undefined with a size; LLVM emits none.
                let common = value.iter().any(|v| *v != 0);
                if debug || !external || (undefined && common) || !(undefined || in_section) {
                    continue;
                }
                let name = b.get(stroff + strx..).ok_or_else(bad)?;
                let end = name.iter().position(|c| *c == 0).ok_or_else(bad)?;
                let name = String::from_utf8_lossy(&name[..end]).into_owned();
                if undefined { out.undefined.push(name) } else { out.defined.push(name) }
            }
            for list in [&mut out.undefined, &mut out.defined] {
                list.sort();
                list.dedup();
            }
            return Ok(out);
        }
        at += size;
    }
    Ok(MachoSymbols::default())
}

/// Purpose: This function finds Apple's SDK, whose library stubs a program with a
/// Rust package links against.
///
/// Outputs: the SDK's path, or a message naming how to get one.
fn macos_sdk() -> Result<String, String> {
    let asked = std::process::Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-path"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && Path::new(s).is_dir());
    if let Some(s) = asked {
        return Ok(s);
    }
    let fallback = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
    if Path::new(fallback).is_dir() {
        return Ok(fallback.to_string());
    }
    Err("linking a program that uses a Rust package needs Apple's SDK, which cargo's own builds \
         need too, and none was found; install the Command Line Tools with \
         `xcode-select --install`"
        .to_string())
}

/// Purpose: This function returns the running macOS version as
/// `major.minor`, the oldest a built program is marked to run on.
fn macos_version() -> String {
    std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().splitn(3, '.').take(2).collect::<Vec<_>>().join("."))
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "11.0".to_string())
}

/// Purpose: This function links on Linux, against the system's C library:
/// glibc, or musl where glibc is not installed. The objects resolve each
/// other's hidden symbols, the library objects' references to the program's
/// shared state among them, before any shared library is searched.
fn link_elf(objs: &[PathBuf], out: &Path, rust: Option<&Link>) -> Result<(), String> {
    let libc = c_library()?;
    let mut args: Vec<String> = vec![
        "ld.lld".into(),
        "-pie".into(),
        "--eh-frame-hdr".into(),
        "--hash-style=gnu".into(),
        "-z".into(),
        "relro".into(),
        "-z".into(),
        "now".into(),
        "-z".into(),
        "noexecstack".into(),
        "--dynamic-linker".into(),
        libc.loader.clone(),
        "-o".into(),
        out.display().to_string(),
    ];
    args.extend(objs.iter().map(|o| o.display().to_string()));
    if let Some(s) = crate::codegen::sanitize::chosen()? {
        args.extend(sanitizer_runtime(s)?);
    }
    args.extend([
        // libc's own dependencies, the loader among them, are the loader's to
        // find at run time.
        "--allow-shlib-undefined".to_string(),
        "--as-needed".to_string(),
    ]);
    if let Some(r) = rust {
        args.push(r.staticlib.display().to_string());
        // Rust's standard library on glibc always needs these, its unwinder in
        // libgcc_s first; they stand in when cargo did not hand back rustc's note.
        const GLIBC_RUST_LIBS: [&str; 7] =
            ["-lgcc_s", "-lutil", "-lrt", "-lpthread", "-lm", "-ldl", "-lc"];
        let libs: Vec<String> = if r.native_libs.is_empty() && libc.loader.contains("ld-linux") {
            GLIBC_RUST_LIBS.iter().map(|s| s.to_string()).collect()
        } else {
            r.native_libs.clone()
        };
        args.extend(rust_system_libs(&libs, Path::new("/"), &libc)?);
    }
    args.extend(libc.libs);
    run_lld(&args)
}

/// Purpose: This function finds the shared objects a Rust staticlib's
/// `native-static-libs` note names, such as `libgcc_s` for Rust's unwinder.
///
/// Inputs:
/// - `libs`: the note's linker arguments, such as `-lgcc_s`.
/// - `root`: the file system's root, `/` outside tests.
/// - `libc`: the C library found, whose directory is searched first.
///
/// Outputs: each library's path. One that glibc folds into `libc.so.6`, such as
/// `-lpthread` on a new glibc, is skipped when it is not there; any other that
/// is missing stops the link, naming it.
fn rust_system_libs(libs: &[String], root: &Path, libc: &CLibrary) -> Result<Vec<String>, String> {
    const IN_LIBC: [&str; 6] = ["c", "m", "pthread", "dl", "rt", "util"];
    let mut dirs: Vec<std::path::PathBuf> = libc
        .libs
        .iter()
        .filter_map(|l| Path::new(l).parent().map(Path::to_path_buf))
        .filter(|d| d.is_absolute())
        .collect();
    let arch = if cfg!(target_arch = "aarch64") { "aarch64" } else { "x86_64" };
    for d in [
        format!("lib/{arch}-linux-gnu"),
        format!("usr/lib/{arch}-linux-gnu"),
        "lib64".to_string(),
        "usr/lib64".to_string(),
        "lib".to_string(),
        "usr/lib".to_string(),
    ] {
        dirs.push(root.join(d));
    }
    let mut out = Vec::new();
    for name in libs.iter().filter_map(|a| a.strip_prefix("-l")) {
        let plain = format!("lib{name}.so");
        let found = dirs.iter().find_map(|d| shared_object_in(d, &plain));
        match found {
            Some(p) => out.push(p.display().to_string()),
            None if IN_LIBC.contains(&name) => {}
            None => {
                return Err(format!(
                    "the program's Rust packages need the system library lib{name}, which is in \
                     none of {}",
                    dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
                ));
            }
        }
    }
    Ok(out)
}

/// Purpose: This function finds a shared object in one directory, plain or
/// versioned.
///
/// Inputs:
/// - `d`: the directory.
/// - `plain`: the plain file name, such as `libgcc_s.so`.
///
/// Outputs: the plain file when it is there, else the first versioned one,
/// such as `libgcc_s.so.1`, in sorted order, or `None`.
fn shared_object_in(d: &Path, plain: &str) -> Option<PathBuf> {
    if d.join(plain).is_file() {
        return Some(d.join(plain));
    }
    let prefix = format!("{plain}.");
    let mut versioned = Vec::new();
    for entry in std::fs::read_dir(d).ok()?.filter_map(Result::ok) {
        let p = entry.path();
        if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&prefix)) {
            versioned.push(p);
        }
    }
    versioned.sort();
    versioned.into_iter().next()
}

/// Purpose: This function finds compiler-rt's runtime for the sanitizer of
/// an instrumented build (`codegen/sanitize.rs`) and returns the linker
/// arguments clang passes for it: the static runtime whole, so its
/// `malloc`, `free`, `pthread` and other interceptors are all in the binary,
/// and the dynamic list beside it, which exports them so they take the place
/// of the C library's.
///
/// The runtime is `JADE_ASAN_RUNTIME` or `JADE_TSAN_RUNTIME` when that names
/// the archive, else the one under LLVM 18's own install, where
/// `libclang-rt-18-dev` puts it.
///
/// Inputs:
/// - `s`: the sanitizer.
///
/// Outputs: the arguments, or a message naming where it looked.
fn sanitizer_runtime(s: Sanitizer) -> Result<Vec<String>, String> {
    let arch = if cfg!(target_arch = "aarch64") { "aarch64" } else { "x86_64" };
    let name = format!("libclang_rt.{}-{arch}.a", s.name());
    let setting = format!("JADE_SANITIZE={}", s.setting());
    let own = format!("JADE_{}_RUNTIME", s.name().to_uppercase());
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var(&own) {
        candidates.push(PathBuf::from(p));
    }
    for var in ["LLVM_SYS_181_PREFIX", "LLVM_SYS_180_PREFIX"] {
        if let Ok(p) = std::env::var(var) {
            candidates.push(Path::new(&p).join("lib/clang/18/lib/linux").join(&name));
        }
    }
    candidates.push(Path::new("/usr/lib/llvm-18/lib/clang/18/lib/linux").join(&name));
    let Some(runtime) = candidates.iter().find(|p| p.is_file()) else {
        return Err(format!(
            "{setting} needs compiler-rt's runtime, {name}, which is in none of {}; install \
             libclang-rt-18-dev or set {own} to the archive",
            candidates.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        ));
    };
    let mut args = vec![
        "--whole-archive".to_string(),
        runtime.display().to_string(),
        "--no-whole-archive".to_string(),
    ];
    let syms = runtime.with_extension("a.syms");
    if syms.is_file() {
        args.push(format!("--dynamic-list={}", syms.display()));
    }
    // The runtime unwinds with libgcc_s, a runtime file every glibc system
    // has, and calls `atexit` and `pthread_atfork`, which glibc keeps in
    // libc_nonshared.a, from its development package, rather than in libc.so.6.
    let multiarch = format!("{arch}-linux-gnu");
    let dirs = [
        format!("/lib/{multiarch}"),
        format!("/usr/lib/{multiarch}"),
        "/lib64".into(),
        "/usr/lib64".into(),
    ];
    for lib in ["libgcc_s.so.1", "libc_nonshared.a"] {
        let found = dirs.iter().map(|d| Path::new(d).join(lib)).find(|p| p.is_file());
        let p = found.ok_or_else(|| {
            format!("{setting} needs {lib}, which is in none of {}", dirs.join(", "))
        })?;
        args.push(p.display().to_string());
    }
    Ok(args)
}

/// Purpose: This struct holds what linking against a C library takes.
#[derive(Debug, PartialEq)]
struct CLibrary {
    /// The dynamic loader a program names, which the kernel runs first.
    loader: String,
    /// The shared libraries to link, as linker arguments.
    libs: Vec<String>,
}

/// Purpose: This function finds the system's C library.
///
/// Outputs: glibc when `libc.so.6` is installed, else musl when its loader is,
/// else a message naming both.
fn c_library() -> Result<CLibrary, String> {
    let arch = if cfg!(target_arch = "aarch64") { "aarch64" } else { "x86_64" };
    c_library_in(Path::new("/"), arch)
}

/// Purpose: This function finds a C library under a root directory, for one
/// architecture.
///
/// Inputs:
/// - `root`: the file system's root, `/` outside tests.
/// - `arch`: `x86_64` or `aarch64`.
///
/// Outputs: the C library, or a message naming where it looked.
fn c_library_in(root: &Path, arch: &str) -> Result<CLibrary, String> {
    let at = |p: &str| root.join(p.trim_start_matches('/'));
    let glibc_loader = if arch == "aarch64" {
        "/lib/ld-linux-aarch64.so.1"
    } else {
        "/lib64/ld-linux-x86-64.so.2"
    };
    let multiarch = format!("{arch}-linux-gnu");
    let dirs = [
        format!("/lib/{multiarch}"),
        format!("/usr/lib/{multiarch}"),
        "/lib64".to_string(),
        "/usr/lib64".to_string(),
        "/lib".to_string(),
        "/usr/lib".to_string(),
    ];
    if let Some(dir) = dirs.iter().find(|d| at(d).join("libc.so.6").is_file()) {
        // Older glibc keeps threads, `dlopen` and the math library apart from
        // libc; newer keeps only math apart. `--as-needed` drops what is unused.
        let libs = ["libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2"]
            .iter()
            .map(|lib| at(dir).join(lib))
            .filter(|p| p.is_file())
            .map(|p| p.display().to_string())
            .collect();
        return Ok(CLibrary { loader: glibc_loader.to_string(), libs });
    }

    // musl's loader is its C library too, threads, `dlopen` and math included.
    // Programs name it by the soname Alpine gives it, which the loader answers
    // to as itself.
    let musl_loader = format!("/lib/ld-musl-{arch}.so.1");
    if at(&musl_loader).is_file() {
        let soname = format!("libc.musl-{arch}.so.1");
        let lib = if at("/lib").join(&soname).is_file() {
            vec!["-L".to_string(), at("/lib").display().to_string(), format!("-l:{soname}")]
        } else {
            vec![at(&musl_loader).display().to_string()]
        };
        return Ok(CLibrary { loader: musl_loader, libs: lib });
    }

    Err(format!(
        "linking needs a C library: glibc's libc.so.6, which is in none of {}, or musl's \
         loader {musl_loader}, which is not there either",
        dirs.join(", ")
    ))
}

/// Purpose: This function runs LLD as its own process.
///
/// Inputs:
/// - `args`: the command line, its first word naming the flavor: `ld.lld` for
///   ELF or `ld64.lld` for Mach-O.
///
/// Outputs: `Ok(())`, or what the linker printed.
fn run_lld(args: &[String]) -> Result<(), String> {
    let Some((flavor, rest)) = args.split_first() else {
        return Err("the linker was given no command line".to_string());
    };
    let linker = find_lld(flavor)?;
    let out = match Command::new(&linker).args(rest).output() {
        Ok(out) => out,
        Err(e) => return Err(format!("could not run the linker {}: {e}", linker.display())),
    };
    if out.status.success() {
        return Ok(());
    }
    let printed = if out.stderr.is_empty() { &out.stdout } else { &out.stderr };
    Err(format!("linking failed\n{}", String::from_utf8_lossy(printed).trim()))
}

/// Purpose: This function finds the LLD program for a flavor.
///
/// A release installs it in `<prefix>/lib/jade/`, beside `<prefix>/bin/jade`,
/// so it is never on `PATH`. A build from source uses the one in the LLVM
/// install it was built against, which `build.rs` records as `JADE_LLVM_BIN`.
/// Last, it is looked up on `PATH`.
///
/// Inputs:
/// - `flavor`: `ld.lld` or `ld64.lld`.
///
/// Outputs: the program's path, or an error naming where it was looked for.
fn find_lld(flavor: &str) -> Result<PathBuf, String> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(lib) = installed_lib_dir() {
        dirs.push(lib);
    }
    if let Some(bin) = option_env!("JADE_LLVM_BIN") {
        dirs.push(PathBuf::from(bin));
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    for dir in &dirs {
        let candidate = dir.join(flavor);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "linking needs LLD's `{flavor}`, which is not in jade's lib/jade directory, in the \
         LLVM install jade was built with, or on PATH; reinstall jade, or install LLVM 18's lld"
    ))
}

/// Purpose: This function gives `<prefix>/lib/jade/` for the running `jade`,
/// resolved through any symlink to the real binary.
///
/// Outputs: the directory, or `None` when the binary's path is unknown.
fn installed_lib_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let exe = exe.canonicalize().unwrap_or(exe);
    let prefix = exe.parent()?.parent()?;
    Some(prefix.join("lib").join("jade"))
}

#[cfg(test)]
mod tests;
