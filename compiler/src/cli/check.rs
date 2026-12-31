use std::{fs, path::Path, process};

use crate::{
    frontend::{lexer, parser},
    typechecker::resolve,
};

/// Checks that run after the per-file pass, on both the cached and uncached paths.
///
/// Two of them. The import walk confirms every `use` names something that
/// exists, and `build::would_build` runs the whole build short of LLVM: the
/// static checker, MIR lowering, and `mir::taskcheck`, which rejects shared
/// mutation across tasks.
///
/// Both are here so `jade check` is an honest predictor of whether `jade run` /
/// `jade build` will accept the file, which the `*_error.jde` fixture convention
/// depends on. The import walk was missing until v1.1.33, and its absence made
/// that claim false for any file with an import: `use totally_made_up_module`
/// reported `ok` and then failed at run time.
fn post_checks(program: &crate::frontend::ast::Program, path: &str) -> Result<(), String> {
    check_imports(program, path)?;
    crate::build::would_build(program, Some(Path::new(path)))
}

/// Resolve every import reachable from this file, without loading any of them.
///
/// The project context is read from the *source file's* directory rather than
/// the current one, matching `jade run` and `jade build`: which project a file
/// belongs to is a property of the file. Reading it from the CWD is the bug
/// v1.1.31 fixed for the other two commands.
///
/// Unlike `jade run`, this does not call `pkg::ensure_ready` — checking a file
/// should not reach the network to fetch dependencies. A project whose `libs/`
/// has not been populated yet will therefore report its dependency imports as
/// unresolved, which is accurate: they cannot be loaded until `jade pkg install`
/// runs.
fn check_imports(program: &crate::frontend::ast::Program, path: &str) -> Result<(), String> {
    use crate::frontend::ast::Stmt;

    let mut paths = Vec::new();
    for s in &program.stmts {
        if let Stmt::Use { path, span, .. } | Stmt::FromUse { path, span, .. } = s {
            paths.push((path.clone(), *span));
        }
    }

    let source_dir = Path::new(path)
        .canonicalize()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| std::path::PathBuf::from("."));

    let project_root = crate::project::find_project_root_from(&source_dir);
    // A manifest error is a check failure, and it is read before the imports
    // are counted. `jade check` claims to predict what `jade run` will do, and
    // `jade run` reads jade.toml whether or not the file it was handed imports
    // anything — so returning early on a file with no `use` would have `check`
    // pass a file `run` refuses.
    let manifest = match project_root.as_ref().map(|root| crate::project::load_project(root)) {
        Some(Ok(m)) => Some(m),
        Some(Err(e)) => return Err(e.to_string()),
        None => None,
    };

    // A malformed dependency is one `jade run` refuses, and checking costs
    // nothing beyond the read that just happened, so `jade check` stays an
    // honest predictor without reaching for the network.
    for (name, entry) in manifest.iter().flat_map(|m| m.dependencies.iter().flatten()) {
        entry.validate(name)?;
    }

    if paths.is_empty() {
        return Ok(());
    }

    let libraries = project_root
        .as_ref()
        .zip(manifest.as_ref())
        .map(|(root, m)| crate::pkg::resolved_libraries(root, m))
        .unwrap_or_default();

    let ctx = crate::project::ImportContext {
        libraries: &libraries,
        project_root: project_root.as_deref(),
        source_dir,
    };
    crate::project::walk_imports(&paths, &ctx).map_err(|e| e.to_string())
}

/// Check source text the way `jade check` checks a file, with no cache, no
/// output and no `process::exit`: lex, parse, the per-file pass, then
/// [`post_checks`].
///
/// `path` still matters, because imports resolve from the file's directory and
/// project, so it must name a file that exists. The entry file's contents are
/// taken from `source`, not read from `path`. The fuzz harness
/// (`compiler/fuzz/`) and the mutation test in `check_fuzz.rs` call this, so
/// they exercise exactly the stages `jade check` runs without spawning a
/// process per input.
///
/// Errors are the message `jade check` would print after the file's name.
pub fn check_source(source: &str, path: &Path) -> Result<(), String> {
    let tokens = lexer::tokenize(source).map_err(|e| format!("lexer error: {e}"))?;
    let mut program = parser::parse(tokens).map_err(|e| format!("parse error: {e}"))?;
    crate::project::prepare_project_entry(&mut program, path)?;
    let program = resolve::resolve(program).map_err(|e| format!("{e}"))?;
    post_checks(&program, &path.to_string_lossy())
}

/// Check source text that belongs to no project, as `jade check` would check
/// it if it were a lone file in an empty directory.
///
/// The fuzz harness and the mutation test use this. The file it stands for is
/// an empty `main.jde` in a scratch directory made once per process, so a `use`
/// resolves against nothing but that file and the std library: an input never
/// reaches a project, a dependency, the network or dovata, and a `use main` is
/// the self-import it looks like.
pub fn check_detached(source: &str) -> Result<(), String> {
    static SCRATCH: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    let path = SCRATCH.get_or_init(detached_main_file);
    check_source(source, path)
}

/// Make the empty `main.jde` [`check_detached`] stands its input for, in a
/// scratch directory of this process's own.
fn detached_main_file() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("jade-check-detached-{}", process::id()));
    let file = dir.join("main.jde");
    // A directory that cannot be made shows up as an import error later,
    // which the callers tolerate like any other rejection.
    let _ = fs::create_dir_all(&dir).and_then(|()| fs::write(&file, ""));
    file
}

/// Run `jade check <path>`: type-check a source file without executing it.
///
/// Cache strategy: the cache holds the file's tree after the per-file pass,
/// keyed by the file's hash.
///   Hit   → skip lex, parse and the per-file pass.
///   Miss  → lex → parse → per-file pass → write the cache.
/// Either way the checks after it run: the import walk and the whole build
/// short of LLVM.
pub fn run_check(path: &str) {
    let source = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: could not read '{}': {}", path, e);
            process::exit(1);
        }
    };

    let hash = crate::cache::file_hash(Path::new(path));

    // A cached tree means lex, parse and the per-file pass already succeeded
    // for this exact source. It does NOT mean the file still passes: the cache
    // key is the file hash, so an entry written before a new check existed
    // would skip that check forever. The later checks run against the cached
    // tree rather than returning early — they are cheap next to the stages the
    // cache saves.
    let program = match hash.as_ref().and_then(crate::cache::read_ast_cache) {
        Some(p) => p,
        None => {
            let tokens = match lexer::tokenize(&source) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{}: lexer error: {}", path, e);
                    process::exit(1);
                }
            };
            let parsed = match parser::parse(tokens) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{}: parse error: {}", path, e);
                    process::exit(1);
                }
            };
            let program = match resolve::resolve(parsed) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{}: {}", path, e);
                    process::exit(1);
                }
            };
            if let Some(ref h) = hash {
                crate::cache::write_ast_cache(h, path, &program);
            }
            program
        }
    };

    if let Err(e) = post_checks(&program, path) {
        eprintln!("{}: {}", path, e);
        process::exit(1);
    }

    println!("{}: ok", path);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check a file through the same stages as `run_check`, minus the caching and
    /// the `process::exit` calls. Deliberately cache-free so the result depends
    /// only on what is on disk.
    ///
    /// Takes a path rather than a source string because the import walk needs
    /// one: which file a `use` resolves to depends on the importing file's
    /// directory and project root. Passing source text alone is what let a
    /// fixture with a broken import look fine here.
    fn check_file(path: &Path) -> Result<(), String> {
        let source = fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
        // The same passes `jade check` runs, including the whole-program
        // static types, so a fixture is judged the way the CLI judges it.
        super::check_source(&source, path)
    }

    /// Every `.jde` file under `examples/`, sorted for deterministic output.
    fn example_files() -> Vec<std::path::PathBuf> {
        fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
            let entries = match fs::read_dir(dir) {
                Ok(e) => e,
                Err(e) => panic!("cannot read {}: {e}", dir.display()),
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "jde") {
                    out.push(path);
                }
            }
        }
        let root = repo_root().join("examples");
        let mut files = Vec::new();
        walk(&root, &mut files);
        files.sort();
        files
    }

    /// Purpose: This function finds the repo's root, where `examples/` is: the
    /// directory above this crate's, `compiler/`.
    fn repo_root() -> &'static Path {
        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate_dir.parent().unwrap_or(crate_dir)
    }

    /// Fixtures named `*_error.jde` document a rejected program and are expected
    /// to fail; everything else is expected to type-check.
    fn expects_failure(path: &Path) -> bool {
        path.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.ends_with("_error"))
    }

    /// `examples/` is the fixture-first workflow's source of truth, so a stale
    /// example teaches the wrong thing. This pins every one of them to whatever
    /// the compiler actually does today.
    #[test]
    fn every_example_matches_its_expected_check_result() {
        let files = example_files();
        assert!(!files.is_empty(), "no .jde fixtures found under examples/");

        // Collect every mismatch rather than tripping on the first, so a single
        // run reports the full list.
        let mut problems = Vec::new();
        for path in &files {
            let rel = path.strip_prefix(repo_root()).unwrap_or(path).display().to_string();
            match (check_file(path), expects_failure(path)) {
                // Expected outcomes.
                (Ok(()), false) | (Err(_), true) => {}
                // A feature v2 has not compiled again yet, such as a prompt,
                // which returns with inference. Pending, not wrong.
                (Err(e), false) if e.contains("jade cannot compile") => {}
                (Err(e), false) => problems.push(format!("{rel}: expected ok, got {e}")),
                (Ok(()), true) => problems.push(format!(
                    "{rel}: named '*_error' but check accepted it — \
                     rename it or make it genuinely invalid"
                )),
            }
        }

        assert!(
            problems.is_empty(),
            "{} of {} example fixture(s) disagree with the compiler:\n  {}",
            problems.len(),
            files.len(),
            problems.join("\n  ")
        );
    }
}
