use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ir::{ExprKind, Program, Stmt};

/// Monotonic counter making each test's temp directory name unique.  A
/// timestamp is not sufficient: two tests starting in the same nanosecond tick
/// would collide and share a cache root.
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// Restores the previous cache-root override and deletes the temp dir on drop —
/// including when the test body panics, so one failing assertion cannot leak a
/// redirect onto the thread or leave directories behind.
struct TempCacheRoot {
    home: std::path::PathBuf,
    prev: Option<std::path::PathBuf>,
}

impl Drop for TempCacheRoot {
    fn drop(&mut self) {
        set_cache_root_override(self.prev.take());
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

/// Redirect the cache root into a fresh temp dir private to this thread until
/// the returned guard drops.  The guard's `home` is the simulated home
/// directory, whose cache root is `home/.jade/cache` — mirroring the real
/// `HOME`-derived layout.
///
/// Deliberately does not touch the `HOME` env var: see the note on
/// `CACHE_ROOT_OVERRIDE` in `cache/mod.rs`.
fn temp_home() -> TempCacheRoot {
    let unique = format!(
        "jade-cache-test-{}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    );
    let home = std::env::temp_dir().join(unique);
    let root = cache_root_from_home(&home);
    std::fs::create_dir_all(&root).unwrap();

    let prev = set_cache_root_override(Some(root));
    TempCacheRoot { home, prev }
}

// ── file_hash ─────────────────────────────────────────────────────────────

#[test]
fn file_hash_is_deterministic_and_content_based() {
    let path = std::env::temp_dir().join(format!("jade-fh-{}.jde", std::process::id()));
    std::fs::write(&path, b"let x = 1").unwrap();
    let h1 = file_hash(&path).unwrap();
    let h2 = file_hash(&path).unwrap();
    assert_eq!(h1, h2);

    // Different content → different hash.
    std::fs::write(&path, b"let x = 2").unwrap();
    let h3 = file_hash(&path).unwrap();
    assert_ne!(h1, h3);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn file_hash_missing_file_is_none() {
    let path = std::env::temp_dir().join("jade-does-not-exist-xyzzy.jde");
    assert!(file_hash(&path).is_none());
}

#[test]
fn file_hash_matches_known_sha256() {
    // SHA-256("") = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
    let path = std::env::temp_dir().join(format!("jade-empty-{}.jde", std::process::id()));
    std::fs::write(&path, b"").unwrap();
    let h = file_hash(&path).unwrap();
    assert_eq!(hex(&h), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    let _ = std::fs::remove_file(&path);
}

// ── hex ───────────────────────────────────────────────────────────────────

#[test]
fn hex_produces_64_lowercase_chars() {
    let hash = [0u8; 32];
    let s = hex(&hash);
    assert_eq!(s.len(), 64);
    assert!(s.chars().all(|c| c == '0'));

    let mut h2 = [0u8; 32];
    h2[0] = 0xAB;
    h2[31] = 0x0F;
    let s2 = hex(&h2);
    assert!(s2.starts_with("ab"));
    assert!(s2.ends_with("0f"));
}

// ── cache_root layout ─────────────────────────────────────────────────────

#[test]
fn cache_root_is_derived_from_home() {
    // Pure logic — no env mutation needed to pin the layout.
    let root = cache_root_from_home(std::path::Path::new("/home/someone"));
    assert_eq!(root, std::path::Path::new("/home/someone/.jade/cache"));
}

#[test]
fn cache_root_honours_the_temp_redirect() {
    let temp = temp_home();
    assert_eq!(cache_root(), temp.home.join(".jade").join("cache"));
}

#[test]
fn cache_dir_uses_two_char_prefix() {
    let _home = temp_home();
    let mut hash = [0u8; 32];
    hash[0] = 0xde;
    hash[1] = 0xad;
    let dir = cache_dir(&hash);
    let full = hex(&hash);
    // .../cache/de/deadbeef...
    assert!(dir.ends_with(std::path::Path::new(&full)));
    assert_eq!(dir.parent().unwrap().file_name().unwrap(), "de");
}

// ── IR cache round-trip ──────────────────────────────────────────────────

#[test]
fn ir_cache_write_then_read() {
    let _home = temp_home();
    let hash = [7u8; 32];
    let prog = Program::new(vec![]);
    assert!(read_ir_cache(&hash).is_none(), "cold cache should miss");
    write_ir_cache(&hash, "test.jde", &prog);
    let loaded = read_ir_cache(&hash).expect("should hit after write");
    assert_eq!(loaded.stmts().len(), 0);
}

#[test]
fn ir_cache_miss_for_unknown_hash() {
    let _home = temp_home();
    let hash = [1u8; 32];
    write_ir_cache(&hash, "a.jde", &Program::new(vec![]));
    // Different hash → miss.
    let other = [2u8; 32];
    assert!(read_ir_cache(&other).is_none());
}

// ── A tree the per-file pass rewrote ──────────────────────────────────────

/// The cache holds the per-file pass's output, so what comes back must be the
/// rewritten tree: a pipe with its stages, rather than the parser's raw pipe.
#[test]
fn ir_cache_round_trips_a_resolved_tree() {
    let _home = temp_home();
    let src =
        "pub pipe fn double(src) -> int { for x in src { yield x * 2 } }\nconst n = 5 |> double";
    let tokens = crate::frontend::lexer::tokenize(src).expect("lexes");
    let program = crate::frontend::parser::parse(tokens).expect("parses");
    let resolved = crate::type_inferer::resolve::resolve(program).expect("resolves");
    let hash = [9u8; 32];
    assert!(read_ir_cache(&hash).is_none());
    write_ir_cache(&hash, "test.jde", &resolved);
    let loaded = read_ir_cache(&hash).expect("should hit after write");
    assert_eq!(loaded.stmts().len(), 2);
    let Stmt::FnDef { signature, .. } = &loaded.stmts()[0] else { panic!("expected FnDef") };
    assert!(signature.public);
    assert_eq!(signature.result, Some(crate::ir::Ty::Int));
    let Stmt::Let { value, .. } = &loaded.stmts()[1] else { panic!("expected Let") };
    let ExprKind::Pipe { stages, .. } = &value.kind else {
        panic!("expected a Pipe, got {:?}", value.kind)
    };
    assert_eq!(stages.len(), 1);
}

// ── introspection: list / purge ───────────────────────────────────────────

#[test]
fn list_entries_reflects_written_cache() {
    let _home = temp_home();
    assert_eq!(list_entries().len(), 0);
    write_ir_cache(&[3u8; 32], "x.jde", &Program::new(vec![]));
    write_ir_cache(&[4u8; 32], "y.jde", &Program::new(vec![]));
    let entries = list_entries();
    assert_eq!(entries.len(), 2);
    for e in &entries {
        assert_eq!(e.version, JADE_VERSION);
        assert!(e.size_bytes > 0);
    }
}

#[test]
fn purge_dry_run_removes_nothing() {
    let _home = temp_home();
    write_ir_cache(&[5u8; 32], "x.jde", &Program::new(vec![]));
    let (count, bytes) = purge_entries(|_| true, true);
    assert_eq!(count, 1);
    assert!(bytes > 0);
    // dry run → entry still present
    assert_eq!(list_entries().len(), 1);
}

#[test]
fn purge_removes_matching_entries() {
    let _home = temp_home();
    write_ir_cache(&[6u8; 32], "x.jde", &Program::new(vec![]));
    write_ir_cache(&[8u8; 32], "y.jde", &Program::new(vec![]));
    let (count, _) = purge_entries(|_| true, false);
    assert_eq!(count, 2);
    assert_eq!(list_entries().len(), 0);
}

#[test]
fn purge_predicate_filters() {
    let _home = temp_home();
    write_ir_cache(&[10u8; 32], "keep.jde", &Program::new(vec![]));
    // Predicate that never matches → nothing removed.
    let (count, _) = purge_entries(|_| false, false);
    assert_eq!(count, 0);
    assert_eq!(list_entries().len(), 1);
}

// ── format version constants ──────────────────────────────────────────────

#[test]
fn cache_format_version_is_stable() {
    // Bumped to 21 in 2.0.10. No shape changed: an `if`, `elif` or `while`
    // condition must be in parentheses. A tree cached before that holds a bare
    // condition parsed, and a hit skips the parser, so `jade check` would let
    // the file through. A 2.0.9 cache already fails the version check; this
    // also refuses one written by a build of this version from before the rule.
    //
    // Bumped to 20 in 2.0.6. The typed tree is gone: the cache holds one tree
    // per file, the per-file pass's output, and `Expr` became a node of `kind`
    // and `span` with a parser-only `RawPipe`. A v19 `ast.bin` holds the
    // parser's old shape, which bincode would read as something else.
    //
    // Bumped to 19 in 2.0.5. The typed tree's `Handle` type left the middle of its enum
    // with the C path, so `Fn`, `AsyncFn`, `Future` and `Unknown` renumber under
    // bincode, and a cached function type would read back as the next one.
    //
    // Bumped to 17 in 2.0.4. No shape changed: `int` stopped folding into a
    // dereference and `toInt` started, and a class field's default now passes
    // through its type decorators. A stale typed tree would still hold `?p |> int`
    // folded in, which `jade check` would then let through.
    //
    // Bumped to 16 in 2.0.1. `x is Class` added `Expr::Is` and the typed tree's `Is`
    // at the front of their enums, so every other variant renumbers under
    // bincode. A stale cache read back `for n in nums` with an empty name.
    //
    // Bumped to 15 in 2.0.1. Classes replaced structs: `StructDef` gained
    // `members`, `ExtendBlock` gained `outside`, and the typed tree's `StructLiteral`
    // gained `given`. Each is a new field bincode cannot notice is missing.
    //
    // Bumped to 14 in 2.0.1. Closures were removed: `Expr::Closure` and the
    // typed tree's `Closure` left the middle of their enums, so every variant after
    // them renumbers under bincode, and a cached closure would read back as
    // whatever now holds its number.
    //
    // Bumped to 13 in v1.4.5. `Instr::Join` gained a `settle` flag, so every
    // later variant renumbers under bincode and an older cache would deserialize
    // into something this build cannot run, without complaining.
    //
    // Bumped to 12 in v1.4.3. `CompiledFn` gained `is_async`, which is what lets
    // a function reached as a *value* start a task: a call site that cannot see
    // the declaration has no static type to decide from. An older cache holds
    // the shape without it, and bincode has no field names to notice with.
    //
    // Bumped to 11 in v1.4.1. `StructLiteral` gained a `base` field in both the
    // AST and the TIR, for the `...` of a copy-with literal. An older cache
    // holds the shape without it, and bincode has no field names to notice the
    // difference with — it would read the next value as the base and carry on.
    //
    // Bumped to 10 in v1.4.0. Three shapes changed at once: `Stmt::InterfaceDef`
    // and the typed tree's `InterfaceDef` were removed from the middle of their enums, so
    // every later variant renumbers under bincode; `StructDef` swapped its
    // `decorators` field for `parents`; and `Instr::CatchMatches` is a new
    // opcode. A typed tree cached by an older build would deserialize into something
    // this one cannot run, and would do it without complaining.
    // 18 in 2.0.4: `Expr::PromptDeref` lost a field and the typed tree's `Pipe` is
    // new, so a cached tree from 17 would not read back as what it was.
    // 22 in 2.0.24: the parser refuses a `?` inside another's operand, and a
    // cache hit skips the parser.
    // 23 in 2.0.25: `ExprKind::Sources`, the sources of `?a, ?b |> f`, is new.
    // 24 in 2.0.28: `Stmt::GrammarDecl` is new and `ExprKind::PromptDeref`
    // lost `grammar_expr`.
    // 28 stores typed declaration slots in the parser IR.
    // 29 stores decorators as expressions.
    assert_eq!(CACHE_FORMAT_VERSION, 29);
    assert!(!JADE_VERSION.is_empty());
}
