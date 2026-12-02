//! End-to-end tests of the `jade` binary: each runs the real executable in a
//! sandbox of its own (see `common`) and checks its exit code and what it says.
//!
//! `src/cli/tests.rs` covers the pure decisions inside each command. This file
//! covers what only the process shows: argument parsing, exit codes, the
//! messages for bad usage, and what a command does to the filesystem.
//!
//! Not run: `upgrade`, `reinstall` and `uninstall`, which reach GitHub or remove
//! the toolchain, and any `pkg` source that downloads (`--git`, `--url`,
//! `--rust --version`). Only their help and their refusal of a bad flag are
//! tested here.

mod common;

use common::Sandbox;
use std::path::Path;

const HELLO: &str = "print(\"hello\")\n";
const VERSION: &str = env!("CARGO_PKG_VERSION");

// ── help snapshots ────────────────────────────────────────────────────────────

/// Every command whose `--help` is pinned in `tests/cli_help/`.
const HELP: &[&[&str]] = &[
    &[],
    &["run"],
    &["check"],
    &["build"],
    &["new"],
    &["init"],
    &["test"],
    &["fmt"],
    &["env"],
    &["cache"],
    &["cache", "info"],
    &["cache", "clean"],
    &["pkg"],
    &["pkg", "add"],
    &["pkg", "remove"],
    &["pkg", "install"],
    &["pkg", "update"],
    &["pkg", "list"],
    &["upgrade"],
    &["reinstall"],
    &["uninstall"],
];

/// The help text of every command, compared with the committed copy. A change
/// to the CLI's surface should be a decision, so it fails here until the copy
/// is updated: run with `JADE_BLESS=1` to rewrite the files, and review the
/// diff.
#[test]
fn help_matches_snapshots() {
    let sb = Sandbox::new("help");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cli_help");
    let bless = std::env::var_os("JADE_BLESS").is_some();
    let mut stale = Vec::new();
    for cmd in HELP {
        let mut args: Vec<&str> = cmd.to_vec();
        args.push("--help");
        let run = sb.jade(&args);
        run.ok();
        let name = if cmd.is_empty() { "jade".to_string() } else { cmd.join("_") };
        let file = dir.join(format!("{name}.txt"));
        if bless {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&file, &run.stdout).unwrap();
            continue;
        }
        match std::fs::read_to_string(&file) {
            Ok(want) if want == run.stdout => {}
            Ok(want) => stale.push(format!(
                "`jade {} --help` differs from {}\n--- expected\n{want}--- actual\n{}",
                cmd.join(" "),
                file.display(),
                run.stdout
            )),
            Err(_) => stale.push(format!("missing snapshot {}", file.display())),
        }
    }
    assert!(stale.is_empty(), "{}\n\nrerun with JADE_BLESS=1 to accept", stale.join("\n\n"));
}

#[test]
fn help_subcommand_matches_flag() {
    let sb = Sandbox::new("helpsub");
    let flag = sb.jade(["build", "--help"]);
    sb.jade(["help", "build"]).ok().stdout_is(&flag.stdout);
}

// ── top level ─────────────────────────────────────────────────────────────────

#[test]
fn version_prints_the_crate_version() {
    let sb = Sandbox::new("version");
    sb.jade(["--version"]).ok().stdout_is(&format!("jade {VERSION}\n"));
    sb.jade(["-V"]).ok().stdout_is(&format!("jade {VERSION}\n"));
}

#[test]
fn no_arguments_is_a_usage_error() {
    let sb = Sandbox::new("noargs");
    sb.jade::<[&str; 0], &str>([]).code(2).stderr_has("Usage: jade <COMMAND>");
}

#[test]
fn unknown_command_is_refused() {
    let sb = Sandbox::new("unknown");
    sb.jade(["frobnicate"]).code(1).stderr_has("unknown command 'frobnicate'");
    sb.jade(["--frobnicate"]).code(2).stderr_has("unexpected argument");
}

#[cfg(unix)]
#[test]
fn non_utf8_argument_is_refused() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let sb = Sandbox::new("nonutf8arg");
    let bad = OsStr::from_bytes(b"\xff\xfe.jde");
    for args in [vec![bad], vec![OsStr::new("check"), bad], vec![OsStr::new("run"), bad]] {
        sb.jade(&args).code(2).stderr_has("invalid UTF-8");
    }
}

#[test]
fn bare_file_argument_runs_it() {
    // `jade file.jde` is the hidden shorthand for `jade run file.jde`.
    let sb = Sandbox::new("legacy");
    sb.write("hi.jde", HELLO);
    sb.jade(["hi.jde"]).ok().stdout_is("hello\n");
    sb.jade(["nope.jde"]).code(1).stderr_has("could not read 'nope.jde'");
}

// ── run ───────────────────────────────────────────────────────────────────────

#[test]
fn run_file_prints_and_exits_zero() {
    let sb = Sandbox::new("runfile");
    sb.write("hi.jde", HELLO);
    sb.jade(["run", "hi.jde"]).ok().stdout_is("hello\n");
    // The scratch build directory is gone afterwards.
    let left: Vec<_> = std::fs::read_dir(sb.work().parent().unwrap().join("tmp"))
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("jade-run-"))
        .collect();
    assert!(left.is_empty(), "jade run left its scratch directory behind");
}

#[test]
fn run_passes_arguments_after_double_dash() {
    let sb = Sandbox::new("runargs");
    sb.write("args.jde", "use std::env\nprint(env.args()[1])\n");
    sb.jade(["run", "args.jde", "--", "first", "second"]).ok().stdout_is("first\n");
}

#[test]
fn run_uncaught_raise_exits_one() {
    let sb = Sandbox::new("runraise");
    sb.write("boom.jde", "raise \"boom\"\n");
    let r = sb.jade(["run", "boom.jde"]);
    r.code(1);
}

#[test]
fn run_reports_unreadable_inputs() {
    let sb = Sandbox::new("runbad");
    std::fs::create_dir(sb.path("adir")).unwrap();
    sb.write("latin1.jde", b"print(\"\xe9\")\n");
    sb.jade(["run", "missing.jde"]).code(1).stderr_has("could not read 'missing.jde'");
    sb.jade(["run", "adir"]).code(1).stderr_has("could not read 'adir'");
    sb.jade(["run", "latin1.jde"]).code(1).stderr_has("valid UTF-8");
    #[cfg(unix)]
    {
        let p = sb.write("locked.jde", HELLO);
        if common::make_unreadable(&p) {
            sb.jade(["run", "locked.jde"]).code(1).stderr_has("could not read 'locked.jde'");
        }
    }
}

#[test]
fn run_syntax_error_names_the_file() {
    let sb = Sandbox::new("runsyntax");
    sb.write("broken.jde", "let = = (\n");
    sb.jade(["run", "broken.jde"]).code(1).stderr_has("broken.jde");
}

#[test]
fn run_without_target_outside_a_project_wants_main() {
    let sb = Sandbox::new("runnoproj");
    sb.jade(["run"]).code(1).stderr_has("main.jde' not found");
    sb.write("main.jde", HELLO);
    sb.jade(["run"]).ok().stdout_is("hello\n");
}

#[test]
fn run_without_target_runs_the_project_entry_from_a_subdirectory() {
    let sb = Sandbox::new("runproj");
    sb.jade(["new", "app"]).ok();
    std::fs::create_dir(sb.path("app/src")).unwrap();
    sb.jade_in(&sb.path("app/src"), ["run"]).ok().stdout_is("Hello from app!\n");
}

#[test]
fn run_script_from_the_manifest() {
    let sb = Sandbox::new("runscript");
    sb.write(
        "jade.toml",
        "[project]\nname = \"s\"\n\n[scripts]\ngreet = \"echo scripted\"\nfail = \"exit 7\"\n",
    );
    sb.jade(["run", "greet"]).ok().stdout_is("scripted\n");
    // A script's own exit code is passed through.
    sb.jade(["run", "fail"]).code(7);
    sb.jade(["run", "nope"]).code(1).stderr_has("no script named 'nope'").stderr_has("fail, greet");
}

#[test]
fn run_script_outside_a_project_says_there_is_no_manifest() {
    let sb = Sandbox::new("runscriptnoproj");
    sb.jade(["run", "greet"]).code(1).stderr_has("no jade.toml");
}

#[test]
fn broken_manifest_is_reported_not_ignored() {
    let sb = Sandbox::new("badtoml");
    sb.write("jade.toml", "garbage [[[\n");
    sb.write("main.jde", HELLO);
    sb.jade(["run"]).code(1).stderr_has("not valid TOML");
    sb.jade(["pkg", "list"]).code(1).stderr_has("not valid TOML");
    // `env` still reports, and says what is wrong on stderr.
    sb.jade(["env"]).ok().stderr_has("not valid TOML");
}

// ── check ─────────────────────────────────────────────────────────────────────

#[test]
fn check_accepts_a_good_file() {
    let sb = Sandbox::new("checkok");
    sb.write("hi.jde", HELLO);
    sb.jade(["check", "hi.jde"]).ok().stdout_has("hi.jde: ok");
    // A second check starts from the cache, and says the same.
    sb.jade(["check", "hi.jde"]).ok().stdout_has("hi.jde: ok");
}

#[test]
fn check_rejects_errors_and_bad_paths() {
    let sb = Sandbox::new("checkbad");
    sb.write("broken.jde", "let = = (\n");
    sb.write("undef.jde", "print(nope)\n");
    std::fs::create_dir(sb.path("adir")).unwrap();
    sb.jade(["check", "broken.jde"]).code(1).stderr_has("broken.jde");
    sb.jade(["check", "undef.jde"]).code(1).stderr_has("undef.jde");
    sb.jade(["check", "missing.jde"]).code(1).stderr_has("could not read 'missing.jde'");
    sb.jade(["check", "adir"]).code(1).stderr_has("could not read 'adir'");
    sb.jade(["check", ""]).code(1).stderr_has("could not read ''");
    sb.jade(["check"]).code(2).stderr_has("<FILE>");
}

#[test]
fn check_reports_an_unknown_import() {
    let sb = Sandbox::new("checkimport");
    sb.write("imp.jde", "use totally_made_up_module\nprint(1)\n");
    sb.jade(["check", "imp.jde"]).code(1).stderr_has("totally_made_up_module");
}

// ── build ─────────────────────────────────────────────────────────────────────

#[test]
fn build_writes_a_binary_that_runs() {
    let sb = Sandbox::new("build");
    sb.write("hi.jde", HELLO);
    sb.jade(["build", "hi.jde"]).ok().stderr_has("built: ");
    let bin = sb.path("hi");
    assert!(bin.is_file(), "default output is the file's stem");
    let out = std::process::Command::new(&bin).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hello\n");

    std::fs::create_dir(sb.path("dist")).unwrap();
    sb.jade(["build", "hi.jde", "-o", "dist/greeter"]).ok();
    assert!(sb.path("dist/greeter").is_file());
}

#[test]
fn build_emit_prints_instead_of_writing() {
    let sb = Sandbox::new("emit");
    sb.write("hi.jde", HELLO);
    sb.jade(["build", "hi.jde", "--emit", "ir"]).ok().stdout_has("define");
    sb.jade(["build", "hi.jde", "--emit", "mir"]).ok();
    sb.jade(["build", "hi.jde", "--emit", "asm"]).ok();
    assert!(!sb.path("hi").exists(), "--emit wrote a binary");
    sb.jade(["build", "hi.jde", "--emit", "kernels"]).code(1).stderr_has("no prompt");
    sb.jade(["build", "hi.jde", "--emit", "wasm"])
        .code(1)
        .stderr_has("unknown --emit format 'wasm'");
}

#[test]
fn build_refuses_bad_usage() {
    let sb = Sandbox::new("buildbad");
    sb.write("hi.jde", HELLO);
    std::fs::create_dir(sb.path("adir")).unwrap();
    sb.jade(["build"]).code(1).stderr_has("needs a file to compile");
    sb.jade(["build", "--lib", "hi.jde"]).code(1).stderr_has("`jade build --lib` is gone");
    sb.jade(["build", "missing.jde"]).code(1).stderr_has("could not read 'missing.jde'");
    sb.jade(["build", "adir"]).code(1).stderr_has("could not read 'adir'");
    sb.jade(["build", "hi.jde", "-o"]).code(2);
}

#[test]
fn build_checks_the_output_path_first() {
    let sb = Sandbox::new("buildout");
    sb.write("hi.jde", HELLO);
    std::fs::create_dir(sb.path("adir")).unwrap();
    sb.jade(["build", "hi.jde", "-o", "adir"]).code(1).stderr_has("is a directory");
    sb.jade(["build", "hi.jde", "-o", "no/such/dir/x"])
        .code(1)
        .stderr_has("directory 'no/such/dir' does not exist");
    sb.jade(["build", "hi.jde", "-o", ""]).code(1).stderr_has("`-o` needs a path");
}

// ── new / init ────────────────────────────────────────────────────────────────

#[test]
fn new_scaffolds_a_project() {
    let sb = Sandbox::new("new");
    sb.jade(["new", "app"]).ok().stdout_has("created: app/");
    for f in ["app/jade.toml", "app/main.jde", "app/.gitignore"] {
        assert!(sb.path(f).is_file(), "{f} missing");
    }
    assert!(sb.read("app/jade.toml").contains("name = \"app\""));
    sb.jade(["new", "app"]).code(1).stderr_has("already exists");

    sb.jade(["new", "bot", "--template", "llm"]).ok();
    assert!(sb.read("bot/main.jde").starts_with("prompt "));
}

#[test]
fn new_refuses_bad_names_and_templates() {
    let sb = Sandbox::new("newbad");
    sb.jade(["new", ""]).code(1).stderr_has("must not be empty");
    assert!(!sb.path("jade.toml").exists(), "`jade new \"\"` scaffolded the working directory");
    sb.jade(["new", "a/b"]).code(1).stderr_has("path separators");
    sb.jade(["new", "../escape"]).code(1).stderr_has("path separators");
    sb.jade(["new", ".hidden"]).code(1).stderr_has("start with '.'");
    sb.jade(["new", "x", "--template", "bogus"]).code(2).stderr_has("possible values");
    assert!(!sb.path("x").exists());
    sb.jade(["new"]).code(2).stderr_has("<NAME>");
}

#[test]
fn init_makes_the_working_directory_a_project() {
    let sb = Sandbox::new("init");
    sb.jade(["init"]).ok().stdout_has("created: main.jde");
    assert!(sb.read("jade.toml").contains("[project]"));
    sb.jade(["init"]).code(1).stderr_has("already contains a [project]");
    sb.jade(["run"]).ok().stdout_has("Hello from work!");
}

#[test]
fn init_keeps_an_existing_main() {
    let sb = Sandbox::new("initkeep");
    sb.write("main.jde", HELLO);
    let r = sb.jade(["init"]);
    r.ok();
    assert!(!r.stdout.contains("created: main.jde"));
    assert_eq!(sb.read("main.jde"), HELLO);
    sb.jade(["init", "--template", "nope"]).code(2).stderr_has("possible values");
}

// ── test ──────────────────────────────────────────────────────────────────────

#[test]
fn test_with_no_test_files_says_so() {
    let sb = Sandbox::new("testnone");
    sb.jade(["test"]).ok().stderr_has("no test files found");
    sb.jade(["test", "zzz"]).ok().stderr_has("no test files matching 'zzz'");
}

#[test]
fn test_runs_passing_and_failing_files() {
    let sb = Sandbox::new("test");
    sb.write("jade.toml", "[project]\nname = \"t\"\n");
    sb.write("test_good.jde", HELLO);
    sb.write("sub/math_test.jde", "print(1 + 1)\n");
    sb.jade(["test"]).ok().stdout_has("running 2 tests").stdout_has("2 passed; 0 failed");
    sb.jade(["test", "math"]).ok().stdout_has("running 1 test\n");

    sb.write("test_bad.jde", "raise \"nope\"\n");
    sb.jade(["test"]).code(1).stdout_has("test_bad ... FAILED").stdout_has("2 passed; 1 failed");
    // From a subdirectory, the project root is still where tests are found.
    sb.jade_in(&sb.path("sub"), ["test", "good"]).ok().stdout_has("test_good ... ok");
}

// ── fmt ───────────────────────────────────────────────────────────────────────

const MESSY: &str = "fn f() {\nreturn 1\n}   \nprint(f())\n";
const TIDY: &str = "fn f() {\n    return 1\n}\nprint(f())\n";

#[test]
fn fmt_rewrites_a_file() {
    let sb = Sandbox::new("fmt");
    sb.write("m.jde", MESSY);
    sb.jade(["fmt", "m.jde"]).ok().stderr_has("reformatted: m.jde");
    assert_eq!(sb.read("m.jde"), TIDY);
    // Formatted already: nothing to say, nothing to do.
    let r = sb.jade(["fmt", "m.jde"]);
    r.ok();
    assert!(r.stderr.is_empty(), "{}", r.stderr);
}

#[test]
fn fmt_check_reports_without_writing() {
    let sb = Sandbox::new("fmtcheck");
    sb.write("m.jde", MESSY);
    sb.write("t.jde", TIDY);
    sb.jade(["fmt", "--check", "m.jde"]).code(1).stderr_has("would reformat: m.jde");
    assert_eq!(sb.read("m.jde"), MESSY);
    sb.jade(["fmt", "--check", "t.jde"]).ok();
}

#[test]
fn fmt_walks_a_directory() {
    let sb = Sandbox::new("fmtdir");
    sb.write("src/a.jde", MESSY);
    sb.write("src/deep/b.jde", MESSY);
    sb.write("src/.hidden/c.jde", MESSY);
    sb.write("src/notes.txt", MESSY);
    sb.jade(["fmt", "--check", "src"]).code(1);
    sb.jade(["fmt", "src"]).ok();
    assert_eq!(sb.read("src/a.jde"), TIDY);
    assert_eq!(sb.read("src/deep/b.jde"), TIDY);
    assert_eq!(sb.read("src/.hidden/c.jde"), MESSY, "hidden directories are skipped");
    assert_eq!(sb.read("src/notes.txt"), MESSY);
    sb.jade(["fmt", "--check", "src"]).ok();

    std::fs::create_dir(sb.path("empty")).unwrap();
    sb.jade(["fmt", "empty"]).ok().stderr_has("no .jde files found in 'empty'");
}

#[test]
fn fmt_refuses_bad_paths() {
    let sb = Sandbox::new("fmtbad");
    sb.write("notes.txt", "x\n");
    sb.write("latin1.jde", b"print(\"\xe9\")\n");
    sb.jade(["fmt", "missing.jde"]).code(1).stderr_has("'missing.jde' not found");
    sb.jade(["fmt", "notes.txt"]).code(1).stderr_has("is not a .jde file or directory");
    sb.jade(["fmt", "latin1.jde"]).code(1).stderr_has("valid UTF-8");
    assert_eq!(std::fs::read(sb.path("latin1.jde")).unwrap(), b"print(\"\xe9\")\n");
    sb.jade(["fmt"]).code(2).stderr_has("<PATH>");
}

#[cfg(unix)]
#[test]
fn fmt_check_fails_on_a_directory_it_cannot_read() {
    // A tree with a part it could not look in has not been checked.
    let sb = Sandbox::new("fmtunreadable");
    sb.write("src/a.jde", TIDY);
    sb.write("src/locked/b.jde", MESSY);
    if !common::make_unreadable(&sb.path("src/locked")) {
        return; // running as root
    }
    sb.jade(["fmt", "--check", "src"]).code(1).stderr_has("could not read directory");
}

#[cfg(target_os = "linux")]
#[test]
fn fmt_handles_a_non_utf8_file_name() {
    // macOS refuses such a name outright, so this is Linux's case only.
    use std::os::unix::ffi::OsStrExt;
    let sb = Sandbox::new("fmtname");
    let name = std::ffi::OsStr::from_bytes(b"\xff.jde");
    std::fs::create_dir(sb.path("src")).unwrap();
    std::fs::write(sb.path("src").join(name), MESSY).unwrap();
    sb.jade(["fmt", "src"]).ok().stderr_has("reformatted:");
    assert_eq!(std::fs::read_to_string(sb.path("src").join(name)).unwrap(), TIDY);
}

// ── env ───────────────────────────────────────────────────────────────────────

#[test]
fn env_reports_the_sandboxed_cache() {
    let sb = Sandbox::new("env");
    let home = sb.home().display().to_string();
    sb.jade(["env"])
        .ok()
        .stdout_has(&format!("jade {VERSION}"))
        .stdout_has(&home)
        .stdout_has("platform");
    let r = sb.jade(["env", "--json"]);
    r.ok();
    let v: serde_json::Value = serde_json::from_str(&r.stdout).expect("env --json is JSON");
    assert_eq!(v["jade_version"], VERSION);
    assert!(v["cache"]["path"].as_str().unwrap().starts_with(&home));
    assert!(v["project"].is_null());
}

#[test]
fn env_shows_the_project() {
    let sb = Sandbox::new("envproj");
    sb.jade(["new", "app"]).ok();
    let r = sb.jade_in(&sb.path("app"), ["env", "--json"]);
    r.ok();
    let v: serde_json::Value = serde_json::from_str(&r.stdout).unwrap();
    assert_eq!(v["project"]["name"], "app");
    assert_eq!(v["project"]["entry"], "main.jde");
}

// ── cache ─────────────────────────────────────────────────────────────────────

#[test]
fn cache_info_and_clean() {
    let sb = Sandbox::new("cache");
    sb.write("hi.jde", HELLO);
    sb.jade(["check", "hi.jde"]).ok();
    sb.jade(["cache", "info"])
        .ok()
        .stdout_has(&sb.home().display().to_string())
        .stdout_has("total entries:   1");
    sb.jade(["cache", "clean", "--dry-run"]).ok().stdout_has("would remove 0 entries");
    sb.jade(["cache", "clean", "--older-than", "0", "--dry-run"]).ok().stdout_has("would remove");
    sb.jade(["cache", "clean"]).ok().stdout_has("removed 0 entries");
    sb.jade(["cache", "info"]).ok().stdout_has("total entries:   1");
}

#[test]
fn cache_clean_takes_any_day_count() {
    // Days times 86 400 overflowed u64, and the multiply panicked.
    let sb = Sandbox::new("cachebig");
    sb.jade(["cache", "clean", "--older-than", "18446744073709551615"]).ok();
    sb.jade(["cache", "clean", "--older-than", "-1"]).code(2);
    sb.jade(["cache", "clean", "--older-than", "soon"]).code(2).stderr_has("invalid value");
    sb.jade(["cache"]).code(2).stderr_has("Usage: jade cache <COMMAND>");
}

// ── pkg ───────────────────────────────────────────────────────────────────────

#[test]
fn pkg_outside_a_project_is_refused() {
    let sb = Sandbox::new("pkgnoproj");
    sb.jade(["pkg", "update"]).code(1).stderr_has("not inside a Jade project");
    sb.jade(["pkg"]).code(2).stderr_has("Usage: jade pkg <COMMAND>");
}

#[test]
fn pkg_in_an_empty_project() {
    let sb = Sandbox::new("pkgempty");
    sb.jade(["init"]).ok();
    sb.jade(["pkg", "list"]).ok().stdout_has("no dependencies");
    sb.jade(["pkg", "install"]).ok();
    sb.jade(["pkg", "install", "--locked"]).ok();
    sb.jade(["pkg", "remove", "x"]).code(1).stderr_has("no dependency named 'x'");
    sb.jade(["pkg", "add", "x"]).code(1).stderr_has("needs a source");
    sb.jade(["pkg", "add", "x", "--path", "a", "--git", "b"]).code(2).stderr_has("cannot be used");
    sb.jade(["pkg", "add", "x", "--tag", "v1"]).code(2);
}

#[test]
fn pkg_add_a_missing_path_leaves_the_manifest_alone() {
    let sb = Sandbox::new("pkgmissing");
    sb.jade(["init"]).ok();
    let before = sb.read("jade.toml");
    sb.jade(["pkg", "add", "dep", "--path", "nowhere"]).code(1);
    assert_eq!(sb.read("jade.toml"), before);
    sb.jade(["pkg", "list"]).ok().stdout_has("no dependencies");
}

#[test]
fn pkg_add_run_and_remove_a_local_source_package() {
    let sb = Sandbox::new("pkgpath");
    sb.write(
        "greet/jade.toml",
        "[package]\nname = \"greet\"\nversion = \"0.1.0\"\nexports = [\"hello\"]\n",
    );
    sb.write("greet/greet.jde", "fn hello() {\n    return \"hi from greet\"\n}\n");
    sb.jade(["new", "app"]).ok();
    let app = sb.path("app");
    std::fs::write(app.join("main.jde"), "use greet\nprint(greet.hello())\n").unwrap();

    sb.jade_in(&app, ["pkg", "add", "greet", "--path", "../greet"]).ok();
    assert!(app.join("jade.lock").is_file());
    sb.jade_in(&app, ["pkg", "list"]).ok().stdout_has("greet");
    sb.jade_in(&app, ["run"]).ok().stdout_is("hi from greet\n");
    sb.jade_in(&app, ["pkg", "install", "--locked"]).ok();

    sb.jade_in(&app, ["pkg", "remove", "greet"]).ok();
    assert!(!std::fs::read_to_string(app.join("jade.toml")).unwrap().contains("greet"));
}

// ── toolchain commands: refusal only ─────────────────────────────────────────

#[test]
fn toolchain_commands_refuse_unknown_flags() {
    // Never run for real: they reach the network or remove jade.
    let sb = Sandbox::new("toolchain");
    for cmd in ["upgrade", "reinstall", "uninstall"] {
        sb.jade([cmd, "--bogus"]).code(2).stderr_has("unexpected argument '--bogus'");
    }
    sb.jade(["upgrade", "extra"]).code(2);
}
