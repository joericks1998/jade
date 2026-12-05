//! The stable half of the fuzz harness: no input may panic `jade check`.
//!
//! `compiler/fuzz/` holds the cargo-fuzz target, which needs nightly and runs
//! for as long as it is given. This runs in every `cargo test` instead, on
//! stable, in a fixed amount of time and with the same inputs every run. Each
//! example in `examples/` is mutated the ways a program being typed or pasted
//! goes wrong: cut off part way, missing a token, a token doubled, a character
//! changed, a line from another file dropped in. Then every crash the fuzzer
//! has found, minimized and kept in `compiler/fuzz/regressions/`, runs as it
//! is. Every one of those inputs may be rejected; none may panic.
//!
//! The inputs are checked through [`super::check::check_detached`], the same
//! stages `jade check` runs, in a scratch directory that belongs to no
//! project, so no input reaches a dependency, the network or dovata.

use std::{
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{Mutex, atomic::AtomicUsize, atomic::Ordering},
};

use super::check::check_detached;

/// A tiny deterministic generator (xorshift64*), so a failure names an input
/// that the next run builds again. Seeded per file from its name.
struct Rng(u64);

impl Rng {
    fn new(seed: &str) -> Self {
        // FNV-1a of the seed; never zero, which xorshift cannot leave.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in seed.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        Rng(h | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next() % n as u64) as usize }
    }
}

/// Characters a mutation writes in place of another: the ones that open,
/// close or change the meaning of a construct, which is where a parser's
/// assumptions live.
const SUBSTITUTES: &[&str] = &[
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    "\"",
    "'",
    "f\"",
    "\n",
    ",",
    ":",
    "::",
    ".",
    "...",
    "=",
    "?",
    "~>",
    "|>",
    "@",
    "-",
    "!",
    "0",
    "0x",
    "9999999999999999999",
    "1.5",
    "_",
    "let ",
    "fn ",
    "use ",
    "return ",
    "yield ",
    "await ",
    "self",
    "class ",
    "struct ",
    "{x}",
    "\\",
    "x",
];

/// Every `.jde` file under `dir`, sorted.
fn jde_files(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "jde") {
                out.push(path);
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, &mut out);
    out.sort();
    out
}

/// Split source into tokens roughly the way the lexer would: runs of word
/// characters, runs of whitespace, and single punctuation characters. Exact
/// agreement with the lexer does not matter; the pieces only need to be the
/// units a person adds or drops.
fn pieces(src: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev: Option<u8> = None;
    for (i, c) in src.char_indices() {
        let k = char_class(c);
        if prev.is_some() && (prev != Some(k) || k == 2) {
            out.push(&src[start..i]);
            start = i;
        }
        prev = Some(k);
    }
    if start < src.len() {
        out.push(&src[start..]);
    }
    out
}

/// The class of a character for [`pieces`]: 0 a word character, 1 white space,
/// 2 punctuation.
fn char_class(c: char) -> u8 {
    if c.is_alphanumeric() || c == '_' {
        0
    } else if c.is_whitespace() {
        1
    } else {
        2
    }
}

/// Join the pieces of a source back up, dropping the one at `skip`, doubling
/// the one at `dup` and replacing the one `swap` names.
fn join_pieces(
    toks: &[&str],
    capacity: usize,
    skip: Option<usize>,
    dup: Option<usize>,
    swap: Option<(usize, &str)>,
) -> String {
    let mut s = String::with_capacity(capacity);
    for (i, t) in toks.iter().enumerate() {
        if skip == Some(i) {
            continue;
        }
        match swap {
            Some((j, with)) if j == i => s.push_str(with),
            _ => s.push_str(t),
        }
        if dup == Some(i) {
            s.push_str(t);
        }
    }
    s
}

/// The mutants of one source file: about a hundred, the same every run.
fn mutants(name: &str, src: &str, donor: &str) -> Vec<(String, String)> {
    let mut rng = Rng::new(name);
    let mut out = Vec::new();
    let boundaries: Vec<usize> = src.char_indices().map(|(i, _)| i).collect();
    if boundaries.is_empty() {
        return out;
    }

    // Cut off at evenly spaced points, as an editor saves a half-typed file.
    let cuts = 32.min(boundaries.len());
    for k in 1..=cuts {
        let at = boundaries[k * (boundaries.len() - 1) / cuts];
        out.push((format!("truncate at byte {at}"), src[..at].to_string()));
    }

    let toks = pieces(src);
    let join = |skip: Option<usize>, dup: Option<usize>, swap: Option<(usize, &str)>| {
        join_pieces(&toks, src.len() + 16, skip, dup, swap)
    };
    // Only pieces that are not whitespace are worth dropping or doubling.
    let solid: Vec<usize> = (0..toks.len()).filter(|&i| !toks[i].trim().is_empty()).collect();
    for _ in 0..32 {
        let i = solid[rng.below(solid.len())];
        out.push((format!("delete token {i} {:?}", toks[i]), join(Some(i), None, None)));
    }
    for _ in 0..16 {
        let i = solid[rng.below(solid.len())];
        out.push((format!("duplicate token {i} {:?}", toks[i]), join(None, Some(i), None)));
    }
    for _ in 0..40 {
        let i = solid[rng.below(solid.len())];
        let with = SUBSTITUTES[rng.below(SUBSTITUTES.len())];
        out.push((
            format!("replace token {i} {:?} with {with:?}", toks[i]),
            join(None, None, Some((i, with))),
        ));
    }

    // Flip a byte; keep the result only when it is still UTF-8, since `jade
    // check` refuses anything else before the lexer sees it.
    for _ in 0..16 {
        let mut bytes = src.as_bytes().to_vec();
        let at = rng.below(bytes.len());
        bytes[at] ^= 1 << rng.below(7);
        if let Ok(s) = String::from_utf8(bytes) {
            out.push((format!("flip a bit of byte {at}"), s));
        }
    }

    // Drop a line from another file in at a line boundary.
    let lines: Vec<&str> = src.split_inclusive('\n').collect();
    let donor_lines: Vec<&str> = donor.split_inclusive('\n').collect();
    for _ in 0..8 {
        if donor_lines.is_empty() {
            break;
        }
        let at = rng.below(lines.len() + 1);
        let line = donor_lines[rng.below(donor_lines.len())];
        let mut s: String = lines[..at].concat();
        s.push_str(line);
        if !line.ends_with('\n') {
            s.push('\n');
        }
        s.push_str(&lines[at..].concat());
        out.push((format!("splice {line:?} at line {}", at + 1), s));
    }
    out
}

/// Inputs nested far deeper than any program, each of which must be refused
/// with the nesting limit's error rather than overflow the stack.
fn deep_inputs() -> Vec<(String, String)> {
    let n = 20_000;
    let mut out = vec![
        ("parens".to_string(), format!("print({}1{})", "(".repeat(n), ")".repeat(n))),
        ("lists".to_string(), format!("let x = {}1{}", "[".repeat(n), "]".repeat(n))),
        ("unclosed parens".to_string(), "(".repeat(n)),
        ("unclosed braces".to_string(), "{".repeat(n)),
        ("unclosed brackets".to_string(), "[".repeat(n)),
        ("negations".to_string(), format!("let x = {}1", "-".repeat(n))),
        ("nots".to_string(), format!("let x = {}true", "not ".repeat(n))),
        ("bitwise nots".to_string(), format!("let x = {}1", "~".repeat(n))),
        ("awaits".to_string(), format!("async fn f() {{ {}1 }}", "await ".repeat(n))),
        ("ifs".to_string(), format!("{}print(1){}", "if (true) {\n".repeat(n), "}\n".repeat(n))),
        ("whiles".to_string(), format!("{}{}", "while (true) {\n".repeat(n), "}\n".repeat(n))),
        ("lambdas".to_string(), format!("let f = {}1", "fn() => ".repeat(n))),
        ("dicts".to_string(), format!("let d = {}1{}", "{\"a\": ".repeat(n), "}".repeat(n))),
        ("calls".to_string(), format!("let x = f{}", "()".repeat(n))),
        ("indexing".to_string(), format!("let x = a{}", "[0]".repeat(n))),
        ("fields".to_string(), format!("let x = a{}", ".b".repeat(n))),
        ("additions".to_string(), format!("let x = 1{}", " + 1".repeat(n))),
        ("pipes".to_string(), format!("let x = 1{}", " |> f".repeat(n))),
        ("f-strings".to_string(), {
            let mut s = "1".to_string();
            for _ in 0..200 {
                s = format!("f\"{{{s}}}\"");
            }
            format!("print({s})")
        }),
    ];
    // The deepest nesting the parser accepts must still get through every
    // later stage, which recurse over the same tree.
    let ok = crate::frontend::error::MAX_NESTING_DEPTH / 2;
    out.push((
        "parens at half the limit".into(),
        format!("print({}1{})", "(".repeat(ok), ")".repeat(ok)),
    ));
    out.push((
        "ifs at half the limit".into(),
        format!("{}print(1){}", "if (true) {\n".repeat(ok), "}\n".repeat(ok)),
    ));
    out
}

/// Check every input on threads with the compiler's stack, and return the
/// ones that panicked.
fn panicking(inputs: Vec<(String, String)>) -> Vec<(String, String, String)> {
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    std::thread::scope(|scope| spawn_checkers(scope, workers, &next, &inputs, &failures));
    let mut f = failures.into_inner().unwrap();
    f.sort();
    f
}

/// Start `workers` checking threads with the compiler's stack in `scope`.
fn spawn_checkers<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    workers: usize,
    next: &'env AtomicUsize,
    inputs: &'env [(String, String)],
    failures: &'env Mutex<Vec<(String, String, String)>>,
) {
    for _ in 0..workers {
        std::thread::Builder::new()
            .stack_size(crate::frontend::error::COMPILER_STACK_SIZE)
            .spawn_scoped(scope, move || check_inputs(next, inputs, failures))
            .expect("spawn a checking thread");
    }
}

/// Check inputs, taking the next unclaimed one each time, until none are
/// left, and note each that panicked with its message.
fn check_inputs(
    next: &AtomicUsize,
    inputs: &[(String, String)],
    failures: &Mutex<Vec<(String, String, String)>>,
) {
    loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        let Some((what, src)) = inputs.get(i) else { break };
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| check_detached(src))) {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(ToString::to_string))
                .unwrap_or_default();
            failures.lock().unwrap().push((what.clone(), msg, src.clone()));
        }
    }
}

/// Fail with every panicking input, each shown in full up to a point, so the
/// report alone is enough to reproduce one.
fn assert_none(kind: &str, failures: &[(String, String, String)]) {
    let shown: Vec<String> =
        failures.iter().take(8).map(|(what, msg, src)| shown_failure(what, msg, src)).collect();
    assert!(
        failures.is_empty(),
        "{} {kind} input(s) panicked `jade check`. Minimize one, fix the panic, and add it to \
         compiler/fuzz/regressions/:\n  {}",
        failures.len(),
        shown.join("\n  ")
    );
}

/// One panicking input as the report shows it, the input cut to 600 bytes.
fn shown_failure(what: &str, msg: &str, src: &str) -> String {
    let mut s = src.to_string();
    if s.len() > 600 {
        let mut cut = 600;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s.push_str("…");
    }
    format!("{what}\n    panicked: {msg}\n    input: {s:?}")
}

fn compiler_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// The crashes the fuzzer has found, each one minimized. Kept as they are so
/// a fixed panic stays fixed.
#[test]
fn fuzz_regressions_do_not_panic() {
    let files = jde_files(&compiler_dir().join("fuzz/regressions"));
    assert!(!files.is_empty(), "compiler/fuzz/regressions/ holds no .jde files");
    let mut inputs = Vec::new();
    for p in &files {
        let src = fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        inputs.push((p.file_name().unwrap().to_string_lossy().into_owned(), src));
    }
    assert_none("regression", &panicking(inputs));
}

#[test]
fn deeply_nested_input_does_not_overflow() {
    assert_none("deeply nested", &panicking(deep_inputs()));
}

/// Mutate every example and check each mutant. Deterministic: the same
/// mutants every run, so a failure here reproduces.
#[test]
fn mutated_examples_do_not_panic() {
    let root = compiler_dir().parent().unwrap_or(compiler_dir());
    let files = jde_files(&root.join("examples"));
    assert!(!files.is_empty(), "no .jde fixtures found under examples/");
    let mut sources: Vec<(String, String)> = Vec::new();
    for p in &files {
        let rel = p.strip_prefix(root).unwrap_or(p).display().to_string();
        if let Ok(s) = fs::read_to_string(p) {
            sources.push((rel, s));
        }
    }
    let mut inputs = Vec::new();
    for (i, (name, src)) in sources.iter().enumerate() {
        let donor = &sources[(i * 7 + 3) % sources.len()].1;
        for (what, mutant) in mutants(name, src, donor) {
            inputs.push((format!("{name}: {what}"), mutant));
        }
    }
    assert_none("mutated example", &panicking(inputs));
}
