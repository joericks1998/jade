//! Checks against a real model, compared with llama.cpp.
//!
//! These build programs that run the model the dovata process holds, and
//! compare what they print with llama.cpp's own tools run on the same GGUF
//! file. They need a Mac with Metal, a running dovata process holding one
//! model, and `llama-tokenize` and `llama-simple` on `PATH`; anywhere else
//! they say what is missing and pass, the way dovata's quantize tests skip
//! without `llama-quantize`.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Purpose: This function finds what the checks need, or says what is missing.
///
/// Outputs: the model file dovata holds, or `None` after printing why the
/// checks are skipped.
fn model_file() -> Option<PathBuf> {
    let apple = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let nvidia = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    if !apple && !nvidia {
        eprintln!(
            "skipped: inference runs on Apple Silicon and on NVIDIA GPUs on Linux only so far"
        );
        return None;
    }
    for tool in ["llama-tokenize", "llama-simple"] {
        if Command::new(tool).arg("--help").output().is_err() {
            eprintln!(
                "skipped: {tool} is not installed (brew install llama.cpp, or a build of llama.cpp on PATH)"
            );
            return None;
        }
    }
    let models = match dovata::host::connect().and_then(|p| p.models()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("skipped: {e}");
            return None;
        }
    };
    if models.len() != 1 {
        eprintln!(
            "skipped: dovata holds {} models, and these checks use exactly one",
            models.len()
        );
        return None;
    }
    Some(models[0].files.first()?.path.clone())
}

/// Purpose: This function builds a program and runs it.
///
/// Inputs:
/// - `tag`: names the scratch directory.
/// - `src`: the program.
///
/// Outputs: what it printed.
fn run(tag: &str, src: &str) -> String {
    let dir = std::env::temp_dir().join(format!("jade_infer_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.jde");
    std::fs::write(&file, src).unwrap();
    let tokens = crate::frontend::lexer::tokenize(src).unwrap();
    let ast = crate::frontend::parser::parse(tokens).unwrap();
    let program = crate::typechecker::resolve::resolve(ast).unwrap();
    let bin = dir.join("main");
    let cache = dir.join("lib");
    crate::build::compile(program, Some(&file), &bin, crate::build::Emit::Binary, Some(&cache))
        .unwrap();
    let out = Command::new(&bin).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Purpose: This function asks llama.cpp for a text's token ids.
fn llama_ids(model: &Path, text: &str) -> String {
    let out = Command::new("llama-tokenize")
        .arg("-m")
        .arg(model)
        .args(["--ids", "--log-disable", "--prompt", text])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).lines().last().unwrap_or("").trim().to_string()
}

#[test]
fn the_prelude_tokenizes_as_llama_cpp_does() {
    let Some(model) = model_file() else { return };
    let texts = [
        "Hello, world! It's 2025: naïve café 中文 123456 x",
        "  two  spaces\n\nnew lines\tand tabs <|im_start|>user\nhi<|im_end|>",
        "HTTPServer parseJSON iPhone 日本ABC a/b//c.TXT",
        "I'VE seen 3.14159 and   -42, ok?!  ",
    ];
    // The prelude's own functions, called by name: its source pasted in front.
    let mut src = super::rewrite::PRELUDE.to_string();
    for t in texts {
        let lit = serde_json::to_string(t).unwrap();
        src.push_str(&format!("\nprint(encode({lit}))"));
    }
    src.push_str("\nprint(decode(encode(\"round trip: héllo 🚀 ok\")))\n");
    let got = run("tokenize", &src);
    let lines: Vec<&str> = got.lines().collect();
    for (i, t) in texts.iter().enumerate() {
        assert_eq!(lines[i], llama_ids(&model, t), "tokenizing {t:?}");
    }
    assert_eq!(lines[texts.len()], "round trip: héllo 🚀 ok");
}

/// A stage that passes on the first `n` pieces of a reply, which stops the model.
const FIRST: &str = "pipe fn first(src, n = 1) {\n    let k = 0\n    for piece in src {\n        \
                     yield piece\n        k = k + 1\n        if (k >= n) {\n            return\n        \
                     }\n    }\n}\n";

#[test]
fn a_reply_matches_llama_cpps_greedy_one() {
    let Some(model) = model_file() else { return };
    let prompt = "The capital of France is";
    let got =
        run("generate", &format!("{FIRST}prompt p = \"{prompt}\"\n?p |> first(n = 16) |> print\n"));
    let out = Command::new("llama-simple")
        .arg("-m")
        .arg(&model)
        .args(["-n", "16", prompt])
        .output()
        .unwrap();
    let theirs = String::from_utf8_lossy(&out.stdout);
    let theirs = theirs.trim_start().strip_prefix(prompt).unwrap_or(&theirs).trim_end();
    assert_eq!(got.trim_end(), theirs);
}

/// Purpose: This function runs a program through the passes before checking
/// and gives the grammars the inference rewrite found.
fn grammars_of(src: &str) -> Result<Vec<crate::gbnf::Dfa>, String> {
    let tokens = crate::frontend::lexer::tokenize(src).map_err(|e| e.to_string())?;
    let ast = crate::frontend::parser::parse(tokens).map_err(|e| e.to_string())?;
    let tree = crate::typechecker::resolve::resolve(ast).map_err(|e| e.to_string())?;
    let stmts = crate::mir::imports::namespace_program(tree.stmts).map_err(|e| format!("{e:?}"))?;
    Ok(super::rewrite::inject_routed(stmts)?.grammars)
}

#[test]
fn grammarkit_json_builds_a_class_s_object_once_per_class() {
    let src = r#"
use dovata::grammarkit
class City {
    @public name,
    @public @int population,
    @public @float area,
    @public let coastal = false,
    prompt hint = "a big one"
}
grammar CityJson = grammarkit.json(City)
prompt p = "Describe a city."
?p |> grammarkit.json(City) |> print
?p |> grammarkit.json(City) |> print
print(toString(?p |> CityJson))
"#;
    let city = r#"{"name": "Oslo", "population": 709000, "area": 454.0, "coastal": true}"#;
    let with_hint =
        r#"{"name": "Oslo", "population": 709000, "area": 454.0, "coastal": true, "hint": "x"}"#;
    // The declaration's, and one for both stages; grammarkit's own grammars,
    // which no stage names, get none.
    let grammars = grammars_of(src).expect("builds");
    assert_eq!(grammars.len(), 2);
    for g in grammars {
        assert!(g.matches(city));
        assert!(!g.matches(with_hint), "a prompt field is not data");
        assert!(!g.matches(r#"{"name": 5, "population": 1, "area": 1, "coastal": true}"#));
    }
}

#[test]
fn only_the_grammars_a_stage_names_get_tables() {
    let src = r#"
use std::gbnf
use dovata::grammarkit
grammar YesNo = gbnf.compile("\"yes\" | \"no\"")
grammar Unused = gbnf.compile("[a-z]+")
prompt p = "Is it?"
?p |> YesNo |> print
print(toInt(?p |> grammarkit.int))
print(toInt(?p |> grammarkit.int))
"#;
    let grammars = grammars_of(src).expect("builds");
    assert_eq!(grammars.len(), 2, "YesNo and grammarkit.int, once");
    assert!(grammars.iter().any(|g| g.matches("yes")));
    assert!(grammars.iter().any(|g| g.matches("-42")));
    assert!(!grammars.iter().any(|g| g.matches("abc")), "Unused has no tables");
}

#[test]
fn an_unused_grammar_as_a_value_is_still_misplaced() {
    let src = "use std::gbnf\ngrammar G = gbnf.compile(\"[a-z]+\")\nprint(G)\n";
    let err = grammars_of(src).expect_err("refused");
    assert!(err.contains("goes straight after a prompt's '?'"), "{err}");
}

#[test]
fn grammarkit_json_outside_a_stage_is_misplaced() {
    let src =
        "use dovata::grammarkit\nclass City {\n    @public name\n}\nprint(grammarkit.json(City))\n";
    let err = grammars_of(src).expect_err("refused");
    assert!(err.contains("goes straight after a prompt's '?'"), "{err}");
}
