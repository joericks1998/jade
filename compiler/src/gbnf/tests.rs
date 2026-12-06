use super::*;

fn dfa(src: &str) -> Dfa {
    compile(src).unwrap_or_else(|e| panic!("{src:?} did not compile: {e:?}"))
}

fn error(src: &str) -> GbnfError {
    match compile(src) {
        Ok(_) => panic!("{src:?} compiled"),
        Err(e) => e,
    }
}

#[test]
fn a_bare_expression_is_the_root() {
    let g = dfa(r#""yes" | "no""#);
    assert!(g.matches("yes"));
    assert!(g.matches("no"));
    assert!(!g.matches("ye"));
    assert!(!g.matches("yes "));
    assert!(!g.matches("maybe"));
}

#[test]
fn rules_start_from_root() {
    let g = dfa(
        "root ::= greeting \" \" name\ngreeting ::= \"hi\" | \"hello\"\nname ::= [A-Z] [a-z]*\n",
    );
    assert!(g.matches("hi Ann"));
    assert!(g.matches("hello Bo"));
    assert!(!g.matches("hello bo"));
    assert!(!g.matches("hey Bo"));
}

#[test]
fn a_prefix_of_a_match_is_live_but_not_accepting() {
    let g = dfa(r#""yes" | "no""#);
    let s = g.walk(g.start, b"ye");
    assert_ne!(s, DEAD);
    assert!(!g.accepting[s as usize]);
    assert_eq!(g.walk(g.start, b"yex"), DEAD);
}

#[test]
fn text_after_a_whole_match_is_dead() {
    let g = dfa(r#""yes""#);
    assert_eq!(g.walk(g.start, b"yesx"), DEAD);
    assert_eq!(g.walk(g.start, b"yes "), DEAD);
}

#[test]
fn repetitions_count() {
    let g = dfa("[0-9]{2,3}");
    assert!(!g.matches("1"));
    assert!(g.matches("12"));
    assert!(g.matches("123"));
    assert!(!g.matches("1234"));
    let g = dfa("\"a\"+ \"b\"? \"c\"*");
    assert!(g.matches("a"));
    assert!(g.matches("aabccc"));
    assert!(!g.matches("b"));
    let g = dfa("[0-9]{3}");
    assert!(g.matches("123"));
    assert!(!g.matches("12"));
    let g = dfa("[0-9]{1,}");
    assert!(g.matches("1234567"));
}

#[test]
fn a_negated_class_takes_any_other_char_in_utf8() {
    let g = dfa("\"\\\"\" [^\"]* \"\\\"\"");
    assert!(g.matches("\"héllo wörld\""));
    assert!(!g.matches("\"a\"b\""));
    // Half of a two-byte char is live, never accepting.
    let s = g.walk(g.start, &[b'"', 0xC3]);
    assert_ne!(s, DEAD);
    // A byte that starts no char is dead.
    assert_eq!(g.walk(g.start, &[b'"', 0xFF]), DEAD);
}

#[test]
fn escapes_in_literals_and_classes() {
    let g = dfa(r#""a\nb" [\x41-\x43] "é""#);
    assert!(g.matches("a\nbBé"));
    assert!(!g.matches("a\nbDé"));
}

#[test]
fn any_char_includes_a_newline() {
    let g = dfa(". .");
    assert!(g.matches("\n€"));
    assert!(!g.matches("a"));
}

#[test]
fn comments_and_groups() {
    let g =
        dfa("# a list\nroot ::= \"[\" ( item ( \",\" item )* )? \"]\" # closed\nitem ::= [0-9]+\n");
    assert!(g.matches("[]"));
    assert!(g.matches("[1,22,3]"));
    assert!(!g.matches("[1,]"));
}

#[test]
fn a_rule_in_itself_is_unrolled_to_the_max_depth() {
    let g = dfa("root ::= \"(\" root \")\" | \"x\"");
    let deep = |n: usize| format!("{}x{}", "(".repeat(n), ")".repeat(n));
    assert!(g.matches(&deep(0)));
    assert!(g.matches(&deep(MAX_DEPTH - 1)));
    assert!(!g.matches(&deep(MAX_DEPTH)));
}

#[test]
fn a_rule_newline_inside_a_group_is_space() {
    let g = dfa("root ::= (\n  \"a\"\n  | \"b\"\n)\n");
    assert!(g.matches("a"));
    assert!(g.matches("b"));
}

#[test]
fn errors_say_where() {
    let e = error("root ::= thing");
    assert_eq!(e.offset, 9);
    assert!(e.message.contains("'thing'"), "{e:?}");
    assert!(error(r#""open"#).message.contains("not closed"));
    assert!(error("[a-").message.contains("not closed"));
    assert!(error("(\"a\"").message.contains("not closed"));
    assert!(error("name ::= \"a\"").message.contains("'root'"));
    assert!(error("root ::= \"a\"\nroot ::= \"b\"").message.contains("twice"));
    assert!(error("[z-a]").message.contains("reversed"));
    assert!(error(r#""\q""#).message.contains("not an escape"));
    assert!(error(r#""\x4""#).message.contains("not a char"));
    assert!(error("\"a\"{3,1}").message.contains("counts down"));
    assert!(error("\"a\"{x}").message.contains("count"));
    assert!(error("\"a\"{2").message.contains("not closed"));
    assert!(error("\"a\" )").message.contains("unexpected"));
    assert!(error("@").message.contains("unexpected"));
}

#[test]
fn a_grammar_that_matches_nothing_is_refused() {
    assert!(error("root ::= root").message.contains("matches no text"));
}

#[test]
fn a_grammar_that_doubles_each_level_is_too_large() {
    let e = error("root ::= \"(\" root root root root \")\" | \"x\"");
    assert!(e.message.contains("too large") || e.message.contains("automaton"), "{e:?}");
}

#[test]
fn random_text_never_panics() {
    let pieces = [
        "\"", "[", "]", "(", ")", "|", "*", "+", "?", "{", "}", ",", "::=", "root", "a", "\\", "^",
        "-", "#", "\n", " ", ".",
    ];
    let mut seed = 0x2545F4914F6CDD1Du64;
    for _ in 0..3000 {
        let mut src = String::new();
        for _ in 0..(seed % 12) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            src.push_str(pieces[(seed % pieces.len() as u64) as usize]);
        }
        let _ = compile(&src);
        seed = seed.wrapping_add(1);
    }
}

#[test]
fn a_json_object_takes_its_fields_in_order() {
    let fields = vec![
        ("name".to_string(), JsonValue::Str),
        ("population".to_string(), JsonValue::Int),
        ("area".to_string(), JsonValue::Float),
        ("coastal".to_string(), JsonValue::Bool),
        ("grade".to_string(), JsonValue::Char),
    ];
    let dfa = compile(&json_object(&fields)).unwrap();
    let good = [
        r#"{"name": "Tokyo", "population": 37400068, "area": 2194.07, "coastal": true, "grade": "A"}"#,
        "{\n  \"name\": \"S\\u00e3o \\\"P\\\"\",\n  \"population\": 0,\n  \"area\": -1e3,\n  \"coastal\": false,\n  \"grade\": \"\\n\"\n}",
    ];
    for t in good {
        assert!(dfa.matches(t), "takes {t}");
    }
    let bad = [
        r#"{"population": 1, "name": "x", "area": 1, "coastal": true, "grade": "A"}"#,
        r#"{"name": "x", "population": 1.5, "area": 1, "coastal": true, "grade": "A"}"#,
        r#"{"name": "x", "population": 1, "area": 1, "coastal": "yes", "grade": "A"}"#,
        r#"{"name": "x", "population": 1, "area": 1, "coastal": true, "grade": "AB"}"#,
        r#"{"name": "x", "population": 1, "area": 1, "coastal": true}"#,
        "{\"name\": \"a\nb\", \"population\": 1, \"area\": 1, \"coastal\": true, \"grade\": \"A\"}",
    ];
    for t in bad {
        assert!(!dfa.matches(t), "refuses {t}");
    }
}

#[test]
fn a_json_object_with_no_fields_is_braces() {
    let dfa = compile(&json_object(&[])).unwrap();
    assert!(dfa.matches("{}"));
    assert!(dfa.matches("{ \n}"));
    assert!(!dfa.matches("{\"a\": 1}"));
}
