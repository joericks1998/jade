use super::{FieldOwner, JadeError, Result, Span};

fn span(line: usize, col: usize) -> Span {
    Span { line, col }
}

// ── Span carriage across variants ────────────────────────────────────────

#[test]
fn test_span_carried_unexpected_char() {
    let e = JadeError::UnexpectedChar { ch: '$', span: span(3, 7) };
    let JadeError::UnexpectedChar { ch, span } = e else { panic!() };
    assert_eq!(ch, '$');
    assert_eq!(span.line, 3);
    assert_eq!(span.col, 7);
}

#[test]
fn test_span_carried_arity_mismatch() {
    let e = JadeError::ArityMismatch { expected: 2, got: 3, span: span(10, 1) };
    let JadeError::ArityMismatch { expected, got, span } = e else { panic!() };
    assert_eq!(expected, 2);
    assert_eq!(got, 3);
    assert_eq!(span.line, 10);
}

// ── Display / formatting output ──────────────────────────────────────────

#[test]
fn test_display_unexpected_char() {
    let e = JadeError::UnexpectedChar { ch: '$', span: span(2, 5) };
    assert_eq!(e.to_string(), "[2:5] syntax error: unexpected character '$'");
}

#[test]
fn test_display_unexpected_token() {
    let e = JadeError::UnexpectedToken {
        expected: "identifier".into(),
        got: "integer".into(),
        span: span(1, 4),
    };
    assert_eq!(e.to_string(), "[1:4] syntax error: expected identifier, found integer");
}

#[test]
fn test_display_division_by_zero() {
    let e = JadeError::DivisionByZero { span: span(4, 9) };
    assert_eq!(e.to_string(), "[4:9] division by zero");
}

#[test]
fn test_display_invalid_shift() {
    let e = JadeError::InvalidShift { amount: 99, span: span(1, 1) };
    assert_eq!(e.to_string(), "[1:1] invalid shift amount 99");
}

#[test]
fn test_display_type_error_includes_message() {
    let e = JadeError::TypeError { message: "cannot add str and int".into(), span: span(6, 2) };
    assert_eq!(e.to_string(), "[6:2] type error: cannot add str and int");
}

#[test]
fn test_display_arity_mismatch() {
    let e = JadeError::ArityMismatch { expected: 1, got: 0, span: span(8, 3) };
    assert_eq!(e.to_string(), "[8:3] wrong number of arguments: expected 1, got 0");
}

#[test]
fn test_display_undefined_field() {
    let e = JadeError::UndefinedField {
        type_name: "Point".into(),
        field: "z".into(),
        owner: FieldOwner::Struct,
        span: span(2, 2),
    };
    assert_eq!(e.to_string(), "[2:2] class 'Point' has no field 'z'");
}

#[test]
fn test_display_undefined_field_on_a_value() {
    let arr = JadeError::UndefinedField {
        type_name: "array".into(),
        field: "map".into(),
        owner: FieldOwner::Value,
        span: span(2, 2),
    };
    assert_eq!(arr.to_string(), "[2:2] array has no method 'map'");

    let d = JadeError::UndefinedField {
        type_name: "dict".into(),
        field: "k".into(),
        owner: FieldOwner::Dict,
        span: span(1, 1),
    };
    assert_eq!(d.to_string(), "[1:1] dict has no key or method 'k'");
}

#[test]
fn test_display_unknown_package_fn() {
    let e = JadeError::UnknownPackageFn {
        package: "std::math".into(),
        name: "round".into(),
        available: vec!["floor".into(), "ceil".into()],
        span: span(3, 7),
    };
    assert_eq!(
        e.to_string(),
        "[3:7] std::math has no function 'round'\n  Available functions: floor, ceil"
    );
}

#[test]
fn unknown_package_function_omits_an_empty_list() {
    let error = JadeError::UnknownPackageFn {
        package: "tools".into(),
        name: "run".into(),
        available: Vec::new(),
        span: span(1, 2),
    };
    assert_eq!(error.to_string(), "[1:2] tools has no function 'run'");
}

#[test]
fn test_display_index_out_of_bounds() {
    let e = JadeError::IndexOutOfBounds { index: 5, len: 3, span: span(1, 1) };
    assert_eq!(e.to_string(), "[1:1] index 5 out of bounds (length 3)");
}

#[test]
fn test_display_inherited_field_clash() {
    let e = JadeError::InheritedFieldClash {
        field: "name".into(),
        owner: "Animal".into(),
        other: "Dog".into(),
        span: span(3, 1),
    };
    let text = e.to_string();
    assert!(text.contains("'name'"), "names the field: {text}");
    assert!(text.contains("Animal") && text.contains("Dog"), "names both sides: {text}");
}

#[test]
fn test_display_quoted_import_suggests_colon_notation() {
    // The Display impl strips `.jde` and rewrites `/` to `::` in the suggestion.
    let e = JadeError::QuotedImport { path: "lib/helper.jde".into(), span: span(1, 1) };
    assert!(e.to_string().starts_with(
        "[1:1] quoted file imports were removed. Import the module by name with `use lib::helper`"
    ), "got: {}", e);
}

#[test]
fn test_display_import_alias_removed() {
    let e = JadeError::ImportAlias { span: span(1, 1) };
    assert!(e.to_string().starts_with("[1:1] the `as` import alias was removed"), "got: {}", e);
}

#[test]
fn unexpected_eof_does_not_guess_the_missing_token() {
    let error = JadeError::UnexpectedEof { span: span(2, 7) };
    assert_eq!(error.to_string(), "[2:7] syntax error: unexpected end of file");
}

#[test]
fn prompt_field_hint_uses_the_field_name_in_both_forms() {
    let error = JadeError::PrefixDerefOnField { field: "question".into(), span: span(4, 1) };
    assert_eq!(
        error.to_string(),
        "[4:1] prefix '?' cannot read a prompt field. Write 'obj.(?question)' or 'obj~>question'"
    );
}

#[test]
fn prompt_failure_uses_the_attempt_count() {
    for (attempts, ending) in [(1, "1 attempt"), (2, "2 attempts")] {
        let error = JadeError::PromptOverflow { name: "query".into(), attempts, span: span(1, 4) };
        assert_eq!(
            error.to_string(),
            format!(
                "[1:4] prompt 'query' produced no valid value of the requested type after {ending}"
            )
        );
    }
}

#[test]
fn missing_rust_export_explains_how_to_expose_a_symbol() {
    let error = JadeError::UnknownFfiSymbol {
        module: "math".into(),
        symbol: "sum".into(),
        suggestion: None,
        span: span(3, 2),
    };
    let message = error.to_string();
    assert!(message.starts_with("[3:2] Rust package 'math' does not export 'sum'"));
    assert!(message.contains("#[jade::export]"));
}

#[test]
fn test_display_infile_wraps_cause_and_omits_span() {
    // `InFile` has no span of its own; it prefixes the wrapped cause's message.
    let inner = JadeError::DivisionByZero { span: span(7, 3) };
    let e = JadeError::InFile { file: "helpers.jde".into(), cause: Box::new(inner) };
    assert_eq!(e.to_string(), "in \"helpers.jde\": [7:3] division by zero");
}

#[test]
fn test_display_infile_nested_twice() {
    let inner = JadeError::UndefinedVariable { name: "x".into(), span: span(1, 1) };
    let mid = JadeError::InFile { file: "b.jde".into(), cause: Box::new(inner) };
    let outer = JadeError::InFile { file: "a.jde".into(), cause: Box::new(mid) };
    assert_eq!(outer.to_string(), "in \"a.jde\": in \"b.jde\": [1:1] undefined variable 'x'");
}

// ── `Result` alias ───────────────────────────────────────────────────────

#[test]
fn test_result_alias_ok() {
    fn ok() -> Result<i64> {
        Ok(42)
    }
    assert_eq!(ok().unwrap(), 42);
}

#[test]
fn test_result_alias_err() {
    fn boom() -> Result<i64> {
        Err(JadeError::DivisionByZero { span: span(1, 1) })
    }
    assert!(matches!(boom(), Err(JadeError::DivisionByZero { .. })));
}

// ── Span is Copy ─────────────────────────────────────────────────────────

#[test]
fn test_span_is_copy() {
    let a = span(5, 6);
    let b = a; // copy, not move
    assert_eq!(a.line, b.line);
    assert_eq!(a.col, b.col);
}
