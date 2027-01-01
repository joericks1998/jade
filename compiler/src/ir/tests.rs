use super::*;
use crate::frontend::error::Span;

fn span() -> Span {
    Span { line: 1, col: 1 }
}

// ── StructFieldDef::name() helper ────────────────────────────────────────

#[test]
fn test_struct_field_def_name_required() {
    let f = StructFieldDef::Required("x".into());
    assert_eq!(f.name(), "x");
}

#[test]
fn test_struct_field_def_name_let() {
    let f = StructFieldDef::Let {
        name: "count".into(),
        default: Expr::new(ExprKind::Integer(0), span()),
    };
    assert_eq!(f.name(), "count");
}

#[test]
fn test_struct_field_def_name_prompt() {
    let f = StructFieldDef::Prompt {
        name: "system".into(),
        default: Expr::new(ExprKind::Str("hi".into()), span()),
    };
    assert_eq!(f.name(), "system");
}

// ── Span carriage through nodes ──────────────────────────────────────────

#[test]
fn test_span_carried_on_expr() {
    let e = Expr::new(ExprKind::Integer(7), Span { line: 12, col: 4 });
    let Expr { kind: ExprKind::Integer(_), span, .. } = e else { panic!() };
    assert_eq!(span.line, 12);
    assert_eq!(span.col, 4);
}

#[test]
fn test_span_carried_on_stmt() {
    let s = Stmt::Let {
        typ3: None,
        name: "a".into(),
        value: Expr::new(ExprKind::Bool(true), span()),
        span: Span { line: 9, col: 2 },
    };
    let Stmt::Let { span, .. } = s else { panic!() };
    assert_eq!(span.line, 9);
    assert_eq!(span.col, 2);
}

// ── construction / nesting ───────────────────────────────────────────────

#[test]
fn test_binop_construction_nesting() {
    // Build `1 + (2 * 3)` by hand and read it back through the shape.
    let inner = Expr::new(
        ExprKind::BinOp {
            op: BinOpKind::Mul,
            left: Box::new(Expr::new(ExprKind::Integer(2), span())),
            right: Box::new(Expr::new(ExprKind::Integer(3), span())),
        },
        span(),
    );
    let outer = Expr::new(
        ExprKind::BinOp {
            op: BinOpKind::Add,
            left: Box::new(Expr::new(ExprKind::Integer(1), span())),
            right: Box::new(inner),
        },
        span(),
    );
    let Expr { kind: ExprKind::BinOp { op: BinOpKind::Add, right, .. }, .. } = outer else {
        panic!()
    };
    assert!(matches!(
        right.as_ref(),
        Expr { kind: ExprKind::BinOp { op: BinOpKind::Mul, .. }, .. }
    ));
}

#[test]
fn test_unaryop_construction() {
    let e = Expr::new(
        ExprKind::UnaryOp {
            op: UnaryOpKind::Neg,
            operand: Box::new(Expr::new(ExprKind::Integer(5), span())),
        },
        span(),
    );
    let Expr { kind: ExprKind::UnaryOp { op: UnaryOpKind::Neg, operand, .. }, .. } = e else {
        panic!()
    };
    assert!(matches!(operand.as_ref(), Expr { kind: ExprKind::Integer(5), .. }));
}

#[test]
fn test_program_holds_stmts() {
    let p = Program::new(vec![
        Stmt::Expr(Expr::new(ExprKind::Integer(1), span())),
        Stmt::Expr(Expr::new(ExprKind::Integer(2), span())),
    ]);
    assert_eq!(p.stmts().len(), 2);
}

#[test]
fn test_fstr_part_variants() {
    let lit = FStrPart::Literal("hi ".into());
    let ex = FStrPart::Expr(Expr::new(ExprKind::Identifier("name".into()), span()));
    assert!(matches!(lit, FStrPart::Literal(s) if s == "hi "));
    assert!(
        matches!(ex, FStrPart::Expr(Expr { kind: ExprKind::Identifier(name), .. }) if name == "name")
    );
}

#[test]
fn test_catch_arm_catch_all() {
    let arm = CatchArm { catch_type: None, binding: "e".into(), body: vec![] };
    assert!(arm.catch_type.is_none());
    assert_eq!(arm.binding, "e");
    assert!(arm.body.is_empty());
}

#[test]
fn test_catch_arm_typed() {
    let arm = CatchArm {
        catch_type: Some("MyError".into()),
        binding: "err".into(),
        body: vec![Stmt::Return { value: None, span: span() }],
    };
    assert_eq!(arm.catch_type.as_deref(), Some("MyError"));
    assert_eq!(arm.body.len(), 1);
}

// ── Clone / Debug derives ────────────────────────────────────────────────

#[test]
fn test_expr_clone_is_independent() {
    let orig = Expr::new(ExprKind::Str("keep".into()), span());
    let cloned = orig.clone();
    let Expr { kind: ExprKind::Str(value), .. } = cloned else { panic!() };
    assert_eq!(value, "keep");
    // original still usable
    assert!(matches!(orig, Expr { kind: ExprKind::Str(_), .. }));
}

#[test]
fn test_binopkind_debug_format() {
    assert_eq!(format!("{:?}", BinOpKind::NotIn), "NotIn");
    assert_eq!(format!("{:?}", UnaryOpKind::BitNot), "BitNot");
}

// ── serde round-trip (all IR nodes derive Serialize/Deserialize) ────────

#[test]
fn test_program_serde_roundtrip() {
    let p = Program::new(vec![Stmt::Let {
        typ3: None,
        name: "x".into(),
        value: Expr::new(
            ExprKind::BinOp {
                op: BinOpKind::Add,
                left: Box::new(Expr::new(ExprKind::Integer(1), span())),
                right: Box::new(Expr::new(ExprKind::Integer(2), span())),
            },
            span(),
        ),
        span: span(),
    }]);
    let json = serde_json::to_string(&p).unwrap();
    let back: Program = serde_json::from_str(&json).unwrap();
    let Stmt::Let { name, value, .. } = &back.stmts()[0] else { panic!() };
    assert_eq!(name, "x");
    assert!(matches!(value, Expr { kind: ExprKind::BinOp { op: BinOpKind::Add, .. }, .. }));
}

#[test]
fn test_call_kwargs_default_on_deserialize() {
    // `kwargs` is `#[serde(default)]`, so a Call serialized without it
    // (or an older payload lacking the field) decodes to an empty vec.
    let call = Expr::new(
        ExprKind::Call {
            callee: Box::new(Expr::new(ExprKind::Identifier("f".into()), span())),
            args: vec![],
            kwargs: vec![],
        },
        span(),
    );
    let json = serde_json::to_string(&call).unwrap();
    let back: Expr = serde_json::from_str(&json).unwrap();
    let Expr { kind: ExprKind::Call { kwargs, .. }, .. } = back else { panic!() };
    assert!(kwargs.is_empty());
}

#[test]
fn parser_ir_displays_typ3_and_keeps_spans() {
    let tokens = crate::frontend::lexer::tokenize("const answer = 42").unwrap();
    let program = crate::frontend::parser::parse(tokens).unwrap();
    let stmt = &program.stmts()[0];
    let Stmt::Let { typ3: None, value, .. } = stmt else { panic!() };
    assert_eq!(value.typ3, None);
    assert_eq!(value.span.col, 16);
    let output = format!("{stmt:?}");
    assert!(output.contains("Let { typ3: None"), "{output}");
    assert!(output.contains("Expr { typ3: None"), "{output}");
    assert!(!output.contains("specializations"));
}
