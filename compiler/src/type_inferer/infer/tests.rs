//! Tests for whole-program inference: the rules in design/v2-static-values.md,
//! each pinned by a program that should check and one that should not.

use super::*;

/// Purpose: This function runs a source string through the frontend and the checker.
///
/// Inputs:
/// - `src`: a Jade program.
///
/// Outputs: the checker's answer.
fn check(src: &str) -> Result<crate::ir::Ir, JadeError> {
    let tokens = crate::frontend::lexer::tokenize(src).expect("lexes");
    let program = crate::frontend::parser::parse(tokens).expect("parses");
    let mut program =
        crate::type_inferer::resolve::resolve(program).expect("the per-file pass accepts it");
    // A std package written in Jade is loaded the way a build loads it.
    program = crate::ir::Program::new(
        crate::mir::imports::namespace_program(program.into_stmts()).expect("imports"),
    );
    check_members(&program)?;
    crate::type_inferer::resolve::fill_struct_literal_defaults(&mut program)
        .expect("defaults fill");
    infer_program(program)
}

/// Purpose: This function asserts a program checks.
///
/// Inputs:
/// - `src`: a Jade program.
///
/// Outputs: the checker's answer.
fn ok(src: &str) -> crate::ir::Ir {
    match check(src) {
        Ok(t) => t,
        Err(e) => panic!("expected the program to check, got: {e}\n{src}"),
    }
}

/// Purpose: This function asserts a program is rejected with a message
/// containing `want`.
///
/// Inputs:
/// - `src`: a Jade program.
/// - `want`: part of the expected message.
///
/// Outputs: none.
fn rejects(src: &str, want: &str) {
    match check(src) {
        Ok(_) => panic!("expected a type error containing '{want}', but it checked:\n{src}"),
        Err(e) => {
            let m = e.to_string();
            assert!(m.contains(want), "expected '{want}' in the error, got: {m}");
        }
    }
}

/// Purpose: This function finds a global's resolved type.
///
/// Inputs:
/// - `t`: the checker's answer.
/// - `name`: the global.
///
/// Outputs: its type.
fn global(t: &crate::ir::Ir, name: &str) -> Ty {
    t.globals.get(name).cloned().unwrap_or_else(|| panic!("no global {name}"))
}

#[test]
fn literals_and_arithmetic() {
    let t = ok("let a = 1 + 2\nlet b = 1.5 * 2\nlet c = \"x\" + \"y\"\nlet d = 1 < 2\n");
    assert_eq!(global(&t, "a"), Ty::Int);
    assert_eq!(global(&t, "b"), Ty::Float);
    assert_eq!(global(&t, "c"), Ty::Str);
    assert_eq!(global(&t, "d"), Ty::Bool);
}

#[test]
fn a_function_is_checked_once_per_argument_types() {
    let t = ok(
        "fn add(a, b) { return a + b }\nlet i = add(1, 2)\nlet f = add(1.5, 2.0)\nlet s = add(\"a\", \"b\")\n",
    );
    assert_eq!(global(&t, "i"), Ty::Int);
    assert_eq!(global(&t, "f"), Ty::Float);
    assert_eq!(global(&t, "s"), Ty::Str);
    let adds = t.instances.iter().filter(|(k, _, _)| k.func == FnKey::Named("add".into())).count();
    assert_eq!(adds, 3);
}

#[test]
fn a_bad_call_is_reported_at_its_instance() {
    rejects(
        "fn add(a, b) { return a + b }\nlet x = add(1, \"b\")\n",
        "'+' cannot combine int and str",
    );
}

#[test]
fn an_empty_array_learns_its_type_from_a_push() {
    let t = ok("let xs = []\nxs.push(1)\n");
    assert_eq!(global(&t, "xs"), Ty::Array(Box::new(Ty::Int)));
}

#[test]
fn a_push_through_a_function_reaches_the_callers_array() {
    let t = ok("fn fill(a) { a.push(\"x\") }\nlet xs = []\nfill(xs)\n");
    assert_eq!(global(&t, "xs"), Ty::Array(Box::new(Ty::Str)));
}

#[test]
fn an_array_nothing_fills_holds_nil() {
    let t = ok("let xs = []\nprint(xs)\n");
    assert_eq!(global(&t, "xs"), Ty::Array(Box::new(Ty::Nil)));
}

#[test]
fn a_variable_keeps_one_type() {
    rejects("let v = \"text\"\nv = 7\n", "do not mix");
}

#[test]
fn nil_then_a_value_is_optional() {
    let t = ok("let first = nil\nfirst = 5\n");
    assert_eq!(global(&t, "first"), Ty::Opt(Box::new(Ty::Int)));
}

#[test]
fn an_optional_must_be_checked_before_use() {
    rejects("use std::env\nlet p = env.get(\"PORT\")\nprint(p.len())\n", "may be nil");
}

#[test]
fn checking_against_nil_narrows() {
    ok("use std::env\nlet p = env.get(\"PORT\")\nif (p != nil) {\n    print(p.len())\n}\n");
    ok(
        "use std::env\nlet p = env.get(\"PORT\")\nif (p != nil && p.len() > 0) {\n    print(p)\n}\n",
    );
}

#[test]
fn falling_off_the_end_returns_nil() {
    let t = ok("fn maybe(x) {\n    if (x > 0) {\n        return x\n    }\n}\nlet m = maybe(3)\n");
    assert_eq!(global(&t, "m"), Ty::Opt(Box::new(Ty::Int)));
}

#[test]
fn returning_two_kinds_is_an_error() {
    rejects(
        "fn pick(x) {\n    if (x) {\n        return \"s\"\n    }\n    return 1\n}\nprint(pick(true))\n",
        "do not mix",
    );
}

#[test]
fn a_dict_holds_one_kind_of_value() {
    let t = ok("let ages = {\"ana\": 31}\nages[\"bo\"] = 28\nlet a = ages.get(\"x\")\n");
    assert_eq!(global(&t, "ages"), Ty::Map(Box::new(Ty::Int)));
    assert_eq!(global(&t, "a"), Ty::Opt(Box::new(Ty::Int)));
    rejects("let d = {\"name\": \"jade\", \"version\": 1}\n", "use a class");
}

#[test]
fn a_dict_has_no_fields() {
    rejects("let d = {\"code\": 0}\nprint(d.code)\n", "a dict has no fields");
}

#[test]
fn mixed_arrays_are_an_error() {
    rejects("let m = [1, \"a\"]\n", "do not mix");
}

#[test]
fn structs_join_to_their_common_parent() {
    let src = "class Frame {}\nclass Token(Frame) {\n    pub text\n}\nclass Done(Frame) {\n    pub reason\n}\n\
               let frames = [Token { text: \"hi\" }, Done { reason: \"stop\" }]\n";
    let t = ok(src);
    assert_eq!(global(&t, "frames"), Ty::Array(Box::new(Ty::Struct("Frame".into()))));
    rejects(
        "class A {\n    pub x\n}\nclass B {\n    pub y\n}\nlet m = [A { x: 1 }, B { y: 2 }]\n",
        "shared parent",
    );
}

#[test]
fn a_method_dispatches_on_the_actual_struct() {
    let src = "class Animal {\n    pub name\n}\n\
               class Dog(Animal) {\n    pub fn speak() { return \"woof\" }\n}\n\
               class Cat(Animal) {\n    pub fn speak() { return \"meow\" }\n}\n\
               let pets = [Dog { name: \"rex\" }, Cat { name: \"tom\" }]\n\
               for p in pets {\n    print(p.speak())\n}\n";
    ok(src);
}

#[test]
fn a_struct_field_is_typed_by_every_literal() {
    rejects("class P {\n    pub let x = 0\n}\nlet p = P { x: \"s\" }\n", "do not mix");
}

#[test]
fn recursion_settles() {
    let t = ok(
        "fn fact(n) {\n    if (n <= 1) {\n        return 1\n    }\n    return n * fact(n - 1)\n}\nlet f = fact(5)\n",
    );
    assert_eq!(global(&t, "f"), Ty::Int);
}

#[test]
fn recursion_that_changes_its_own_types_is_refused() {
    rejects("fn f(x) {\n    return f([x])\n}\nprint(f(1))\n", "different type each time");
}

#[test]
fn a_function_passed_as_a_value_takes_its_types_from_the_call() {
    let t =
        ok("fn apply(f, x) { return f(x) }\nfn square(x) { x * x }\nlet sq = apply(square, 6)\n");
    assert_eq!(global(&t, "sq"), Ty::Int);
}

#[test]
fn map_and_filter_are_typed() {
    let t = ok(
        "fn double(x) { x * 2 }\nfn big(x) { x > 1 }\nlet xs = [1, 2, 3]\nlet ys = xs.map(double)\nlet zs = xs.filter(big)\nlet ss = xs.map(toString)\n",
    );
    assert_eq!(global(&t, "ys"), Ty::Array(Box::new(Ty::Int)));
    assert_eq!(global(&t, "zs"), Ty::Array(Box::new(Ty::Int)));
    assert_eq!(global(&t, "ss"), Ty::Array(Box::new(Ty::Str)));
}

#[test]
fn different_functions_in_one_array_share_a_function_type() {
    let t = ok("fn double(x) { return x * 2 }\nfn square(x) { return x * x }\n\
                let fs = [double, square]\nfor g in fs {\n    print(g(3))\n}\n");
    match global(&t, "fs") {
        Ty::Array(inner) => assert!(matches!(*inner, Ty::Fn(_)), "got {inner}"),
        other => panic!("expected an array, got {other}"),
    }
}

#[test]
fn raise_takes_a_struct_or_a_string() {
    ok(
        "class Oops {\n    pub code\n}\ntry {\n    raise Oops { code: 1 }\n} catch Oops e {\n    print(e.code)\n} catch e {\n    print(e.message)\n}\n",
    );
    rejects("raise 5\n", "cannot raise int");
}

#[test]
fn a_catch_all_only_has_a_message() {
    rejects("try {\n    raise \"x\"\n} catch e {\n    print(e.code)\n}\n", "only has 'message'");
}

#[test]
fn async_functions_give_futures() {
    let t = ok(
        "async fn work(x) { return x + 1 }\nlet f = work(1)\nlet r = await f\nlet all = join(work(1), work(2))\n",
    );
    assert_eq!(global(&t, "f"), Ty::Future(Box::new(Ty::Int)));
    assert_eq!(global(&t, "r"), Ty::Int);
    assert_eq!(global(&t, "all"), Ty::Array(Box::new(Ty::Int)));
}

#[test]
fn generators_give_streams() {
    let t = ok("pipe fn nums() {\n    yield 1\n    yield 2\n}\nlet s = nums()\n");
    assert_eq!(global(&t, "s"), Ty::Stream(Box::new(Ty::Int)));
    rejects("pipe fn mixed() {\n    yield 1\n    yield \"two\"\n}\nprint(mixed())\n", "do not mix");
}

#[test]
fn std_results_are_structs_that_read_both_ways() {
    ok("use std::sh\nlet r = sh.output(\"true\")\nprint(r.code)\nprint(r[\"stdout\"])\n");
    // The class is the package's own: a program's class of the same name is
    // another class.
    ok(
        "use std::http\nclass HttpResponse {\n    pub n\n}\nlet mine = HttpResponse { n: 1 }\nprint(mine.n)\n",
    );
}

/// An array parameter joined with three callers' arrays of the same type used
/// to be rewritten to each caller's element slot in turn, every pass, so the
/// types never settled; `random.choice` and `random.shuffle` are such
/// functions since 2.0.8.
#[test]
fn a_function_called_with_three_arrays_of_one_type_settles() {
    ok(
        "fn first(a) {\n    return a[0]\n}\nlet x = first([1])\nlet y = first([2])\nlet z = first([3])\n",
    );
    ok("fn swap(a) {\n    let held = a[0]\n    a[0] = a[1]\n    a[1] = held\n}\n\
        let p = [1, 2]\nswap(p)\nlet q = [3, 4]\nswap(q)\nlet r = [5, 6]\nswap(r)\n");
    ok(
        "use std::random\nprint(random.choice([1]))\nprint(random.choice([2]))\nprint(random.choice([3]))\n",
    );
}

/// A char joins a string, so a loop variable not known yet when it is added
/// to a string is not made a string: the string it comes from, which a
/// function returns, settles it as a char.
#[test]
fn a_char_from_a_returned_string_joins_a_string() {
    let t = ok(
        "fn word() {\n    return \"ab\".upper()\n}\nlet out = \"\"\nfor c in word() {\n    out = out + c\n}\n",
    );
    assert_eq!(global(&t, "out"), Ty::Str);
    ok("use std::sh\nlet out = \"\"\nfor c in sh.exec(\"echo hi\") {\n    out = c + out\n}\n");
    rejects(
        "fn same(x) {\n    return x\n}\nlet s = \"a\" + same(1)\n",
        "cannot combine str and int",
    );
}

/// The value type of the dict `toDict` returns comes from how the program uses
/// it, and is str when nothing settles it: part 2 of `design/v2-simplify.md`.
#[test]
fn to_dict_values_are_strings_unless_use_settles_them() {
    let map = |t: Ty| Ty::Map(Box::new(t));
    // Nothing uses the values, and a converter accepts a str, so neither
    // settles them.
    let t = ok("let d = toDict(\"{}\")\nprint(d[\"a\"])\nlet n = toInt(d[\"a\"])\n");
    assert_eq!(global(&t, "d"), map(Ty::Str));
    assert_eq!(global(&t, "n"), Ty::Int);
    // Arithmetic settles them as ints, and a float literal as floats.
    let t = ok("let d = toDict(\"{}\")\nlet n = d[\"a\"] + 1\n");
    assert_eq!(global(&t, "d"), map(Ty::Int));
    let t = ok("let d = toDict(\"{}\")\nlet x = d[\"a\"] * 2.5\n");
    assert_eq!(global(&t, "d"), map(Ty::Float));
    // Indexing by a str makes a value a dict whose own values follow the rule,
    // and indexing by an int makes it an array.
    let t = ok("let d = toDict(\"{}\")\nlet n = d[\"a\"][\"x\"] + 1\nprint(d[\"b\"])\n");
    assert_eq!(global(&t, "d"), map(map(Ty::Int)));
    let t = ok("let d = toDict(\"{}\")\nprint(d[\"tags\"][0])\n");
    assert_eq!(global(&t, "d"), map(Ty::Array(Box::new(Ty::Str))));
    // A dict method makes a value a dict; `len`, which strings share, does not.
    let t = ok("let d = toDict(\"{}\")\nprint(d[\"a\"].keys())\nprint(len(d[\"b\"]))\n");
    assert_eq!(global(&t, "d"), map(map(Ty::Str)));
    // Comparing with a bool settles them as bools.
    let t = ok("let d = toDict(\"{}\")\nif (d[\"on\"] == true) {\n    print(1)\n}\n");
    assert_eq!(global(&t, "d"), map(Ty::Bool));
    // Passed as a value, toDict reads a dict of strings.
    let t = ok("let ds = [\"{}\"].map(toDict)\n");
    assert_eq!(global(&t, "ds"), Ty::Array(Box::new(map(Ty::Str))));
}

#[test]
fn to_dict_takes_text_and_readable_values() {
    rejects("let d = toDict(5)\n", "toDict() reads JSON text, so it takes a str, got int");
    rejects("let d = toDict(\"{}\", 1)\n", "toDict() takes 1 argument, got 2");
    rejects(
        "let d = toDict(\"{}\")\nd[\"a\"] = nil\n",
        "toDict reads each value as a str, int, float, bool, dict or array",
    );
}

#[test]
fn type_functions_check_and_converters_convert() {
    let t = ok("let a = int(5)\nlet b = float(5)\nlet c = toInt(\"42\")\nlet d = toString(7)\n\
                @float\nlet e = 2\n@toInt\nlet f = \"9\"\n");
    assert_eq!(global(&t, "a"), Ty::Int);
    assert_eq!(global(&t, "b"), Ty::Float);
    assert_eq!(global(&t, "c"), Ty::Int);
    assert_eq!(global(&t, "d"), Ty::Str);
    assert_eq!(global(&t, "e"), Ty::Float);
    assert_eq!(global(&t, "f"), Ty::Int);
    rejects("let n = int(\"42\")\n", "int() needs an int, got str; convert one with toInt()");
    rejects("@int\nlet n = 4.5\n", "int() needs an int, got float");
    rejects("let s = str(7)\n", "convert one with toString()");
    rejects("let b = bool(1)\n", "convert one with toBool()");
    rejects("let c = char(\"j\")\n", "convert one with toChar()");
    rejects("let x = float(\"1.5\")\n", "float() needs a float or an int, got str");
    rejects(
        "class Rate {\n    pub @int let count = \"3\"\n}\nprint(Rate {}.count)\n",
        "int() needs an int, got str",
    );
}

#[test]
fn sized_numbers_follow_the_assembly_rules() {
    use super::SizedNum;
    let t = ok("@byte\nlet b = 200\nlet c = b + 1\n@short\nlet s = -5\nlet n = toInt(s)\n\
                @float32\nlet f = 1.5\n@long\nlet l = 3\n@double\nlet d = 2\nlet xs = [b, 1]\n\
                let big = b > 7\n");
    assert_eq!(global(&t, "b"), Ty::Sized(SizedNum::Byte));
    assert_eq!(global(&t, "c"), Ty::Sized(SizedNum::Byte));
    assert_eq!(global(&t, "s"), Ty::Sized(SizedNum::Short));
    assert_eq!(global(&t, "n"), Ty::Int);
    assert_eq!(global(&t, "f"), Ty::Sized(SizedNum::Float32));
    assert_eq!(global(&t, "l"), Ty::Int);
    assert_eq!(global(&t, "d"), Ty::Float);
    assert_eq!(global(&t, "xs"), Ty::Array(Box::new(Ty::Sized(SizedNum::Byte))));
    assert_eq!(global(&t, "big"), Ty::Bool);
    // A literal that meets a byte later, through a return, takes its type.
    ok(
        "fn pick(c, x) {\n    if (c) {\n        return 0\n    }\n    return x\n}\nprint(pick(true, byte(3)))\n",
    );
    rejects(
        "@short\nlet s = 1\nlet n = 2\nprint(s + n)\n",
        "these are a short and an int; convert one side with toInt() or toShort()",
    );
    rejects("@byte\nlet c = 300\n", "300 does not fit a byte, which holds 0 to 255");
    rejects("@byte\nlet c = -1\n", "-1 does not fit a byte");
    rejects("@int32\nlet c = 1.5\n", "an int32 holds whole numbers");
    rejects(
        "let n = 5\n@uint32\nlet y = n\n",
        "uint32() needs a uint32, got int; convert one with toUint32()",
    );
    rejects("@byte\nlet b = 3\nprint(-b)\n", "cannot negate a byte, which is unsigned");
    rejects("@float32\nlet f = 1.5\nprint(f & f)\n", "'&' works on integers");
    rejects("@byte\nlet b = 3\nprint(1 << b)\n", "a shift amount is an int, and this is a byte");
    rejects(
        "@float32\nlet f = 1.5\nlet x = f + 2.5\nlet y = x + toFloat(1)\n",
        "float32 and a float",
    );
}

#[test]
fn the_v1_soundness_holes_are_closed() {
    // An assignment in one branch.
    rejects("let x = \"s\"\nif (true) {\n    x = 1\n}\nprint(x)\n", "do not mix");
    // A push of another kind.
    rejects("let a = [1]\na.push(\"s\")\n", "do not mix");
}

#[test]
fn an_array_cannot_contain_itself() {
    rejects("let a = []\na.push(a)\n", "cannot contain itself");
}

#[test]
fn an_early_exit_on_nil_narrows_the_rest_of_the_block() {
    ok(
        "use std::env\nfn port() {\n    let p = env.get(\"PORT\")\n    if (p == nil) {\n        return \"none\"\n    }\n    return p\n}\nprint(port())\n",
    );
}

#[test]
fn a_trailing_expression_is_the_return_value() {
    let t = ok("fn double(x) {\n    x * 2\n}\nlet d = double(5) + 1\n");
    assert_eq!(global(&t, "d"), Ty::Int);
}

#[test]
fn a_method_used_without_a_call_is_refused() {
    rejects(
        "class C {\n    pub n\n\n    pub fn get() { return self.n }\n}\nlet c = C { n: 1 }\nlet g = c.get\n",
        "a method is called, not passed",
    );
    rejects("let s = \"a\"\nlet u = s.upper\n", "a method is called, not passed");
}

// ── classes: visibility, constructors, outside definitions ───────────────────

#[test]
fn a_private_field_is_refused_outside_its_class() {
    rejects(
        "class A {\n    pub n\n    let secret = 1\n}\nconst a = A { n: 1 }\nfn main() { print(a.secret) }\n",
        "field 'secret' is private to A",
    );
    rejects(
        "class A {\n    pub n\n    let secret = 1\n}\nconst a = A { n: 1 }\nfn main() { a.secret = 2 }\n",
        "field 'secret' is private to A",
    );
}

#[test]
fn a_private_method_is_refused_outside_its_class() {
    rejects(
        "class A {\n    pub n\n    fn hidden() { return 1 }\n}\nconst a = A { n: 1 }\nfn main() { print(a.hidden()) }\n",
        "method 'hidden' is private to A",
    );
}

#[test]
fn a_child_sees_its_parents_private_members() {
    ok("class A {\n    let secret = 1\n    fn hidden() { return self.secret }\n}\n\
        class B(A) {\n    pub fn peek() { return self.secret + self.hidden() }\n}\n\
        const b = B {}\nconst result = b.peek()\n");
}

#[test]
fn a_literal_outside_the_class_sets_only_public_fields() {
    rejects(
        "class A {\n    pub n\n    let secret = 1\n}\nconst a = A { n: 1, secret: 2 }\n",
        "field 'secret' is private to A, so a literal outside the class cannot set it",
    );
    rejects(
        "class A {\n    pub n\n    secret\n}\nconst a = A { n: 1 }\n",
        "A's private field 'secret' has no default",
    );
}

#[test]
fn a_constructor_builds_private_state_from_inside() {
    let t = ok(
        "class A {\n    pub n\n    secret\n    pub fn new(n)\n    pub fn read() { return self.secret }\n}\n\
                fn A::new(n) { return A { n: n, secret: n * 2 } }\n\
                const a = A::new(3)\nconst r = a.read()\n",
    );
    assert_eq!(global(&t, "r"), Ty::Int);
}

#[test]
fn an_outside_definition_needs_a_declaration() {
    rejects("class A {\n    pub n\n}\nfn A::area() { return self.n }\n", "does not declare");
    ok(
        "class A {\n    pub n\n    pub fn area()\n}\nfn A::area() { return self.n }\nprint(A { n: 2 }.area())\n",
    );
}

#[test]
fn a_declared_method_is_refused_only_where_it_is_called() {
    ok("class A {\n    pub n\n    pub fn area()\n}\nprint(A { n: 2 }.n)\n");
    rejects(
        "class A {\n    pub n\n    pub fn area()\n}\nprint(A { n: 2 }.area())\n",
        "declares `fn area` but nothing defines it",
    );
}

#[test]
fn a_method_defined_twice_is_refused() {
    rejects(
        "class A {\n    pub n\n    pub fn area() { return 1 }\n}\nfn A::area() { return 2 }\n",
        "does not declare",
    );
    rejects(
        "class A {\n    pub n\n    pub fn area()\n}\nfn A::area() { return 1 }\nfn A::area() { return 2 }\n",
        "defined more than once",
    );
}

/// Purpose: This function asserts a program is refused by any stage before
/// code generation, with a message containing `want`.
///
/// Inputs:
/// - `src`: a Jade program.
/// - `want`: part of the expected message.
///
/// Outputs: none.
fn refused(src: &str, want: &str) {
    let tokens = crate::frontend::lexer::tokenize(src).expect("lexes");
    let program = match crate::frontend::parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            let m = e.to_string();
            assert!(m.contains(want), "expected '{want}', got: {m}");
            return;
        }
    };
    let result = crate::type_inferer::resolve::resolve(program).and_then(|mut program| {
        check_members(&program)?;
        crate::type_inferer::resolve::fill_struct_literal_defaults(&mut program)?;
        infer_program(program).map(|_| ())
    });
    match result {
        Ok(()) => panic!("expected an error containing '{want}', but it compiled:\n{src}"),
        Err(e) => {
            let m = e.to_string();
            assert!(m.contains(want), "expected '{want}', got: {m}");
        }
    }
}

const ANIMALS: &str = "class Animal {\n    pub name\n    pub fn speak() { return \"...\" }\n}\n\
                       class Dog(Animal) {\n    pub breed\n    pub fn speak() { return Animal::speak() + \"woof\" }\n}\n\
                       class Cat(Animal) {\n    pub fn speak() { return \"meow\" }\n}\n";

#[test]
fn a_class_decorator_declares_a_parent_class() {
    let t = ok(&format!("{ANIMALS}@Animal\nconst pet = Dog {{ name: \"rex\", breed: \"x\" }}\n"));
    assert_eq!(global(&t, "pet"), Ty::Struct("Animal".into()));
    refused(
        &format!("{ANIMALS}@Cat\nconst pet = Dog {{ name: \"rex\", breed: \"x\" }}\n"),
        "views a value as a Cat",
    );
}

#[test]
fn a_type_decorator_types_a_field() {
    let t = ok("class K {\n    pub @int capacity\n}\nconst c = K { capacity: 2 }.capacity\n");
    assert_eq!(global(&t, "c"), Ty::Int);
    refused(
        "class K {\n    pub @int capacity\n}\nconst c = K { capacity: \"two\" }\n",
        "do not mix",
    );
    refused(
        "class K {\n    pub @cached capacity\n}\nconst c = K { capacity: 2 }\n",
        "is not a field type",
    );
    refused("class K {\n    @int fn size() { return 1 }\n}\n", "a method takes only pub");
}

#[test]
fn a_diamond_inherits_its_shared_ancestor_once() {
    let t = ok(
        "class N {\n    pub name\n}\nclass P(N) {\n    pub owner\n}\nclass W(N) {\n    pub job\n}\n\
                class S(P, W) { }\nlet d = S { name: \"rex\", owner: \"a\", job: \"g\" }\nlet n = d.name\n",
    );
    assert_eq!(global(&t, "n"), Ty::Str);
}

#[test]
fn two_parents_methods_need_the_class_to_settle_them() {
    let parents = "class P {\n    pub fn kind() { return \"p\" }\n}\nclass W {\n    pub fn kind() { return \"w\" }\n}\n";
    refused(
        &format!("{parents}class S(P, W) {{ }}\nprint(S {{}}.kind())\n"),
        "define `kind` in the class itself",
    );
    ok(&format!(
        "{parents}class S(P, W) {{\n    pub fn kind() {{ return P::kind() + W::kind() }}\n}}\nprint(S {{}}.kind())\n"
    ));
}

#[test]
fn a_parent_call_runs_the_parents_version() {
    let t = ok(&format!("{ANIMALS}let s = Dog {{ name: \"rex\", breed: \"x\" }}.speak()\n"));
    assert_eq!(global(&t, "s"), Ty::Str);
    refused(&format!("{ANIMALS}print(Animal::speak())\n"), "works only inside a method");
}

#[test]
fn is_narrows_to_the_class_it_tests() {
    ok(&format!(
        "{ANIMALS}let xs = [Dog {{ name: \"r\", breed: \"x\" }}, Cat {{ name: \"t\" }}]\n\
         for x in xs {{\n    if (x is Dog) {{\n        print(x.breed)\n    }}\n}}\n"
    ));
    refused(
        &format!("{ANIMALS}let d = Dog {{ name: \"r\", breed: \"x\" }}\nprint(d is Cat)\n"),
        "can never be a Cat",
    );
}

#[test]
fn a_destructor_chain_is_recorded_for_each_class_and_never_called() {
    let src = "class R {\n    pub name\n    fn drop() { print(self.name) }\n}\nclass L(R) {\n    fn drop() { print(\"l\") }\n}\n\
               let a = R { name: \"a\" }\nlet b = L { name: \"b\" }\n";
    let t = ok(src);
    let chain: Vec<String> = t.drops["L"].iter().map(|k| format!("{:?}", k.func)).collect();
    assert_eq!(
        chain,
        vec!["Method(\"L\", \"drop\")".to_string(), "Method(\"R\", \"drop\")".to_string()]
    );
    refused(
        "class R {\n    pub name\n    fn drop() { print(1) }\n}\nR { name: \"a\" }.drop()\n",
        "cannot be called",
    );
    refused("class R {\n    pub name\n    fn drop(why) { print(why) }\n}\n", "takes no arguments");
}

#[test]
fn a_comparison_with_a_string_waits_for_the_call_that_settles_its_side() {
    // `first` is checked after the top level reads `c == "a"`, and returns a
    // char, which compares with a string.
    ok(
        "fn first(text) {\n    for c in text {\n        return c\n    }\n    raise \"empty\"\n}\nlet c = first(\"x\")\nprint(c == \"a\")\n",
    );
    // A side nothing else settles still becomes the other side's type.
    ok("let xs = []\nprint(len(xs) == 0)\nfn g(v) {\n    return v == \"q\"\n}\nprint(g(\"q\"))\n");
}

#[test]
fn declaration_types() {
    crate::cli::check::check_detached(include_str!(
        "../../../../examples/classes/declarations.jde"
    ))
    .unwrap();
    rejects("fn take(x: int) { x }\nfn main() { take(false) }", "expects int");
    rejects("class A { pub fn f(x: bool) -> bool { x } }\nfn main() { A {}.f(2) }", "expects bool");
    rejects("async fn f() -> int { return true }", "expects int");
    rejects("fn unused(x: int) -> bool { return x }", "expects bool");
    rejects("fn unused() -> int {}", "expects int");
    ok("const n: int = 2\nfn add(x: int, y: int = 1) -> int { x + y }\nconst sum: int = add(n)");
    ok(
        "class Box { pub value: int\npub let extra: int = 1\npub fn add(x: int) -> int { return self.value + x } }\nconst b: Box = Box { value: 4 }\nconst total: int = b.add(3)",
    );
    ok("fn identity(x) { x }\nconst a: int = identity(1)\nconst b: str = identity(\"a\")");
    rejects("const n: int = true", "type mismatch");
    rejects("const n: int = nil", "expects int");
    rejects("fn f(x: int) { x }\nconst n = f(true)", "expects int");
    rejects("fn f() -> str { 1 }\nconst n = f()", "expects str");
    rejects("fn f(x: bool = 1) { x }", "expects bool");
    rejects("fn f(x: Missing) { x }", "unknown type");
    rejects("class C { let x: int = false }", "expects int");
    rejects("class C { pub x: int }\nconst c = C { x: true }", "type mismatch");
}

#[test]
fn typed_ir_keeps_each_specialization_after_a_clone() {
    let program =
        ok("fn identity(x) { return x }\nconst a = identity(1)\nconst b = identity(\"b\")");
    let copy = program.clone();
    drop(program);
    let Stmt::FnDef { body, .. } = &copy.stmts()[0] else { panic!() };
    let Stmt::Return { value: Some(expr), .. } = &body[0] else { panic!() };
    assert_eq!(expr.typ3, None);
    for ty in [Ty::Int, Ty::Str] {
        let key = InstKey { func: FnKey::Named("identity".into()), args: vec![ty.clone()] };
        assert_eq!(copy.type_of(&key, expr), Some(&ty));
    }
    let main = InstKey { func: FnKey::Main, args: vec![] };
    let Stmt::Let { value, .. } = &copy.stmts()[1] else { panic!() };
    assert!(matches!(copy.target(&main, value), Some(Target::Instance(_))));
    crate::mir::lower_program(&copy).unwrap();
}

#[test]
fn typed_ir_indexes_cached_and_duplicated_expressions() {
    let source = "const a = 1\nconst b = 2";
    let tokens = crate::frontend::lexer::tokenize(source).unwrap();
    let parsed: Ir = crate::frontend::parser::parse(tokens).unwrap();
    let bytes = bincode::serialize(&parsed).unwrap();
    let mut cached: Ir = bincode::deserialize(&bytes).unwrap();
    let Stmt::Let { value, .. } = &cached.stmts()[0] else { panic!() };
    let first = value.clone();
    let Stmt::Let { value, .. } = &mut cached.stmts_mut()[1] else { panic!() };
    *value = first;
    let program: Ir = infer_program(cached).unwrap();
    let [Stmt::Let { value: a, .. }, Stmt::Let { value: b, .. }] = program.stmts() else {
        panic!()
    };
    assert_ne!(a.id, b.id);
    assert!(program.instance_types.is_empty());
    let main = InstKey { func: FnKey::Main, args: vec![] };
    assert_eq!(program.type_of(&main, a), Some(&Ty::Int));
    assert_eq!(program.type_of(&main, b), Some(&Ty::Int));
}

#[test]
fn typed_ir_separates_loop_and_collection_slots() {
    let program = ok(
        "fn sum() {\nlet result = 0\nfor x in [1, 2] { result = result + x }\nreturn result\n}\nconst n = sum()",
    );
    assert_eq!(program.globals["n"], Ty::Int);
    crate::mir::lower_program(&program).unwrap();
}

#[test]
fn direct_ir_fills_only_missing_types() {
    let source = "pub fn add(a: int, b) -> int { return a + b }\nconst answer = add(40, 2)";
    let tokens = crate::frontend::lexer::tokenize(source).unwrap();
    let parsed = crate::frontend::parser::parse(tokens).unwrap();
    let Stmt::FnDef { signature, body, .. } = parsed.functions().next().unwrap() else { panic!() };
    assert!(signature.public);
    assert_eq!(signature.params, [Some(Ty::Int), None]);
    assert_eq!(signature.result, Some(Ty::Int));
    let Stmt::Return { value: Some(sum), .. } = &body[0] else { panic!() };
    assert_eq!(sum.typ3, None);
    assert!(matches!(parsed.constants().next(), Some(Stmt::Let { typ3: None, .. })));
    assert!(crate::mir::lower_program(&parsed).is_err());

    let resolved = crate::type_inferer::resolve::resolve(parsed).unwrap();
    let inferred = infer_program(resolved).unwrap();
    let Stmt::FnDef { signature, body, .. } = inferred.functions().next().unwrap() else {
        panic!()
    };
    assert_eq!(signature.params, [Some(Ty::Int), Some(Ty::Int)]);
    assert_eq!(signature.result, Some(Ty::Int));
    let Stmt::Return { value: Some(sum), .. } = &body[0] else { panic!() };
    assert_eq!(sum.typ3, Some(Ty::Int));
    let ExprKind::BinOp { left, right, .. } = &sum.kind else { panic!() };
    assert_eq!(left.typ3, Some(Ty::Int));
    assert_eq!(right.typ3, Some(Ty::Int));
    let Stmt::Let { typ3: ty, value, .. } = inferred.constants().next().unwrap() else { panic!() };
    assert_eq!(ty, &Some(Ty::Int));
    assert_eq!(value.typ3, Some(Ty::Int));
    crate::mir::lower_program(&inferred).unwrap();
}

#[test]
fn direct_ir_keeps_qualified_types_until_import_resolution() {
    let source = "use geometry\nclass Line { start: geometry::Point }\nfn origin() -> geometry.Point { return geometry.Point {} }";
    let tokens = crate::frontend::lexer::tokenize(source).unwrap();
    let parsed = crate::frontend::parser::parse(tokens).unwrap();
    assert_eq!(parsed.imports().count(), 1);
    let Stmt::StructDef { members, .. } = parsed.classes().next().unwrap() else { panic!() };
    let point = Ty::Struct("geometry.Point".into());
    assert_eq!(members.field_types, [("start".into(), point.clone())]);
    let Stmt::FnDef { signature, .. } = parsed.functions().next().unwrap() else { panic!() };
    assert_eq!(signature.result, Some(point));
}

#[test]
fn direct_ir_infers_fields_and_method_results() {
    let program = ok(
        "class Box { pub let value = 5\npub fn read() { return self.value } }\nconst box = Box {}\nconst n = box.read()",
    );
    let Stmt::StructDef { members, .. } = program.classes().next().unwrap() else { panic!() };
    assert_eq!(members.field_types, [("value".into(), Ty::Int)]);
    let Stmt::ExtendBlock { methods, .. } = &program.stmts()[1] else { panic!() };
    let Stmt::FnDef { signature, .. } = &methods[0] else { panic!() };
    assert_eq!(signature.params, [Some(Ty::Struct("Box".into()))]);
    assert_eq!(signature.result, Some(Ty::Int));
    crate::mir::lower_program(&program).unwrap();
}

#[test]
fn direct_ir_keeps_widened_local_separate_from_its_initializer() {
    let program = ok(
        "fn maybe(flag: bool) {\nlet x = nil\nif (flag) { x = 2 }\nreturn x\n}\nconst answer = maybe(true)",
    );
    let Stmt::FnDef { body, .. } = program.functions().next().unwrap() else { panic!() };
    let Stmt::Let { typ3: ty, value, .. } = &body[0] else { panic!() };
    assert_eq!(ty, &Some(Ty::opt(Ty::Int)));
    assert_eq!(value.typ3, Some(Ty::Nil));
    crate::mir::lower_program(&program).unwrap();
}

#[test]
fn decorator_function_chain_infers_and_lowers() {
    let program = ok("decorator fn evaluate(f, x = 1) { return f(x) }
decorator fn add(n, a = 2, b = 3) { return n + a + b }
@add(b = 5)
@evaluate(x = 4)
pub fn inc(n) { return n + 1 }
const result = inc + 1");
    let Stmt::Let { value, .. } = &program.stmts()[2] else { panic!() };
    let crate::ir::ExprKind::Decorator { target, .. } = &value.kind else { panic!() };
    assert_eq!(value.typ3, Some(Ty::Int));
    assert_eq!(target.typ3, Some(Ty::Int));
    let crate::ir::ExprKind::Decorator { target: function, .. } = &target.kind else { panic!() };
    assert!(matches!(function.typ3, Some(Ty::Func(_))));
    let Stmt::FnDef { signature, .. } = program.stmts()[2].definition() else { panic!() };
    assert_eq!(signature.result, Some(Ty::Int));
    assert_ne!(target.id, value.id);
    crate::mir::lower_program(&program).unwrap();
}

#[test]
fn decorator_can_return_original_function() {
    let program = ok("decorator fn identity(f) { return f }
@identity
fn inc(n) { return n + 1 }
const result = inc(1)");
    crate::mir::lower_program(&program).unwrap();
}

#[test]
fn decorator_rejects_plain_function() {
    rejects(
        "fn identity(f) { return f }
@identity
fn inc(n) { return n + 1 }",
        "needs a decorator fn",
    );
}
