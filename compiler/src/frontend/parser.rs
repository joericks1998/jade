use super::{
    error::{JadeError, Result, Span},
    lexer::{RawFStrPart, Token, TokenKind, token_kind_desc},
};
use crate::ir::{
    BinOpKind, CatchArm, ClassMembers, DecoratorList as Decorators, DerefStyle, Expr, ExprKind,
    FStrPart, FnKind, Ir, Signature, Stmt, StructFieldDef, Ty, UnaryOpKind,
};

fn integer_magnitude(literal: &str) -> Option<u64> {
    let hex = literal.strip_prefix("0x").or_else(|| literal.strip_prefix("0X"));
    if let Some(hex) = hex { u64::from_str_radix(hex, 16).ok() } else { literal.parse().ok() }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// Depth of nested `fn` definitions. Used to detect and reject nested fns.
    fn_depth: usize,
    /// The kind a `decorator` or `pipe` in front of the `fn` being parsed
    /// asked for, taken by the definition.
    fn_kind: FnKind,
    /// How many loops enclose the statement being parsed, so `break` and
    /// `continue` can be refused where there is nothing to leave. Reset — not
    /// merely saved — across a function boundary: a loop outside a `fn` is not
    /// a loop the body can break out of.
    loop_depth: usize,
    /// When false, a bare identifier followed by `{` is NOT parsed as a struct
    /// literal. Set to false while parsing a `for` loop's iterable so that
    /// `for x in items { … }` does not try to read `items {…}` as a struct.
    /// An `if` or `while` condition sits in parentheses since 2.0.10, so it
    /// needs no such rule and turns it back on inside them.
    struct_literal_allowed: bool,
}

/// Parse directly into untyped IR.
pub fn parse(tokens: Vec<Token>) -> Result<Ir> {
    if tokens.is_empty() {
        return Err(JadeError::UnexpectedEof { span: Span { line: 1, col: 1 } });
    }
    let mut parser = Parser {
        tokens,
        pos: 0,
        fn_depth: 0,
        fn_kind: FnKind::Plain,
        loop_depth: 0,
        struct_literal_allowed: true,
    };
    parser.parse_program()
}

impl Parser {
    /// Returns a reference to the token `offset` positions ahead without advancing.
    fn peek_at(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    /// Consume the current token if it is an identifier and return its name;
    /// otherwise return an `UnexpectedToken` error.
    fn expect_ident(&mut self, context: &str) -> Result<String> {
        let token = self.peek().clone();
        match &token.kind {
            TokenKind::Identifier(name) => {
                let name = name.clone();
                self.advance();
                Ok(name)
            }
            _ => Err(JadeError::UnexpectedToken {
                expected: context.to_string(),
                got: token_kind_desc(&token.kind),
                span: token.span,
            }),
        }
    }

    /// Returns a reference to the current token without advancing.
    // Safety: `parse()` rejects empty token streams. `advance()` is clamped at
    // the Eof sentinel, so `self.pos` is always a valid index. The fallback to
    // the last token is an extra safety net — it returns Eof rather than panicking.
    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| &self.tokens[self.tokens.len() - 1])
    }

    /// Look `offset` tokens ahead without advancing. Clamped to the last token.
    fn peek_ahead(&self, offset: usize) -> &Token {
        let idx = (self.pos + offset).min(self.tokens.len() - 1);
        &self.tokens[idx]
    }

    /// Returns the current token and advances the cursor.
    /// Clamped at the `Eof` sentinel: once `pos` reaches the last token
    /// (`Eof`), further calls return `Eof` without advancing past it.
    fn advance(&mut self) -> &Token {
        let token = &self.tokens[self.pos];
        // Clamped at Eof sentinel: pos never exceeds tokens.len()-1
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        token
    }

    /// Consume a semicolon if the next token is one; otherwise accept an implicit
    /// semicolon when the next token is `}` (end of block) or `Eof`.
    /// This lets single-line function bodies work: `fn f(x) { return x * 2 }`.
    fn consume_semicolon(&mut self) -> Result<()> {
        match self.peek().kind {
            TokenKind::Semicolon => {
                self.advance();
                Ok(())
            }
            TokenKind::RBrace | TokenKind::Eof => Ok(()),
            _ => {
                let token = self.peek().clone();
                Err(JadeError::UnexpectedToken {
                    expected: "end of statement".to_string(),
                    got: token_kind_desc(&token.kind),
                    span: token.span,
                })
            }
        }
    }

    /// If the current token's *variant* matches `kind`, advance and return a clone.
    /// Note: only the discriminant is compared — the payload (e.g. the integer value
    /// inside `Integer(n)`) is ignored. This is intentional: callers always pass a
    /// representative value like `&TokenKind::Semicolon` where only the variant matters.
    /// Otherwise return an error.
    fn expect(&mut self, kind: &TokenKind) -> Result<Token> {
        let token = self.peek().clone();
        if std::mem::discriminant(&token.kind) == std::mem::discriminant(kind) {
            self.advance();
            Ok(token)
        } else {
            Err(JadeError::UnexpectedToken {
                expected: token_kind_desc(kind),
                got: token_kind_desc(&token.kind),
                span: token.span,
            })
        }
    }

    /// Parse file-scope declarations until Eof; executable statements belong
    /// inside a function, and file-scope bindings use `const`.
    /// Semicolons between top-level statements are skipped; they can appear
    /// after any closing `}` now that `RBrace` is a line-terminator.
    fn parse_program(&mut self) -> Result<Ir> {
        let mut ir = Ir::default();
        let stmts = ir.stmts_mut();
        while self.peek().kind != TokenKind::Eof {
            while self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
            if self.peek().kind == TokenKind::Eof {
                break;
            }
            // A class becomes several statements, so it is parsed here rather
            // than by `parse_stmt`, which returns one; anywhere else it is refused.
            if self.peek().kind == TokenKind::Class {
                stmts.extend(self.parse_class_def()?);
                continue;
            }
            if self.peek().kind == TokenKind::Grammar {
                stmts.push(self.parse_grammar_decl()?);
                continue;
            }
            let span = self.peek().span;
            let decorators = self.parse_decorators()?;
            let is_const = self.peek().kind == TokenKind::Const;
            let stmt = self.parse_decorated_stmt(decorators)?;
            let is_declaration = match stmt.definition() {
                Stmt::Let { .. } => is_const,
                Stmt::FnDef { .. }
                | Stmt::AsyncFnDef { .. }
                | Stmt::StructDef { .. }
                | Stmt::ExtendBlock { .. }
                | Stmt::Use { .. }
                | Stmt::FromUse { .. } => true,
                _ => false,
            };
            if !is_declaration {
                return Err(JadeError::TopLevelCode { span });
            }
            stmts.push(stmt);
        }
        Ok(ir)
    }

    /// Parse zero or more `@ident` decorator lines preceding a fn/struct definition.
    fn parse_decorators(&mut self) -> Result<Decorators> {
        let mut decorators = Vec::new();
        while self.peek().kind == TokenKind::At {
            let span = self.advance().span; // consume `@`
            let mut name = self.expect_ident("decorator name")?;
            // Support namespaced decorator names: @tools::register and
            // @promptkit.user → "tools.register", "promptkit.user".
            // The `::` separator is normalized to a dot internally so downstream
            // resolution (emit/vm) can keep splitting on `.`.
            while matches!(self.peek().kind, TokenKind::ColonColon | TokenKind::Dot) {
                self.advance();
                let part = self.expect_ident("decorator field")?;
                name = format!("{}.{}", name, part);
            }
            if name == "public" {
                return Err(JadeError::MisplacedDecorator {
                    reason: "syntax error: replace `@public` with `pub` on class members".into(),
                    span,
                });
            }
            // Optional argument list: @dec(pos, key = val, ...)
            let args = if self.peek().kind == TokenKind::LParen {
                self.advance(); // consume `(`
                let mut args = Vec::new();
                if self.peek().kind != TokenKind::RParen {
                    loop {
                        // Look-ahead: `ident =` means keyword arg.
                        let kw = if let TokenKind::Identifier(kname) = self.peek().kind.clone() {
                            if self.peek_ahead(1).kind == TokenKind::Equals {
                                self.advance(); // consume ident
                                self.advance(); // consume `=`
                                Some(kname)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        args.push((kw, self.parse_pipe()?));
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokenKind::RParen)?;
                args
            } else {
                Vec::new()
            };
            if decorators.len() >= 128 {
                return Err(JadeError::MisplacedDecorator {
                    reason: "too many nested decorators".into(),
                    span,
                });
            }
            decorators.push((name, args, span));
            // Consume the auto-semicolon inserted after the decorator line.
            if self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
        }
        Ok(decorators)
    }

    /// Purpose: This function reads a `decorator` or `pipe` in front of `fn`,
    /// which are keywords only there, so a variable may still be called
    /// `pipe`. It leaves the kind for the definition to take.
    fn take_fn_kind(&mut self) {
        let kind = match &self.peek().kind {
            TokenKind::Identifier(w) if w == "decorator" => FnKind::Decorator,
            TokenKind::Identifier(w) if w == "pipe" => FnKind::Pipe,
            _ => return,
        };
        if self.peek_ahead(1).kind == TokenKind::Fn {
            self.advance();
            self.fn_kind = kind;
        }
    }

    /// Parse a single statement.
    fn parse_stmt(&mut self) -> Result<Stmt> {
        let decorators = self.parse_decorators()?;
        self.parse_decorated_stmt(decorators)
    }

    fn parse_decorated_stmt(&mut self, decorators: Decorators) -> Result<Stmt> {
        let span = self.peek().span;
        let public = self.peek().kind == TokenKind::Pub;
        if public {
            if self.fn_depth != 0 {
                return Err(JadeError::MisplacedPub { span });
            }
            self.advance();
        }
        self.take_fn_kind();
        match self.peek().kind {
            TokenKind::Fn => return self.parse_fn_with_decorators(decorators, public),
            TokenKind::Async => return self.parse_async_fn_with_decorators(decorators, public),
            _ if public => return Err(JadeError::MisplacedPub { span }),
            _ => {}
        }
        if !decorators.is_empty() {
            // Decorators are valid on fn, async fn, bindings, and prompt.
            return match self.peek().kind {
                TokenKind::Struct => Err(JadeError::StructRemoved { span: self.peek().span }),
                TokenKind::Extend => Err(JadeError::ExtendRemoved { span: self.peek().span }),
                TokenKind::Class => Err(JadeError::MisplacedDecorator {
                    reason: "a class takes no decorators; decorate its members instead, such as `pub name`".to_string(),
                    span: self.peek().span,
                }),
                TokenKind::Let | TokenKind::Const => {
                    self.parse_let_with_decorators(decorators)
                }
                TokenKind::Prompt => self.parse_prompt_decl_with_decorators(decorators),
                _ => {
                    let t = self.peek().clone();
                    Err(JadeError::UnexpectedToken {
                        expected: "`fn`, `async fn`, `const`, `let`, or `prompt` after decorator".to_string(),
                        got: token_kind_desc(&t.kind),
                        span: t.span,
                    })
                }
            };
        }
        match self.peek().kind {
            TokenKind::Let | TokenKind::Const => self.parse_let_with_decorators(vec![]),
            TokenKind::Return => self.parse_return(),
            TokenKind::Yield => self.parse_yield(),
            TokenKind::If => self.parse_if(),
            TokenKind::While => self.parse_while(),
            TokenKind::For => self.parse_for(),
            TokenKind::Break => self.parse_break(),
            TokenKind::Continue => self.parse_continue(),
            TokenKind::Struct => Err(JadeError::StructRemoved { span: self.peek().span }),
            TokenKind::Extend => Err(JadeError::ExtendRemoved { span: self.peek().span }),
            TokenKind::Class => Err(JadeError::ClassNotAtTopLevel { span: self.peek().span }),
            TokenKind::Interface => Err(JadeError::InterfaceRemoved { span: self.peek().span }),
            TokenKind::Prompt => self.parse_prompt_decl_with_decorators(vec![]),
            TokenKind::Grammar => Err(JadeError::GrammarRule {
                reason: "declare a grammar at the top level of a file".to_string(),
                span: self.peek().span,
            }),
            TokenKind::Use => self.parse_use(),
            TokenKind::From => self.parse_from_use(),
            TokenKind::Raise => self.parse_raise(),
            TokenKind::Try => self.parse_try_catch(),
            TokenKind::Identifier(_) => {
                // Disambiguate identifier-led statement forms:
                //   `ident =`              → bare variable assignment
                //   `ident . ident =`      → struct field assignment
                //   `ident [ expr ] =`     → array index assignment
                //   anything else          → expression statement (e.g. method call)
                let next_is_eq =
                    self.peek_at(1).map(|t| t.kind == TokenKind::Equals).unwrap_or(false);
                let next_is_dot =
                    self.peek_at(1).map(|t| t.kind == TokenKind::Dot).unwrap_or(false);
                let dot_field_eq = next_is_dot
                    && self
                        .peek_at(2)
                        .map(|t| matches!(t.kind, TokenKind::Identifier(_)))
                        .unwrap_or(false)
                    && self.peek_at(3).map(|t| t.kind == TokenKind::Equals).unwrap_or(false);

                if next_is_eq {
                    self.parse_assign()
                } else if dot_field_eq {
                    self.parse_field_assign()
                } else if self.is_index_assign() {
                    self.parse_index_assign()
                } else {
                    self.parse_expr_stmt()
                }
            }
            // Implicit self field assignment: `.field = expr` → `self.field = expr`
            TokenKind::Dot => {
                let is_implicit_field_assign = self
                    .peek_at(1)
                    .map(|t| matches!(t.kind, TokenKind::Identifier(_)))
                    .unwrap_or(false)
                    && self.peek_at(2).map(|t| t.kind == TokenKind::Equals).unwrap_or(false);
                if is_implicit_field_assign {
                    let span = self.peek().span;
                    self.advance(); // consume `.`
                    let field = self.expect_ident("field name")?;
                    self.expect(&TokenKind::Equals)?;
                    let value = self.parse_pipe()?;
                    self.consume_semicolon()?;
                    Ok(Stmt::FieldAssign { object: "self".to_string(), field, value, span })
                } else {
                    self.parse_expr_stmt()
                }
            }
            _ => self.parse_expr_stmt(),
        }
    }

    /// Parse `<ident> = <expr> ;`
    fn parse_assign(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        let name = match &self.peek().kind {
            TokenKind::Identifier(n) => {
                let n = n.clone();
                self.advance();
                n
            }
            _ => unreachable!("parse_assign called without leading identifier"),
        };
        self.expect(&TokenKind::Equals)?;
        let value = self.parse_sourced_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::Assign { name, value, span })
    }

    /// Parse `let` or `const`, followed by `<ident> = <expr> ;`.
    fn parse_let_with_decorators(&mut self, decorators: Decorators) -> Result<Stmt> {
        let span = self.peek().span;
        let global = self.peek().kind == TokenKind::Const;
        if global && self.fn_depth != 0 {
            return Err(JadeError::LocalConst { span });
        }
        self.advance();

        let name_token = self.peek().clone();
        let name = match &name_token.kind {
            TokenKind::Identifier(n) => {
                let n = n.clone();
                self.advance();
                n
            }
            _ => {
                return Err(JadeError::UnexpectedToken {
                    expected: "variable name".to_string(),
                    got: token_kind_desc(&name_token.kind),
                    span: name_token.span,
                });
            }
        };
        let typ3 = if global { self.annotation()? } else { None };
        self.expect(&TokenKind::Equals)?;
        let value = self.parse_sourced_pipe()?;
        self.consume_semicolon()?;

        let value = crate::ir::apply_decorators(value, decorators)?;
        Ok(Stmt::Let { name, value, typ3, span })
    }

    fn annotation(&mut self) -> Result<Option<Ty>> {
        if self.peek().kind != TokenKind::Colon {
            return Ok(None);
        }
        self.advance();
        self.type_name().map(Some)
    }

    fn type_name(&mut self) -> Result<Ty> {
        let mut name = self.expect_ident("type name")?;
        if matches!(self.peek().kind, TokenKind::Dot | TokenKind::ColonColon) {
            self.advance();
            name.push('.');
            name.push_str(&self.expect_ident("class name")?);
        }
        Ok(Ty::from_annotation(name))
    }

    /// Parse a parenthesised parameter list `( name, name = expr, ... )`.
    /// Returns `(name, default_expr)` pairs; required params have `None`.
    fn parse_param_list(
        &mut self,
        signature: &mut Signature,
    ) -> Result<Vec<(String, Option<Expr>)>> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        if self.peek().kind != TokenKind::RParen {
            loop {
                let param_token = self.peek().clone();
                let name = match &param_token.kind {
                    TokenKind::Identifier(p) => {
                        let n = p.clone();
                        self.advance();
                        n
                    }
                    _ => {
                        return Err(JadeError::UnexpectedToken {
                            expected: "parameter name".to_string(),
                            got: token_kind_desc(&param_token.kind),
                            span: param_token.span,
                        });
                    }
                };
                signature.params.push(self.annotation()?);
                let default = if self.peek().kind == TokenKind::Equals {
                    self.advance(); // consume `=`
                    Some(self.parse_pipe()?)
                } else {
                    None
                };
                params.push((name, default));
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        if self.peek().kind == TokenKind::Minus {
            self.advance();
            self.expect(&TokenKind::Gt)?;
            signature.result = Some(self.type_name()?);
        }
        Ok(params)
    }

    fn decorate_function(def: Stmt, mut decorators: Decorators) -> Result<Stmt> {
        if decorators.is_empty() {
            return Ok(def);
        }
        let (name, span) = match &def {
            Stmt::FnDef { name, span, .. } | Stmt::AsyncFnDef { name, span, .. } => {
                (name.clone(), *span)
            }
            _ => unreachable!(),
        };
        // The decorator nearest the function receives the original function.
        decorators.reverse();
        let function = Expr::new(ExprKind::Function(Box::new(def)), span);
        let value = crate::ir::apply_decorators(function, decorators)?;
        Ok(Stmt::Let { name, value, typ3: None, span })
    }

    /// Parse `fn <ident> ( <params> ) { <body> }` with pre-collected decorators.
    fn parse_fn_with_decorators(&mut self, decorators: Decorators, public: bool) -> Result<Stmt> {
        if self.fn_depth > 0 {
            let span = self.peek().span;
            return Err(JadeError::NestedFunction { span });
        }
        let span = self.peek().span;
        self.advance(); // consume `fn`

        // Function name
        let name_token = self.peek().clone();
        let name = match &name_token.kind {
            TokenKind::Identifier(n) => {
                let n = n.clone();
                self.advance();
                n
            }
            _ => {
                return Err(JadeError::UnexpectedToken {
                    expected: "function name".to_string(),
                    got: token_kind_desc(&name_token.kind),
                    span: name_token.span,
                });
            }
        };

        // `fn Type::method(…)` or `fn shapes.Type::method(…)`: a method defined
        // outside its class body.
        if matches!(self.peek().kind, TokenKind::ColonColon | TokenKind::Dot) {
            if public {
                return Err(JadeError::MisplacedPub { span });
            }
            return self.parse_outside_method(name, decorators, span);
        }

        // Parameter list
        let mut signature = Signature { public, ..Signature::default() };
        let params = self.parse_param_list(&mut signature)?;

        // Body block
        let body = self.parse_fn_body()?;

        let kind = std::mem::take(&mut self.fn_kind);
        Self::decorate_function(
            Stmt::FnDef { name, params, body, kind, signature, span },
            decorators,
        )
    }

    /// Parse the rest of `fn Type::method(…) { … }`, a method defined outside
    /// its class, after the first name.
    ///
    /// The class may be qualified, `fn shapes.Point::area()`, which is how a
    /// file names a class another file declares. The result is an
    /// `ExtendBlock` marked `outside`, which the checker matches to a
    /// declaration in the class body. A constructor defined this way becomes the
    /// top-level `Type::new` function, and must sit in the class's own file.
    fn parse_outside_method(
        &mut self,
        first: String,
        decorators: Decorators,
        span: Span,
    ) -> Result<Stmt> {
        if !decorators.is_empty() {
            return Err(JadeError::MisplacedDecorator {
                reason: "decorate the method's declaration in the class body, not its definition"
                    .to_string(),
                span,
            });
        }
        let mut class = first;
        while self.peek().kind == TokenKind::Dot {
            self.advance(); // consume `.`
            let seg = self.expect_ident("class name after `.`")?;
            class = format!("{class}.{seg}");
        }
        self.expect(&TokenKind::ColonColon)?;
        let mname = self.expect_ident("method name after `::`")?;
        let mut signature = Signature::default();
        let params = self.parse_param_list(&mut signature)?;
        if params.first().is_some_and(|(p, _)| p == "self") {
            return Err(JadeError::SelfIsImplicit { span });
        }
        if mname == "new" && class.contains('.') {
            return Err(JadeError::MisplacedDecorator {
                reason: "define a constructor in the file that declares its class".to_string(),
                span,
            });
        }
        let body = self.parse_fn_body()?;
        let def = Self::method_stmt(&class, &mname, params, signature, body, false, span);
        if mname == "new" {
            return Ok(def);
        }
        Ok(Stmt::ExtendBlock { type_name: class, methods: vec![def], outside: true, span })
    }

    /// Parse `async fn <ident> ( <params> ) { <body> }` with pre-collected decorators.
    fn parse_async_fn_with_decorators(
        &mut self,
        decorators: Decorators,
        public: bool,
    ) -> Result<Stmt> {
        // Same rule as `fn`, which had this guard and `async fn` did not — an
        // omission rather than a decision, since the body below increments
        // `fn_depth` exactly as the plain form does. A nested `async fn` used to
        // parse and run, and then hand the user two surprises: it cannot see the
        // enclosing function's parameters (a nested function sees top-level globals
        // only), so it failed at *run* time with `undefined variable`; and a
        // decorator on it was dropped without a word, because decorators are
        // applied at emit time only to a global. One rule for both forms turns
        // both into a compile error naming the problem.
        if self.fn_depth > 0 {
            let span = self.peek().span;
            return Err(JadeError::NestedFunction { span });
        }
        let span = self.peek().span;
        self.advance(); // consume `async`

        // `async pipe fn`: a source on its own task.
        if self.peek().kind == TokenKind::Identifier("pipe".to_string())
            && self.peek_ahead(1).kind == TokenKind::Fn
        {
            self.advance(); // consume `pipe`
            self.fn_kind = FnKind::Pipe;
        }

        // Must be followed by `fn`
        if self.peek().kind != TokenKind::Fn {
            let t = self.peek().clone();
            return Err(JadeError::UnexpectedToken {
                expected: "`fn` after `async`".to_string(),
                got: token_kind_desc(&t.kind),
                span: t.span,
            });
        }

        self.advance(); // consume `fn`

        let name_token = self.peek().clone();
        let name = match &name_token.kind {
            TokenKind::Identifier(n) => {
                let n = n.clone();
                self.advance();
                n
            }
            _ => {
                return Err(JadeError::UnexpectedToken {
                    expected: "function name".to_string(),
                    got: token_kind_desc(&name_token.kind),
                    span: name_token.span,
                });
            }
        };

        let mut signature = Signature { public, ..Signature::default() };
        let params = self.parse_param_list(&mut signature)?;

        self.fn_depth += 1;
        let outer_loops = std::mem::take(&mut self.loop_depth);
        let body = self.parse_block()?;
        self.loop_depth = outer_loops;
        self.fn_depth -= 1;

        let kind = std::mem::take(&mut self.fn_kind);
        Self::decorate_function(
            Stmt::AsyncFnDef { name, params, body, kind, signature, span },
            decorators,
        )
    }

    /// Parse `return <expr> ;` or `return ;`
    /// `yield expr`. Rejected at the top level for the same reason `return` is:
    /// there is no function whose stream the value would join.
    fn parse_yield(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        if self.fn_depth == 0 {
            return Err(JadeError::YieldOutsideFunction { span });
        }
        self.advance(); // consume `yield`
        let value = self.parse_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::Yield { value, span })
    }

    fn parse_return(&mut self) -> Result<Stmt> {
        let span = self.peek().span;

        if self.fn_depth == 0 {
            return Err(JadeError::ReturnOutsideFunction { span });
        }

        self.advance(); // consume `return`

        // If the next token ends the statement without a value, it's a bare return
        match self.peek().kind {
            TokenKind::Semicolon => {
                self.advance();
                return Ok(Stmt::Return { value: None, span });
            }
            TokenKind::RBrace | TokenKind::Eof => return Ok(Stmt::Return { value: None, span }),
            _ => {}
        }

        let value = self.parse_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::Return { value: Some(value), span })
    }

    /// Parse the condition of an `if`, `elif` or `while`: one parenthesized
    /// expression, then the block's `{`, as in `if (x > 0) {`.
    ///
    /// Since 2.0.10 the parentheses are required. A bare condition, and one
    /// whose parentheses close before it ends, as in `if (a) and (b) {`, are
    /// refused with `ConditionNeedsParens`, which shows the fix. Inside the
    /// parentheses a class literal is allowed: the block's `{` comes after the
    /// `)`, so `if (p == Point { x: 1 }) {` cannot be misread.
    fn parse_condition(&mut self, keyword: &'static str) -> Result<Expr> {
        let span = self.peek().span;
        if self.peek().kind != TokenKind::LParen {
            return Err(JadeError::ConditionNeedsParens { keyword, span });
        }
        let start = self.pos;
        self.advance(); // consume `(`
        let saved = self.struct_literal_allowed;
        self.struct_literal_allowed = true;
        let cond = self.parse_pipe();
        self.struct_literal_allowed = saved;
        let cond = cond?;
        self.expect(&TokenKind::RParen)?;
        if self.peek().kind != TokenKind::LBrace && self.bare_condition_at(start) {
            return Err(JadeError::ConditionNeedsParens { keyword, span });
        }
        Ok(cond)
    }

    /// Whether the tokens from `start` read as a whole condition without
    /// parentheses around it, followed by the block's `{`: true for
    /// `(a) and (b) {`, whose first group closes before the condition does.
    /// It only looks; the position is restored. Anything else after the `)`
    /// is left for `parse_block` to report as a missing `{`.
    fn bare_condition_at(&mut self, start: usize) -> bool {
        let pos = self.pos;
        let saved = self.struct_literal_allowed;
        self.pos = start;
        self.struct_literal_allowed = false;
        let whole = self.parse_pipe().is_ok() && self.peek().kind == TokenKind::LBrace;
        self.struct_literal_allowed = saved;
        self.pos = pos;
        whole
    }

    /// Parse the iterable of a `for`. Struct literals are disallowed here so
    /// that `for x in items { … }` does not read `items {…}` as a struct literal.
    fn parse_iterable(&mut self) -> Result<Expr> {
        let saved = self.struct_literal_allowed;
        self.struct_literal_allowed = false;
        let iterable = self.parse_pipe();
        self.struct_literal_allowed = saved;
        iterable
    }

    /// Parse `if (<condition>) { <then> }`, optional `elif` chain, optional `else`.
    fn parse_if(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `if`

        let condition = self.parse_condition("if")?;
        let then_body = self.parse_block()?;

        // RBrace inserts an auto-semicolon; consume it before checking for elif/else.
        if self.peek().kind == TokenKind::Semicolon {
            self.advance();
        }

        let else_body = if self.peek().kind == TokenKind::Elif {
            // Desugar `elif (cond) { … }` into `else { if (cond) { … } … }`
            Some(vec![self.parse_elif()?])
        } else if self.peek().kind == TokenKind::Else {
            self.advance(); // consume `else`
            Some(self.parse_block()?)
        } else {
            None
        };

        Ok(Stmt::If { condition, then_body, else_body, span })
    }

    /// Parse `elif (<condition>) { <then> }` (and any further elif/else chain).
    /// Returns a `Stmt::If` that represents the desugared else-branch.
    fn parse_elif(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `elif`

        let condition = self.parse_condition("elif")?;
        let then_body = self.parse_block()?;

        if self.peek().kind == TokenKind::Semicolon {
            self.advance();
        }

        let else_body = if self.peek().kind == TokenKind::Elif {
            Some(vec![self.parse_elif()?])
        } else if self.peek().kind == TokenKind::Else {
            self.advance(); // consume `else`
            Some(self.parse_block()?)
        } else {
            None
        };

        Ok(Stmt::If { condition, then_body, else_body, span })
    }

    /// `break` — leave the innermost loop.
    fn parse_break(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        if self.loop_depth == 0 {
            return Err(JadeError::BreakOutsideLoop { span });
        }
        self.advance();
        self.consume_semicolon()?;
        Ok(Stmt::Break { span })
    }

    /// `continue` — go on to the innermost loop's next iteration.
    fn parse_continue(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        if self.loop_depth == 0 {
            return Err(JadeError::ContinueOutsideLoop { span });
        }
        self.advance();
        self.consume_semicolon()?;
        Ok(Stmt::Continue { span })
    }

    /// Parse `while (<condition>) { <body> }`
    fn parse_while(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `while`

        let condition = self.parse_condition("while")?;
        self.loop_depth += 1;
        let body = self.parse_block()?;
        self.loop_depth -= 1;

        Ok(Stmt::While { condition, body, span })
    }

    /// Parse `for <var> in <iterable> { <body> }`
    fn parse_for(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `for`

        let var_token = self.peek().clone();
        let var = match &var_token.kind {
            TokenKind::Identifier(n) => {
                let n = n.clone();
                self.advance();
                n
            }
            _ => {
                return Err(JadeError::UnexpectedToken {
                    expected: "loop variable name after `for`".to_string(),
                    got: token_kind_desc(&var_token.kind),
                    span: var_token.span,
                });
            }
        };

        self.expect(&TokenKind::In)?;
        let iterable = self.parse_iterable()?;
        self.loop_depth += 1;
        let body = self.parse_block()?;
        self.loop_depth -= 1;

        Ok(Stmt::For { var, iterable, body, span })
    }

    /// Parse `{ <stmts> }` — a brace-delimited block of statements.
    /// Leading semicolons between statements are skipped; they can appear after
    /// any closing `}` now that `RBrace` is a line-terminator.
    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        loop {
            while self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
            if self.peek().kind == TokenKind::RBrace || self.peek().kind == TokenKind::Eof {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    /// Parse `use "path/to/file.jde" [as name] ;`
    fn parse_use(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `use`
        let path_is_string = matches!(self.peek().kind, TokenKind::Str(_));
        let path = self.parse_import_path()?;
        // Optional `as alias` — only meaningful for .jde file imports; ignored for stdlib.
        let as_name = if self.peek().kind == TokenKind::As {
            self.advance(); // consume `as`
            Some(self.expect_ident("alias name after `as`")?)
        } else {
            None
        };
        self.consume_semicolon()?;
        Ok(Stmt::Use { path, as_name, path_is_string, span })
    }

    fn parse_from_use(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `from`
        let path_is_string = matches!(self.peek().kind, TokenKind::Str(_));
        let path = self.parse_import_path()?;
        // expect `use`
        let use_tok = self.peek().clone();
        if use_tok.kind != TokenKind::Use {
            return Err(JadeError::UnexpectedToken {
                expected: "`use` after import path in `from … use …`".to_string(),
                got: token_kind_desc(&use_tok.kind),
                span: use_tok.span,
            });
        }
        self.advance(); // consume `use`
        // parse comma-separated name list
        let mut names = Vec::new();
        loop {
            let name = self.expect_ident("imported name")?;
            names.push(name);
            if self.peek().kind == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.consume_semicolon()?;
        Ok(Stmt::FromUse { path, names, path_is_string, span })
    }

    /// Parse an import path: either a string literal `"std/time"` or `::` notation
    /// `std::time` / `llm`. The `::` separator converts to `/` so `std::time` → `"std/time"`.
    fn parse_import_path(&mut self) -> Result<String> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Str(s) => {
                let s = s.clone();
                self.advance();
                Ok(s)
            }
            TokenKind::Identifier(first) => {
                let mut parts = vec![first.clone()];
                self.advance();
                while self.peek().kind == TokenKind::ColonColon {
                    // peek ahead: only consume the `::` if the next token is an identifier
                    let next = self
                        .peek_at(1)
                        .map(|t| matches!(t.kind, TokenKind::Identifier(_)))
                        .unwrap_or(false);
                    if !next {
                        break;
                    }
                    self.advance(); // consume `::`
                    let ident_tok = self.peek().clone();
                    if let TokenKind::Identifier(part) = &ident_tok.kind {
                        parts.push(part.clone());
                        self.advance();
                    } else {
                        break;
                    }
                }
                Ok(parts.join("/"))
            }
            _ => Err(JadeError::UnexpectedToken {
                expected: "module path (string or `::` notation) after `use`".to_string(),
                got: token_kind_desc(&tok.kind),
                span: tok.span,
            }),
        }
    }

    /// Parse `prompt name = expr`, optionally decorated.
    ///
    /// A decorator here wraps the *text*, not the prompt: `@tagged prompt p =
    /// "x"` is `prompt p = tagged("x")`. That is the useful direction — it is
    /// how a file gives every prompt the framing a model expects without
    /// burying the content it is framing — and it means `?p` still means one
    /// thing, since the wrapping already happened when the value was built.
    fn parse_prompt_decl_with_decorators(&mut self, decorators: Decorators) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `prompt`
        let name = self.expect_ident("prompt variable name")?;
        self.expect(&TokenKind::Equals)?;
        let body = self.parse_pipe()?;
        self.consume_semicolon()?;
        let body = crate::ir::apply_decorators(body, decorators)?;
        Ok(Stmt::PromptDecl { name, body, span })
    }

    /// Parse `grammar Name = expr ;`. The checker requires `expr` to be a
    /// compiled grammar, such as `gbnf.compile("...")`.
    fn parse_grammar_decl(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `grammar`
        let name = self.expect_ident("grammar name")?;
        self.expect(&TokenKind::Equals)?;
        let body = self.parse_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::GrammarDecl { name, body, span })
    }

    /// Parse `raise expr ;`
    fn parse_raise(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `raise`
        let value = self.parse_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::Raise { value, span })
    }

    /// Parse `try { body } catch [TypeName] binding { arm } …`
    fn parse_try_catch(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        self.advance(); // consume `try`
        let body = self.parse_block()?;

        // Consume the auto-inserted semicolon after the closing `}` — same
        // pattern used by `if/else`.
        if self.peek().kind == TokenKind::Semicolon {
            self.advance();
        }

        let mut arms = Vec::new();
        while self.peek().kind == TokenKind::Catch {
            self.advance(); // consume `catch`

            // Disambiguate between:
            //   `catch TypeName binding { … }` — two identifiers before `{`
            //   `catch binding { … }`           — one identifier before `{`
            let second_is_ident = self
                .peek_at(1)
                .map(|t| matches!(t.kind, TokenKind::Identifier(_)))
                .unwrap_or(false);

            let (catch_type, binding) = if second_is_ident {
                let type_name = self.expect_ident("exception type name")?;
                let bind_name = self.expect_ident("catch binding name")?;
                (Some(type_name), bind_name)
            } else {
                let bind_name = self.expect_ident("catch binding name")?;
                (None, bind_name)
            };

            let arm_body = self.parse_block()?;

            // Consume the auto-inserted semicolon before the next `catch` or end.
            if self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }

            arms.push(CatchArm { catch_type, binding, body: arm_body });
        }

        Ok(Stmt::TryCatch { body, arms, span })
    }

    /// Parse `struct Name { field, … }`
    /// Fields may be bare identifiers (required), `let name = expr` (optional with default),
    /// or `prompt name = expr` (optional prompt field with default text).
    /// Parse `class Name(Parent, …) { members }` into the statements the
    /// later stages already understand.
    ///
    /// A class body holds fields, methods with bodies, and methods declared
    /// with no body, each optionally marked `pub`.
    /// It becomes:
    ///
    /// - a `StructDef` with the fields, the parents, and a `ClassMembers`
    ///   recording each member's decorators and the declared methods;
    /// - an `ExtendBlock` with the methods written in the body, each given
    ///   `self` as its first parameter, since `self` is implicit;
    /// - a top-level `FnDef` named `Name::new` for a constructor written in the
    ///   body, which has no `self` because there is no value yet.
    fn parse_class_def(&mut self) -> Result<Vec<Stmt>> {
        let span = self.peek().span;
        self.advance(); // consume `class`
        let name = self.expect_ident("class name")?;
        let parents = self.parse_parent_list()?;
        self.expect(&TokenKind::LBrace)?;
        let mut fields = Vec::new();
        let mut methods = Vec::new();
        let mut ctors = Vec::new();
        let mut members = ClassMembers::default();
        loop {
            while self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
            if self.peek().kind == TokenKind::RBrace || self.peek().kind == TokenKind::Eof {
                break;
            }
            let dec_span = self.peek().span;
            let public = self.peek().kind == TokenKind::Pub;
            if public {
                self.advance();
            }
            let decorators = self.parse_decorators()?;
            if decorators.iter().any(|(_, args, _)| !args.is_empty()) {
                return Err(JadeError::MisplacedDecorator {
                    reason: "a member's decorators take no arguments".to_string(),
                    span: dec_span,
                });
            }
            let member = match self.peek().kind.clone() {
                TokenKind::Const => return Err(JadeError::LocalConst { span: self.peek().span }),
                TokenKind::Identifier(_) | TokenKind::Let => {
                    let has_let = self.peek().kind == TokenKind::Let;
                    if has_let {
                        self.advance();
                    }
                    let field_name = self.expect_ident("field name")?;
                    if let Some(ty) = self.annotation()? {
                        members.field_types.push((field_name.clone(), ty));
                    }
                    if has_let || self.peek().kind == TokenKind::Equals {
                        self.expect(&TokenKind::Equals)?;
                        let default =
                            crate::ir::apply_type_decorators(&decorators, self.parse_pipe()?);
                        fields.push(StructFieldDef::Let { name: field_name.clone(), default });
                    } else {
                        fields.push(StructFieldDef::Required(field_name.clone()));
                    }
                    field_name
                }
                TokenKind::Prompt => {
                    self.advance(); // consume `prompt`
                    let field_name = self.expect_ident("field name after `prompt`")?;
                    self.expect(&TokenKind::Equals)?;
                    let default = crate::ir::apply_type_decorators(&decorators, self.parse_pipe()?);
                    fields.push(StructFieldDef::Prompt { name: field_name.clone(), default });
                    field_name
                }
                TokenKind::Fn | TokenKind::Async => {
                    let (mname, def) = self.parse_method(&name)?;
                    match def {
                        None => members.declared.push(mname.clone()),
                        Some(d) if mname == "new" => ctors.push(d),
                        Some(d) => methods.push(d),
                    }
                    mname
                }
                _ => {
                    let t = self.peek().clone();
                    return Err(JadeError::UnexpectedToken {
                        expected: "a field, `let`, `prompt`, or `fn`".to_string(),
                        got: token_kind_desc(&t.kind),
                        span: t.span,
                    });
                }
            };
            if public {
                members.public.push(member.clone());
            }
            if !decorators.is_empty() {
                members
                    .decorators
                    .push((member, decorators.into_iter().map(|(n, _, _)| n).collect()));
            }
            // Allow a trailing comma or semicolon after each member.
            if self.peek().kind == TokenKind::Comma || self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
        }
        self.expect(&TokenKind::RBrace)?;
        let mut out = vec![Stmt::StructDef { name: name.clone(), fields, parents, members, span }];
        if !methods.is_empty() {
            out.push(Stmt::ExtendBlock { type_name: name, methods, outside: false, span });
        }
        out.extend(ctors);
        Ok(out)
    }

    /// Parse one method in a class body: `fn m(params) { body }`, or a
    /// declaration with no body, `fn m(params)`, either one possibly `async`.
    ///
    /// Inputs:
    /// - `class`: the class the method belongs to.
    ///
    /// Outputs: the method's name, and its definition when it has a body. A
    /// constructor (`new`) comes back as a top-level `Name::new` function with
    /// no `self`; any other method gets `self` as its first parameter.
    fn parse_method(&mut self, class: &str) -> Result<(String, Option<Stmt>)> {
        let span = self.peek().span;
        let is_async = self.peek().kind == TokenKind::Async;
        if is_async {
            self.advance(); // consume `async`
        }
        self.expect(&TokenKind::Fn)?;
        let mname = self.expect_ident("method name")?;
        let mut signature = Signature::default();
        let params = self.parse_param_list(&mut signature)?;
        if params.first().is_some_and(|(p, _)| p == "self") {
            return Err(JadeError::SelfIsImplicit { span });
        }
        if self.peek().kind != TokenKind::LBrace {
            if signature.params.iter().any(Option::is_some) || signature.result.is_some() {
                return Err(JadeError::TypeError {
                    message: "put the method types on its definition".into(),
                    span,
                });
            }
            return Ok((mname, None));
        }
        let body = self.parse_fn_body()?;
        Ok((
            mname.clone(),
            Some(Self::method_stmt(class, &mname, params, signature, body, is_async, span)),
        ))
    }

    /// Parse a function body, tracking the depths a body resets.
    fn parse_fn_body(&mut self) -> Result<Vec<Stmt>> {
        self.fn_depth += 1;
        let outer_loops = std::mem::take(&mut self.loop_depth);
        let body = self.parse_block()?;
        self.loop_depth = outer_loops;
        self.fn_depth -= 1;
        Ok(body)
    }

    /// Purpose: This function builds a method's definition statement.
    ///
    /// Inputs:
    /// - `class`: the class.
    /// - `mname`: the method.
    /// - `params`: the parameters as written, without `self`.
    /// - `body`: the body.
    /// - `is_async`: whether it was declared `async`.
    /// - `span`: where it starts.
    ///
    /// Outputs: a `Name::new` function for a constructor, or the method with
    /// `self` prepended to its parameters.
    fn method_stmt(
        class: &str,
        mname: &str,
        params: Vec<(String, Option<Expr>)>,
        mut signature: Signature,
        body: Vec<Stmt>,
        is_async: bool,
        span: Span,
    ) -> Stmt {
        let (name, params) = if mname == "new" {
            (format!("{class}::new"), params)
        } else {
            signature.params.insert(0, None);
            let mut all = vec![("self".to_string(), None)];
            all.extend(params);
            (mname.to_string(), all)
        };
        if is_async {
            Stmt::AsyncFnDef { name, params, body, signature, kind: FnKind::Plain, span }
        } else {
            Stmt::FnDef { name, params, body, kind: FnKind::Plain, signature, span }
        }
    }

    /// Parse an optional `(Parent, Other)` after a struct's name.
    ///
    /// Unambiguous with one token of lookahead: the name has already been taken,
    /// so what follows is either `(` or the body's `{`. A parent may be dotted
    /// (`shapes.Animal`), which is how an imported struct is spelled everywhere
    /// else in the language.
    ///
    /// No semicolon-skipping here, unlike the field loop below. The lexer only
    /// inserts one where `bracket_depth` is 0, and `(` raises that depth, so a
    /// parent list split across lines never sees one.
    fn parse_parent_list(&mut self) -> Result<Vec<String>> {
        if self.peek().kind != TokenKind::LParen {
            return Ok(Vec::new());
        }
        self.advance(); // consume `(`
        let mut parents = Vec::new();
        while self.peek().kind != TokenKind::RParen {
            let mut name = self.expect_ident("parent class name")?;
            while self.peek().kind == TokenKind::Dot {
                self.advance();
                let seg = self.expect_ident("parent class name after `.`")?;
                name = format!("{name}.{seg}");
            }
            parents.push(name);
            if self.peek().kind != TokenKind::Comma {
                break;
            }
            self.advance();
        }
        self.expect(&TokenKind::RParen)?;
        Ok(parents)
    }

    /// Parse `object.field = expr ;`
    fn parse_field_assign(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        let object = self.expect_ident("object name")?;
        self.expect(&TokenKind::Dot)?;
        let field = self.expect_ident("field name")?;
        self.expect(&TokenKind::Equals)?;
        let value = self.parse_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::FieldAssign { object, field, value, span })
    }

    /// Returns true when the current position looks like `ident [ … ] =`.
    /// Scans forward to find the matching `]`, then checks that the next token is `=`.
    fn is_index_assign(&self) -> bool {
        if !matches!(self.peek_at(1).map(|t| &t.kind), Some(TokenKind::LBracket)) {
            return false;
        }
        let mut depth = 1usize;
        let mut i = self.pos + 2;
        while i < self.tokens.len() {
            match &self.tokens[i].kind {
                TokenKind::LBracket => depth += 1,
                TokenKind::RBracket => {
                    depth -= 1;
                    if depth == 0 {
                        return matches!(
                            self.tokens.get(i + 1).map(|t| &t.kind),
                            Some(TokenKind::Equals)
                        );
                    }
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// Parse `<ident> [ <expr> ] = <expr> ;`
    fn parse_index_assign(&mut self) -> Result<Stmt> {
        let span = self.peek().span;
        let name = self.expect_ident("array name")?;
        self.advance(); // consume `[`
        let index = self.parse_pipe()?;
        // Skip any auto-inserted semicolons before `]` (multiline index expr)
        while self.peek().kind == TokenKind::Semicolon {
            self.advance();
        }
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Equals)?;
        let value = self.parse_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::IndexAssign { name, index, value, span })
    }

    /// Parse an array literal starting after `[` has been consumed.
    /// Handles trailing commas and auto-inserted semicolons (multiline arrays).
    fn parse_array_literal(&mut self, span: Span) -> Result<Expr> {
        let mut elements = Vec::new();
        loop {
            // Skip auto-inserted semicolons (e.g. after an element on its own line)
            while self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
            if self.peek().kind == TokenKind::RBracket || self.peek().kind == TokenKind::Eof {
                break;
            }
            elements.push(self.parse_pipe()?);
            // Skip auto-inserted semicolons between element and `,` or `]`
            while self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
            if self.peek().kind == TokenKind::Comma {
                self.advance(); // consume `,`, then loop (handles trailing comma too)
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(Expr::new(ExprKind::Array { elements }, span))
    }

    /// Parse an expression used as a statement (value discarded), e.g. `obj.method(args)`.
    fn parse_expr_stmt(&mut self) -> Result<Stmt> {
        let expr = self.parse_sourced_pipe()?;
        self.consume_semicolon()?;
        Ok(Stmt::Expr(expr))
    }

    /// Re-lex and re-parse the raw expression source from inside an f-string slot.
    /// Called once per `{…}` interpolation during `parse_primary` for `FStr` tokens.
    fn parse_fstr_expr(src: &str, span: Span, fn_depth: usize) -> Result<Expr> {
        let Ok(sub_tokens) = super::lexer::tokenize(src) else {
            return Err(JadeError::UnexpectedToken {
                expected: "expression".to_string(),
                got: format!("invalid expression `{}`", src),
                span,
            });
        };
        let mut sub = Parser {
            tokens: sub_tokens,
            pos: 0,
            fn_depth,
            fn_kind: FnKind::Plain,
            loop_depth: 0,
            struct_literal_allowed: true,
        };
        sub.parse_pipe()
    }

    /// Lowest precedence: `|>` (pipe). Left-associative, so `a |> f |> g`
    /// nests as `RawPipe(RawPipe(a, f), g)`, which `resolve::resolve_pipe`
    /// flattens into one `Pipe` with two stages.
    ///
    /// This is the only place `|>` is consumed. It builds an
    /// `ExprKind::RawPipe` per stage and decides nothing else: what a stage's
    /// name refers to is the per-file pass's question, and whether the source
    /// arrives in pieces is the type checker's. A prompt dereference chains like any other value, since
    /// `parse_primary`'s `Question` arm leaves a trailing `|>` here.
    fn parse_pipe(&mut self) -> Result<Expr> {
        let left = self.parse_or()?;
        self.pipe_stages(left)
    }

    /// A pipe that may have several sources, `?a, ?b |> f`, where a statement,
    /// a `let` or an assignment takes its value. Anywhere else a comma
    /// separates, so `f(?a, ?b)` keeps its meaning. Each source is a `?`,
    /// and several must head a pipe.
    fn parse_sourced_pipe(&mut self) -> Result<Expr> {
        let first = self.parse_or()?;
        if self.peek().kind != TokenKind::Comma
            || !matches!(first.kind, ExprKind::PromptDeref { .. })
        {
            return self.pipe_stages(first);
        }
        let span = first.span;
        let mut items = vec![first];
        while self.peek().kind == TokenKind::Comma {
            self.advance(); // consume `,`
            let item = self.parse_or()?;
            if !matches!(item.kind, ExprKind::PromptDeref { .. }) {
                return Err(JadeError::UnexpectedToken {
                    expected: "another source, `?x`, in `?a, ?b |> f`".to_string(),
                    got: "an expression that is not a `?`".to_string(),
                    span: item.span,
                });
            }
            items.push(item);
        }
        if self.peek().kind != TokenKind::PipeGt {
            return Err(JadeError::UnexpectedToken {
                expected: "`|>` after several sources: `?a, ?b |> f`".to_string(),
                got: token_kind_desc(&self.peek().kind),
                span: self.peek().span,
            });
        }
        self.pipe_stages(Expr::new(ExprKind::Sources { items }, span))
    }

    /// Purpose: This function reads the `|> stage`s after a pipe's source.
    fn pipe_stages(&mut self, source: Expr) -> Result<Expr> {
        let mut left = source;
        while self.peek().kind == TokenKind::PipeGt {
            let span = left.span;
            self.advance(); // consume `|>`
            let stage = self.parse_or()?;
            left = Expr::new(
                ExprKind::RawPipe { value: Box::new(left), stage: Box::new(stage) },
                span,
            );
        }
        Ok(left)
    }

    /// `||` (logical OR).
    fn parse_or(&mut self) -> Result<Expr> {
        let mut left = self.parse_and()?;
        loop {
            if self.peek().kind == TokenKind::PipePipe {
                let span = left.span;
                self.advance();
                let right = self.parse_and()?;
                left = Expr::new(
                    ExprKind::BinOp {
                        op: BinOpKind::Or,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                    span,
                );
            } else {
                break;
            }
        }
        Ok(left)
    }

    /// `&&` (logical AND).
    fn parse_and(&mut self) -> Result<Expr> {
        let mut left = self.parse_comparison()?;
        loop {
            if self.peek().kind == TokenKind::AmpAmp {
                let span = left.span;
                self.advance();
                let right = self.parse_comparison()?;
                left = Expr::new(
                    ExprKind::BinOp {
                        op: BinOpKind::And,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                    span,
                );
            } else {
                break;
            }
        }
        Ok(left)
    }

    /// `==`, `!=`, `<`, `>`, `<=`, `>=`, `in`, `not in` (comparison, non-associative).
    fn parse_comparison(&mut self) -> Result<Expr> {
        let mut left = self.parse_bitor()?;
        loop {
            // `x is Dog`: a class test, whose right side is a class name.
            if self.peek().kind == TokenKind::Is {
                let span = left.span;
                self.advance(); // consume `is`
                let mut class = self.expect_ident("class name after `is`")?;
                while self.peek().kind == TokenKind::Dot {
                    self.advance();
                    let seg = self.expect_ident("class name after `.`")?;
                    class = format!("{class}.{seg}");
                }
                left = Expr::new(ExprKind::Is { value: Box::new(left), class }, span);
                continue;
            }
            // `not in` — two-token membership test
            let is_not_in = self.peek().kind == TokenKind::Bang
                && self.peek_at(1).map(|t| t.kind == TokenKind::In).unwrap_or(false);
            let op = if is_not_in {
                self.advance(); // consume `not`
                BinOpKind::NotIn
            } else {
                match self.peek().kind {
                    TokenKind::EqEq => BinOpKind::Eq,
                    TokenKind::BangEq => BinOpKind::Ne,
                    TokenKind::Lt => BinOpKind::Lt,
                    TokenKind::Gt => BinOpKind::Gt,
                    TokenKind::LtEq => BinOpKind::Le,
                    TokenKind::GtEq => BinOpKind::Ge,
                    TokenKind::In => BinOpKind::In,
                    _ => break,
                }
            };
            let span = left.span;
            self.advance();
            let right = self.parse_bitor()?;
            left = Expr::new(
                ExprKind::BinOp { op, left: Box::new(left), right: Box::new(right) },
                span,
            );
        }
        Ok(left)
    }

    /// `|` (bitwise OR).
    fn parse_bitor(&mut self) -> Result<Expr> {
        let mut left = self.parse_bitxor()?;
        loop {
            if self.peek().kind == TokenKind::Pipe {
                let span = left.span;
                self.advance();
                let right = self.parse_bitxor()?;
                left = Expr::new(
                    ExprKind::BinOp {
                        op: BinOpKind::BitOr,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                    span,
                );
            } else {
                break;
            }
        }
        Ok(left)
    }

    /// `^` (bitwise XOR).
    fn parse_bitxor(&mut self) -> Result<Expr> {
        let mut left = self.parse_bitand()?;
        loop {
            if self.peek().kind == TokenKind::Caret {
                let span = left.span;
                self.advance();
                let right = self.parse_bitand()?;
                left = Expr::new(
                    ExprKind::BinOp {
                        op: BinOpKind::BitXor,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                    span,
                );
            } else {
                break;
            }
        }
        Ok(left)
    }

    /// `&` (bitwise AND).
    fn parse_bitand(&mut self) -> Result<Expr> {
        let mut left = self.parse_shift()?;
        loop {
            if self.peek().kind == TokenKind::Ampersand {
                let span = left.span;
                self.advance();
                let right = self.parse_shift()?;
                left = Expr::new(
                    ExprKind::BinOp {
                        op: BinOpKind::BitAnd,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                    span,
                );
            } else {
                break;
            }
        }
        Ok(left)
    }

    /// `<<` and `>>` (bit shifts).
    fn parse_shift(&mut self) -> Result<Expr> {
        let mut left = self.parse_additive()?;
        loop {
            match self.peek().kind {
                TokenKind::LtLt => {
                    let span = left.span;
                    self.advance();
                    let right = self.parse_additive()?;
                    left = Expr::new(
                        ExprKind::BinOp {
                            op: BinOpKind::Shl,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        span,
                    );
                }
                TokenKind::GtGt => {
                    let span = left.span;
                    self.advance();
                    let right = self.parse_additive()?;
                    left = Expr::new(
                        ExprKind::BinOp {
                            op: BinOpKind::Shr,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        span,
                    );
                }
                _ => break,
            }
        }
        Ok(left)
    }

    /// `+` and `-` (additive).
    fn parse_additive(&mut self) -> Result<Expr> {
        let mut left = self.parse_term()?;
        loop {
            match self.peek().kind {
                TokenKind::Plus => {
                    let span = left.span;
                    self.advance();
                    let right = self.parse_term()?;
                    left = Expr::new(
                        ExprKind::BinOp {
                            op: BinOpKind::Add,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        span,
                    );
                }
                TokenKind::Minus => {
                    let span = left.span;
                    self.advance();
                    let right = self.parse_term()?;
                    left = Expr::new(
                        ExprKind::BinOp {
                            op: BinOpKind::Sub,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        span,
                    );
                }
                _ => break,
            }
        }
        Ok(left)
    }

    /// `*`, `/`, `%` (multiplicative).
    fn parse_term(&mut self) -> Result<Expr> {
        let mut left = self.parse_unary()?;
        loop {
            match self.peek().kind {
                TokenKind::Star => {
                    let span = left.span;
                    self.advance();
                    let right = self.parse_unary()?;
                    left = Expr::new(
                        ExprKind::BinOp {
                            op: BinOpKind::Mul,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        span,
                    );
                }
                TokenKind::Slash => {
                    let span = left.span;
                    self.advance();
                    let right = self.parse_unary()?;
                    left = Expr::new(
                        ExprKind::BinOp {
                            op: BinOpKind::Div,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        span,
                    );
                }
                TokenKind::Percent => {
                    let span = left.span;
                    self.advance();
                    let right = self.parse_unary()?;
                    left = Expr::new(
                        ExprKind::BinOp {
                            op: BinOpKind::Mod,
                            left: Box::new(left),
                            right: Box::new(right),
                        },
                        span,
                    );
                }
                _ => break,
            }
        }
        Ok(left)
    }

    /// Unary `~` (bitwise NOT), `!` (logical NOT), `-` (negation), `await`.
    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek().kind {
            TokenKind::Tilde => {
                let span = self.peek().span;
                self.advance();
                let operand = self.parse_unary()?;
                Ok(Expr::new(
                    ExprKind::UnaryOp { op: UnaryOpKind::BitNot, operand: Box::new(operand) },
                    span,
                ))
            }
            TokenKind::Bang => {
                let span = self.peek().span;
                self.advance();
                let operand = self.parse_unary()?;
                Ok(Expr::new(
                    ExprKind::UnaryOp { op: UnaryOpKind::Not, operand: Box::new(operand) },
                    span,
                ))
            }
            TokenKind::Minus => {
                let span = self.peek().span;
                // The magnitude of `i64::MIN` is one past `i64::MAX`. The
                // lexer keeps the literal text, and the parser can form the
                // signed value only when it sees this unary negation.
                //
                // Narrow on purpose: only that one magnitude, and only when
                // nothing postfix follows it, so `-2.abs()` still parses as
                // `-(2.abs())` rather than becoming a literal with a dangling
                // method call after it.
                if matches!(self.peek_ahead(1).kind, TokenKind::Integer(ref v) if integer_magnitude(v) == Some(i64::MAX as u64 + 1))
                    && !matches!(
                        self.peek_ahead(2).kind,
                        TokenKind::Dot | TokenKind::LParen | TokenKind::LBracket
                    )
                {
                    self.advance(); // `-`
                    self.advance(); // the magnitude
                    return Ok(Expr::new(ExprKind::Integer(i64::MIN), span));
                }
                self.advance();
                let operand = self.parse_unary()?;
                Ok(Expr::new(
                    ExprKind::UnaryOp { op: UnaryOpKind::Neg, operand: Box::new(operand) },
                    span,
                ))
            }
            TokenKind::Await => {
                let span = self.peek().span;
                self.advance();
                let expr = self.parse_unary()?;
                Ok(Expr::new(ExprKind::Await { expr: Box::new(expr) }, span))
            }
            _ => self.parse_call(),
        }
    }

    /// Parse a dict literal starting after `{` has been consumed.
    /// Keys are full expressions that must evaluate to strings at runtime.
    /// Handles trailing commas and auto-inserted semicolons (multiline dicts).
    fn parse_dict_literal(&mut self, span: Span) -> Result<Expr> {
        let mut entries = Vec::new();
        loop {
            // Skip auto-inserted semicolons
            while self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
            if self.peek().kind == TokenKind::RBrace || self.peek().kind == TokenKind::Eof {
                break;
            }
            // Disable struct literals when parsing the key to prevent `TypeName {` ambiguity
            let was_allowed = self.struct_literal_allowed;
            self.struct_literal_allowed = false;
            let key = self.parse_pipe()?;
            self.struct_literal_allowed = was_allowed;
            self.expect(&TokenKind::Colon)?;
            let value = self.parse_pipe()?;
            entries.push((key, value));
            if self.peek().kind == TokenKind::Comma || self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Expr::new(ExprKind::Dict { entries }, span))
    }

    /// Parse the `{ field: expr, … }` body of a struct literal, given that the
    /// type name has already been consumed.
    fn parse_struct_literal_body(&mut self, type_name: String, span: Span) -> Result<Expr> {
        self.advance(); // consume `{`
        let mut fields = Vec::new();
        let mut base: Option<Box<Expr>> = None;
        loop {
            // Skip any auto-inserted semicolons (e.g. after the last field's value)
            while self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
            if self.peek().kind == TokenKind::RBrace || self.peek().kind == TokenKind::Eof {
                break;
            }
            // `...expr` is the copy-with base. It has to come first, because it
            // is what the named fields are overriding — reading it after them
            // would look like it wins, and it does not.
            if self.peek().kind == TokenKind::DotDotDot {
                let dspan = self.peek().span;
                if base.is_some() {
                    return Err(JadeError::UnexpectedToken {
                        expected: "a field name; a class literal copies at most one `...` base"
                            .to_string(),
                        got: "a second `...`".to_string(),
                        span: dspan,
                    });
                }
                if !fields.is_empty() {
                    return Err(JadeError::UnexpectedToken {
                        expected: "a field name; `...` comes first, before the fields that \
                                   override it"
                            .to_string(),
                        got: "`...`".to_string(),
                        span: dspan,
                    });
                }
                self.advance(); // consume `...`
                base = Some(Box::new(self.parse_pipe()?));
                if self.peek().kind == TokenKind::Comma || self.peek().kind == TokenKind::Semicolon
                {
                    self.advance();
                }
                continue;
            }
            let field_name = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon)?;
            let value = self.parse_pipe()?;
            fields.push((field_name, value));
            // Allow a trailing comma or semicolon after each field value
            if self.peek().kind == TokenKind::Comma || self.peek().kind == TokenKind::Semicolon {
                self.advance();
            }
        }
        self.expect(&TokenKind::RBrace)?;
        let fields = fields.into_iter().map(|(name, value)| (name, value, false)).collect();
        Ok(Expr::new(ExprKind::StructLiteral { type_name, base, fields, given: Vec::new() }, span))
    }

    /// Parse a primary expression, then handle any trailing `.field` or `(args)` postfix.
    /// This naturally chains: `p.method(arg)` → FieldAccess then Call.
    /// Finish a postfix prompt dereference (`obj.(?field)` / `obj~>field`) after
    /// the operator and its `?` have been consumed.  Reads the field name and
    /// closes the parenthesis for the `.(?…)` form.
    ///
    /// A trailing `|> …` is deliberately *not* read here. It sits outside the
    /// parens (`obj.(?p) |> int`), so `parse_pipe` picks it up as an ordinary
    /// stage over this expression, and a postfix deref pipes exactly like a
    /// prefix one.
    fn finish_postfix_deref(
        &mut self,
        object: Expr,
        style: DerefStyle,
        span: Span,
    ) -> Result<Expr> {
        let field = self.expect_ident("prompt field name")?;
        if style == DerefStyle::DotParen {
            self.expect(&TokenKind::RParen)?;
        }
        let target = Expr::new(ExprKind::FieldAccess { object: Box::new(object), field }, span);
        Ok(Expr::new(
            ExprKind::PromptDeref { expr: Box::new(target), style, output_type: None },
            span,
        ))
    }

    fn parse_call(&mut self) -> Result<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.peek().kind == TokenKind::LParen {
                let span = expr.span;
                self.advance(); // consume `(`
                let mut args = Vec::new();
                let mut kwargs = Vec::new();
                if self.peek().kind != TokenKind::RParen {
                    loop {
                        // Look-ahead: `Ident =` (single `=`, not `==`) means keyword arg.
                        let kw = if let TokenKind::Identifier(kname) = self.peek().kind.clone() {
                            if self.peek_ahead(1).kind == TokenKind::Equals {
                                self.advance(); // consume ident
                                self.advance(); // consume `=`
                                Some(kname)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let val = self.parse_pipe()?;
                        match kw {
                            None => args.push(val),
                            Some(k) => kwargs.push((k, val)),
                        }
                        if self.peek().kind == TokenKind::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokenKind::RParen)?;
                expr = Expr::new(ExprKind::Call { callee: Box::new(expr), args, kwargs }, span);
            } else if self.peek().kind == TokenKind::Dot
                && self.peek_ahead(1).kind == TokenKind::LParen
                && self.peek_ahead(2).kind == TokenKind::Question
            {
                // `obj.(?field)` — postfix prompt dereference. The `?` sits next to
                // the field it actually applies to, rather than back at the head
                // of the chain (C's `p->x` vs `(*p).x`).
                let span = expr.span;
                self.advance(); // consume `.`
                self.advance(); // consume `(`
                self.advance(); // consume `?`
                expr = self.finish_postfix_deref(expr, DerefStyle::DotParen, span)?;
            } else if self.peek().kind == TokenKind::Dot {
                let span = expr.span;
                self.advance(); // consume `.`
                let mut field = self.expect_ident("field name")?;
                // `shapes.Account::new`: a member of an imported class.
                if self.peek().kind == TokenKind::ColonColon
                    && matches!(self.peek_ahead(1).kind, TokenKind::Identifier(_))
                {
                    self.advance(); // consume `::`
                    let member = self.expect_ident("class member name")?;
                    field = format!("{field}::{member}");
                }
                expr = Expr::new(ExprKind::FieldAccess { object: Box::new(expr), field }, span);
            } else if self.peek().kind == TokenKind::TildeGt {
                // `obj~>field` — terse spelling of `obj.?field`.
                let span = expr.span;
                self.advance(); // consume `~>`
                expr = self.finish_postfix_deref(expr, DerefStyle::Squiggly, span)?;
            } else if self.peek().kind == TokenKind::LBracket {
                let span = expr.span;
                self.advance(); // consume `[`
                let index = self.parse_pipe()?;
                self.expect(&TokenKind::RBracket)?;
                expr = Expr::new(
                    ExprKind::Index { object: Box::new(expr), index: Box::new(index) },
                    span,
                );
            } else {
                break;
            }
        }
        Ok(expr)
    }

    /// Parse a primary: literal, identifier, or parenthesized expression.
    fn parse_primary(&mut self) -> Result<Expr> {
        let token = self.peek().clone();
        match token.kind {
            TokenKind::Integer(value) => {
                self.advance();
                let value = integer_magnitude(&value)
                    .and_then(|magnitude| i64::try_from(magnitude).ok())
                    .ok_or(JadeError::LiteralOverflow { span: token.span })?;
                Ok(Expr::new(ExprKind::Integer(value), token.span))
            }
            TokenKind::Float(value) => {
                self.advance();
                Ok(Expr::new(ExprKind::Float(value), token.span))
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::new(ExprKind::Bool(true), token.span))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::new(ExprKind::Bool(false), token.span))
            }
            TokenKind::Str(ref value) => {
                let value = value.clone();
                self.advance();
                Ok(Expr::new(ExprKind::Str(value), token.span))
            }
            TokenKind::FStr(raw_parts) => {
                let span = token.span;
                self.advance();
                let mut parts = Vec::with_capacity(raw_parts.len());
                for part in raw_parts {
                    match part {
                        RawFStrPart::Literal(s) => parts.push(FStrPart::Literal(s)),
                        RawFStrPart::Expr(src) => {
                            let expr = Self::parse_fstr_expr(&src, span, self.fn_depth)?;
                            parts.push(FStrPart::Expr(expr));
                        }
                    }
                }
                Ok(Expr::new(ExprKind::FStr { parts }, span))
            }
            TokenKind::Identifier(ref name) => {
                let name = name.clone();
                self.advance();
                // `TypeName { field: expr, … }` — plain struct literal.
                if self.struct_literal_allowed && self.peek().kind == TokenKind::LBrace {
                    return self.parse_struct_literal_body(name, token.span);
                }
                // `ns.TypeName { field: expr, … }` — namespace-qualified struct literal.
                // Requires: `.` then `Identifier` then `{` (3-token lookahead).
                if self.struct_literal_allowed
                    && self.peek().kind == TokenKind::Dot
                    && matches!(
                        self.tokens.get(self.pos + 1).map(|t| &t.kind),
                        Some(TokenKind::Identifier(_))
                    )
                    && self.tokens.get(self.pos + 2).map(|t| &t.kind) == Some(&TokenKind::LBrace)
                {
                    self.advance(); // consume `.`
                    let type_name = self.expect_ident("class name")?;
                    let qualified = format!("{}.{}", name, type_name);
                    return self.parse_struct_literal_body(qualified, token.span);
                }
                // `Account::new` or `Dog::speak`: a class member named through
                // its class. It stays one identifier, which the checker resolves.
                if self.peek().kind == TokenKind::ColonColon
                    && matches!(self.peek_ahead(1).kind, TokenKind::Identifier(_))
                {
                    self.advance(); // consume `::`
                    let member = self.expect_ident("class member name")?;
                    return Ok(Expr::new(
                        ExprKind::Identifier(format!("{name}::{member}")),
                        token.span,
                    ));
                }
                Ok(Expr::new(ExprKind::Identifier(name), token.span))
            }
            TokenKind::LParen => {
                self.advance(); // consume `(`
                let expr = self.parse_pipe()?;
                self.expect(&TokenKind::RParen)?;
                Ok(expr)
            }
            TokenKind::LBracket => {
                let span = token.span;
                self.advance(); // consume `[`
                self.parse_array_literal(span)
            }
            TokenKind::LBrace => {
                let span = token.span;
                self.advance(); // consume `{`
                self.parse_dict_literal(span)
            }
            TokenKind::Question => {
                let span = token.span;
                self.advance(); // consume `?`
                // Parse the target expression: supports ?name, ?arr[i], etc.
                let expr = self.parse_call()?;
                // Field access is deliberately excluded: `?obj.field` reads as if
                // the `?` applied to `obj`, when it actually applies to `field`.
                // The postfix forms `obj.(?field)` / `obj~>field` say it properly.
                if let Expr { kind: ExprKind::FieldAccess { field, .. }, span: fspan, .. } = &expr {
                    return Err(JadeError::PrefixDerefOnField {
                        field: field.clone(),
                        span: *fspan,
                    });
                }
                // A `?` heads a pipe: it starts a reply and hands its pieces
                // on as they come. One inside another's operand, `??p` or
                // `?(?a + " and " + ?b)`, would wait for whole replies and send
                // them back as a new prompt, which is no pipe. Combining
                // replies is a pipe fn's job; a reply named first, `let r = ?p`,
                // is text and may go into a prompt.
                if let Some(inner) = crate::ir::first_prompt_deref(&expr) {
                    return Err(JadeError::DoubleDeref { span: inner });
                }
                // A trailing `|> …` is left for `parse_pipe`, so `?p |> f`
                // is a pipe over the reply like any other.
                Ok(Expr::new(
                    ExprKind::PromptDeref {
                        expr: Box::new(expr),
                        style: DerefStyle::Prefix,
                        output_type: None,
                    },
                    span,
                ))
            }
            // Closures were removed in 2.0.1; say so rather than "expected
            // expression", which would explain nothing to someone porting code.
            TokenKind::Pipe | TokenKind::PipePipe => {
                Err(JadeError::ClosureRemoved { span: token.span })
            }
            // ── Prompt literal as expression: `prompt <expr>` ────────────────
            // Allows `let p = prompt "text"` inside function bodies, in addition
            // to the top-level `prompt p = "text"` declaration form.
            // Body uses parse_or (not parse_pipe) so that `?prompt "..." |> Type`
            // leaves the `|>` for the enclosing `?` typed-deref handler to consume.
            TokenKind::Prompt => {
                let span = token.span;
                self.advance(); // consume `prompt`
                let body = self.parse_or()?;
                Ok(Expr::new(ExprKind::PromptLiteral { body: Box::new(body) }, span))
            }
            // Implicit self: `.field` desugars to `self.field` inside method bodies.
            TokenKind::Dot => {
                let span = token.span;
                self.advance(); // consume `.`
                let field = self.expect_ident("field name")?;
                let self_expr = Expr::new(ExprKind::Identifier("self".to_string()), span);
                Ok(Expr::new(ExprKind::FieldAccess { object: Box::new(self_expr), field }, span))
            }
            TokenKind::Eof => Err(JadeError::UnexpectedEof { span: token.span }),
            _ => Err(JadeError::UnexpectedToken {
                expected: "expression".to_string(),
                got: token_kind_desc(&token.kind),
                span: token.span,
            }),
        }
    }
}
