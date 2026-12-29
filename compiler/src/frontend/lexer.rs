/// The magnitude of the smallest Jade integer, `i64::MIN`: 2^63, one past
/// `i64::MAX`. Jade integers are full 64-bit, as design decision 8 in
/// `design/v2-static-values.md` settles. The magnitude does not fit an `i64`,
/// so the lexer carries it as this marker, `i64::MIN` itself, and only
/// `parser::parse_unary` accepts it, when it is negated.
pub const NEGATED_INT_MIN: i64 = i64::MIN;

use super::error::{JadeError, Result, Span};

/// Purpose: This function bounds an integer literal's magnitude, decimal or hex.
///
/// The bound is one *past* `i64::MAX`, not `i64::MAX`. A literal is lexed
/// without its sign, since `-` is a separate token the parser applies, and the
/// range is asymmetric, so the magnitude of the smallest integer, `i64::MIN`, is
/// 2^63, one more than `i64::MAX`. So 2^63 is lexed, as the `NEGATED_INT_MIN`
/// marker, and `parse_unary` folds it into `i64::MIN` when it is negated.
/// Anywhere else it is refused, by `parse_primary`.
///
/// Inputs:
/// - `magnitude`: the digits read as a u64, or `None` when they do not fit one.
/// - `span`: where the literal starts.
///
/// Outputs: the literal's value, or `LiteralOverflow`.
fn int_literal(magnitude: Option<u64>, span: Span) -> Result<i64> {
    match magnitude {
        Some(v) if v <= i64::MAX as u64 => Ok(v as i64),
        Some(v) if v == i64::MAX as u64 + 1 => Ok(NEGATED_INT_MIN),
        _ => Err(JadeError::LiteralOverflow { span }),
    }
}

/// A raw part of an f-string as produced by the lexer.
/// The `Expr` variant holds the raw source text inside `{…}` — it is
/// parsed into an `Expr` node later by the parser.
#[derive(Debug, Clone, PartialEq)]
pub enum RawFStrPart {
    Literal(String),
    Expr(String),
}

/// Every kind of token the lexer can produce.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Literals
    Integer(i64),
    Float(f64),
    Str(String),
    /// An interpolated string: `f"…"` or `f"""…"""`.
    FStr(Vec<RawFStrPart>),

    // Identifiers and keywords
    Identifier(String),
    Let,
    Const,
    Fn,
    Return,
    If,
    Elif,
    Else,
    While,
    For,
    In,
    /// `is`, which tests a value's class: `a is Dog`.
    Is,
    Break,
    Continue,
    Struct,
    Extend,
    /// `class`, which replaced `struct` and `extend` in 2.0.1.
    Class,
    /// Reserved only so a removed `interface` block gets an error that names
    /// the removal. Nothing parses it; see `JadeError::InterfaceRemoved`.
    Interface,
    Prompt,
    /// `grammar`, which declares a grammar: `grammar Name = gbnf.compile("...")`.
    Grammar,
    Use,
    True,
    False,
    Raise,
    Try,
    Catch,
    Async,
    Await,
    Yield,
    From,
    As,

    // Prompt dereference operator
    Question,
    // Postfix prompt dereference: `obj~>field` ≡ `obj.(?field)`
    TildeGt,

    // Decorator prefix
    At,

    // Arithmetic operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,

    // Bitwise operators
    Ampersand,
    Pipe,
    Caret,
    Tilde,
    LtLt,
    GtGt,

    // Logical operators
    AmpAmp,
    PipePipe,

    // Pipe operator
    PipeGt,
    Bang,

    // Comparison operators
    EqEq,
    BangEq,
    Lt,
    Gt,
    LtEq,
    GtEq,

    // Assignment
    Equals,

    // Punctuation
    Comma,
    Semicolon,
    Dot,
    /// `...`, the base of a copy-with struct literal: `Config { ...c, port: 9090 }`.
    DotDotDot,
    Colon,
    ColonColon,

    // Grouping
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,

    // End of file sentinel
    Eof,
}

/// Returns a concise, human-readable description of a token kind.
/// Used in parser error messages so users see `` `{` `` instead of `LBrace`.
pub fn token_kind_desc(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Integer(n) => format!("`{}`", n),
        TokenKind::Float(f) => format!("`{}`", f),
        TokenKind::Str(_) => "string literal".to_string(),
        TokenKind::FStr(_) => "f-string".to_string(),
        TokenKind::Identifier(s) => format!("`{}`", s),
        TokenKind::Let => "`let`".to_string(),
        TokenKind::Const => "`const`".to_string(),
        TokenKind::Fn => "`fn`".to_string(),
        TokenKind::Return => "`return`".to_string(),
        TokenKind::If => "`if`".to_string(),
        TokenKind::Elif => "`elif`".to_string(),
        TokenKind::Else => "`else`".to_string(),
        TokenKind::While => "`while`".to_string(),
        TokenKind::For => "`for`".to_string(),
        TokenKind::In => "`in`".to_string(),
        TokenKind::Break => "`break`".to_string(),
        TokenKind::Continue => "`continue`".to_string(),
        TokenKind::Struct => "`struct`".to_string(),
        TokenKind::Extend => "`extend`".to_string(),
        TokenKind::Class => "`class`".to_string(),
        TokenKind::Is => "`is`".to_string(),
        TokenKind::Interface => "`interface`".to_string(),
        TokenKind::Prompt => "`prompt`".to_string(),
        TokenKind::Grammar => "`grammar`".to_string(),
        TokenKind::Use => "`use`".to_string(),
        TokenKind::True => "`true`".to_string(),
        TokenKind::False => "`false`".to_string(),
        TokenKind::Raise => "`raise`".to_string(),
        TokenKind::Try => "`try`".to_string(),
        TokenKind::Catch => "`catch`".to_string(),
        TokenKind::Async => "`async`".to_string(),
        TokenKind::Await => "`await`".to_string(),
        TokenKind::Yield => "`yield`".to_string(),
        TokenKind::From => "`from`".to_string(),
        TokenKind::As => "`as`".to_string(),
        TokenKind::Question => "`?`".to_string(),
        TokenKind::TildeGt => "`~>`".to_string(),
        TokenKind::At => "`@`".to_string(),
        TokenKind::Plus => "`+`".to_string(),
        TokenKind::Minus => "`-`".to_string(),
        TokenKind::Star => "`*`".to_string(),
        TokenKind::Slash => "`/`".to_string(),
        TokenKind::Percent => "`%`".to_string(),
        TokenKind::Ampersand => "`&`".to_string(),
        TokenKind::Pipe => "`|`".to_string(),
        TokenKind::Caret => "`^`".to_string(),
        TokenKind::Tilde => "`~`".to_string(),
        TokenKind::LtLt => "`<<`".to_string(),
        TokenKind::GtGt => "`>>`".to_string(),
        TokenKind::AmpAmp => "`&&`".to_string(),
        TokenKind::PipePipe => "`||`".to_string(),
        TokenKind::PipeGt => "`|>`".to_string(),
        TokenKind::Bang => "`!`".to_string(),
        TokenKind::EqEq => "`==`".to_string(),
        TokenKind::BangEq => "`!=`".to_string(),
        TokenKind::Lt => "`<`".to_string(),
        TokenKind::Gt => "`>`".to_string(),
        TokenKind::LtEq => "`<=`".to_string(),
        TokenKind::GtEq => "`>=`".to_string(),
        TokenKind::Equals => "`=`".to_string(),
        TokenKind::Comma => "`,`".to_string(),
        TokenKind::Semicolon => "`;`".to_string(),
        TokenKind::Dot => "`.`".to_string(),
        TokenKind::DotDotDot => "`...`".to_string(),
        TokenKind::Colon => "`:`".to_string(),
        TokenKind::ColonColon => "`::`".to_string(),
        TokenKind::LParen => "`(`".to_string(),
        TokenKind::RParen => "`)`".to_string(),
        TokenKind::LBrace => "`{`".to_string(),
        TokenKind::RBrace => "`}`".to_string(),
        TokenKind::LBracket => "`[`".to_string(),
        TokenKind::RBracket => "`]`".to_string(),
        TokenKind::Eof => "end of file".to_string(),
    }
}

/// A token: a kind plus the source position where it starts.
#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Returns true if this token kind triggers auto-semicolon insertion
/// when it appears at the end of a line.
fn is_line_terminator(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Integer(_)
            | TokenKind::Float(_)
            | TokenKind::Str(_)
            | TokenKind::FStr(_)
            | TokenKind::Identifier(_)
            | TokenKind::True
            | TokenKind::False
            | TokenKind::RParen
            // RBrace triggers semicolons so struct literals (`let p = Point { … }`)
            // on their own line terminate the statement correctly. The parser handles
            // `} else {` by consuming the inserted semicolon before checking for `else`.
            | TokenKind::RBrace
            // RBracket triggers semicolons after index expressions: `s[0]` at end of line.
            | TokenKind::RBracket
    )
}

/// Scan the content of a plain string after the opening quote(s) have been consumed.
/// `quote` is either `'"'` or `'\''`.  Advances `i`, `col`, and `line` in-place.
/// Where the lexer is, and where the literal it is reading began.
///
/// The two string scanners took the same seven parameters — a cursor triple to
/// advance, the position the quote opened at for the error message, and the
/// quote's own shape. Passing them as one value is what they always were.
struct StrScan<'a> {
    chars: &'a [char],
    i: &'a mut usize,
    col: &'a mut usize,
    line: &'a mut usize,
    /// Where the opening quote was, so an unterminated literal is reported
    /// there rather than at the end of the file.
    start_line: usize,
    start_col: usize,
    triple: bool,
    quote: char,
}

fn scan_str_content(sc: StrScan<'_>) -> Result<String> {
    let StrScan { chars, i, col, line, start_line, start_col, triple, quote } = sc;
    let mut content = String::new();
    loop {
        if *i >= chars.len() {
            return Err(JadeError::UnterminatedString {
                span: Span { line: start_line, col: start_col },
            });
        }
        // Closing-quote detection
        if triple {
            if chars.get(*i) == Some(&quote)
                && chars.get(*i + 1) == Some(&quote)
                && chars.get(*i + 2) == Some(&quote)
            {
                *col += 3;
                *i += 3;
                break;
            }
        } else if chars[*i] == quote {
            *col += 1;
            *i += 1;
            break;
        }
        match chars[*i] {
            '\\' => {
                *i += 1;
                *col += 1;
                if *i >= chars.len() {
                    return Err(JadeError::UnterminatedString {
                        span: Span { line: start_line, col: start_col },
                    });
                }
                let esc = chars[*i];
                if esc == quote {
                    content.push(quote);
                    *i += 1;
                    *col += 1;
                } else {
                    match esc {
                        '\\' => {
                            content.push('\\');
                            *i += 1;
                            *col += 1;
                        }
                        'n' => {
                            content.push('\n');
                            *i += 1;
                            *col += 1;
                        }
                        't' => {
                            content.push('\t');
                            *i += 1;
                            *col += 1;
                        }
                        'r' => {
                            content.push('\r');
                            *i += 1;
                            *col += 1;
                        }
                        other => {
                            return Err(JadeError::UnexpectedChar {
                                ch: other,
                                span: Span { line: *line, col: *col },
                            });
                        }
                    }
                }
            }
            '\n' => {
                content.push('\n');
                *line += 1;
                *col = 1;
                *i += 1;
            }
            ch => {
                content.push(ch);
                *col += 1;
                *i += 1;
            }
        }
    }
    Ok(content)
}

/// Scan the content of an f-string after the opening quote(s) have been consumed.
/// `quote` is either `'"'` or `'\''`.  Returns the raw parts (literal segments and
/// expression source texts).  Advances `i`, `col`, and `line` in-place.
fn scan_fstr_content(sc: StrScan<'_>) -> Result<Vec<RawFStrPart>> {
    let StrScan { chars, i, col, line, start_line, start_col, triple, quote } = sc;
    let mut parts: Vec<RawFStrPart> = Vec::new();
    let mut literal = String::new();
    loop {
        if *i >= chars.len() {
            return Err(JadeError::UnterminatedString {
                span: Span { line: start_line, col: start_col },
            });
        }
        // Closing-quote detection
        if triple {
            if chars.get(*i) == Some(&quote)
                && chars.get(*i + 1) == Some(&quote)
                && chars.get(*i + 2) == Some(&quote)
            {
                *col += 3;
                *i += 3;
                break;
            }
        } else if chars[*i] == quote {
            *col += 1;
            *i += 1;
            break;
        }
        match chars[*i] {
            '{' => {
                // Flush accumulated literal segment
                if !literal.is_empty() {
                    parts.push(RawFStrPart::Literal(std::mem::take(&mut literal)));
                }
                *col += 1;
                *i += 1; // consume '{'
                // Scan expression source until the matching '}'
                let mut expr_src = String::new();
                let mut depth = 1usize;
                loop {
                    if *i >= chars.len() {
                        return Err(JadeError::UnterminatedString {
                            span: Span { line: start_line, col: start_col },
                        });
                    }
                    match chars[*i] {
                        '{' => {
                            depth += 1;
                            expr_src.push('{');
                            *col += 1;
                            *i += 1;
                        }
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                *col += 1;
                                *i += 1;
                                break;
                            }
                            expr_src.push('}');
                            *col += 1;
                            *i += 1;
                        }
                        '\n' => {
                            expr_src.push('\n');
                            *line += 1;
                            *col = 1;
                            *i += 1;
                        }
                        c => {
                            expr_src.push(c);
                            *col += 1;
                            *i += 1;
                        }
                    }
                }
                parts.push(RawFStrPart::Expr(expr_src));
            }
            '\\' => {
                *i += 1;
                *col += 1;
                if *i >= chars.len() {
                    return Err(JadeError::UnterminatedString {
                        span: Span { line: start_line, col: start_col },
                    });
                }
                let esc = chars[*i];
                if esc == quote {
                    literal.push(quote);
                    *i += 1;
                    *col += 1;
                } else {
                    match esc {
                        '\\' => {
                            literal.push('\\');
                            *i += 1;
                            *col += 1;
                        }
                        'n' => {
                            literal.push('\n');
                            *i += 1;
                            *col += 1;
                        }
                        't' => {
                            literal.push('\t');
                            *i += 1;
                            *col += 1;
                        }
                        'r' => {
                            literal.push('\r');
                            *i += 1;
                            *col += 1;
                        }
                        '{' => {
                            literal.push('{');
                            *i += 1;
                            *col += 1;
                        }
                        '}' => {
                            literal.push('}');
                            *i += 1;
                            *col += 1;
                        }
                        other => {
                            return Err(JadeError::UnexpectedChar {
                                ch: other,
                                span: Span { line: *line, col: *col },
                            });
                        }
                    }
                }
            }
            '\n' => {
                literal.push('\n');
                *line += 1;
                *col = 1;
                *i += 1;
            }
            ch => {
                literal.push(ch);
                *col += 1;
                *i += 1;
            }
        }
    }
    if !literal.is_empty() {
        parts.push(RawFStrPart::Literal(literal));
    }
    Ok(parts)
}

/// Tokenize Jade source into a flat Vec of tokens.
/// Semicolons are auto-inserted — the parser never sees raw newlines.
pub fn tokenize(source: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens: Vec<Token> = Vec::new();
    let mut i = 0;
    let mut line = 1usize;
    let mut col = 1usize;
    // Track open ( and [ depth: semicolons are never inserted inside them so that
    // multi-line argument lists (e.g. join(\n  f(),\n  g()\n)) parse correctly.
    let mut bracket_depth: i32 = 0;

    while i < chars.len() {
        let ch = chars[i];

        match ch {
            // Newline: possibly insert a semicolon, then advance to next line
            '\n' => {
                if bracket_depth == 0
                    && let Some(last) = tokens.last()
                    && is_line_terminator(&last.kind)
                {
                    tokens.push(Token { kind: TokenKind::Semicolon, span: Span { line, col } });
                }
                line += 1;
                col = 1;
                i += 1;
            }

            // Skip other whitespace
            ' ' | '\t' | '\r' => {
                col += 1;
                i += 1;
            }

            // String literals: "..." / """...""" or '...' / '''...'''
            '"' | '\'' => {
                let quote = ch;
                let start_col = col;
                let start_line = line;
                let triple = chars.get(i + 1) == Some(&quote) && chars.get(i + 2) == Some(&quote);
                if triple {
                    col += 3;
                    i += 3;
                } else {
                    col += 1;
                    i += 1;
                }
                let content = scan_str_content(StrScan {
                    chars: &chars,
                    i: &mut i,
                    col: &mut col,
                    line: &mut line,
                    start_line,
                    start_col,
                    triple,
                    quote,
                })?;
                tokens.push(Token {
                    kind: TokenKind::Str(content),
                    span: Span { line: start_line, col: start_col },
                });
            }

            // A hex integer: `0x` or `0X`, then hex digits, such as `0x1f`. Like
            // a decimal literal it is an int, refused past `i64::MAX`.
            '0' if matches!(chars.get(i + 1), Some('x' | 'X')) => {
                let start_col = col;
                let span = Span { line, col: start_col };
                i += 2;
                col += 2;
                let mut digits = String::new();
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    if !chars[i].is_ascii_hexdigit() {
                        return Err(JadeError::BadHexLiteral {
                            reason: format!(
                                "{:?} is not a hex digit; a hex literal uses 0-9 and a-f, such as 0x1f",
                                chars[i]
                            ),
                            span,
                        });
                    }
                    digits.push(chars[i]);
                    i += 1;
                    col += 1;
                }
                if digits.is_empty() {
                    return Err(JadeError::BadHexLiteral {
                        reason: "a hex literal needs a digit after 0x, such as 0x1f".to_string(),
                        span,
                    });
                }
                let value = int_literal(u64::from_str_radix(&digits, 16).ok(), span)?;
                tokens.push(Token { kind: TokenKind::Integer(value), span });
            }

            // Integer and float literals
            '0'..='9' => {
                let start_col = col;
                let mut num_str = String::new();
                while i < chars.len() && chars[i].is_ascii_digit() {
                    num_str.push(chars[i]);
                    i += 1;
                    col += 1;
                }
                // If followed by '.' and then a digit, parse as float
                if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                    num_str.push('.');
                    i += 1;
                    col += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        num_str.push(chars[i]);
                        i += 1;
                        col += 1;
                    }
                    let value: f64 = num_str.parse().map_err(|_| JadeError::LiteralOverflow {
                        span: Span { line, col: start_col },
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::Float(value),
                        span: Span { line, col: start_col },
                    });
                } else {
                    let span = Span { line, col: start_col };
                    let value = int_literal(num_str.parse::<u64>().ok(), span)?;
                    tokens.push(Token {
                        kind: TokenKind::Integer(value),
                        span: Span { line, col: start_col },
                    });
                }
            }

            // Identifiers and keywords
            'a'..='z' | 'A'..='Z' | '_' => {
                let start_col = col;
                let mut name = String::new();
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    name.push(chars[i]);
                    i += 1;
                    col += 1;
                }
                let kind = match name.as_str() {
                    "let" => TokenKind::Let,
                    "const" => TokenKind::Const,
                    "fn" => TokenKind::Fn,
                    "return" => TokenKind::Return,
                    "if" => TokenKind::If,
                    "elif" => TokenKind::Elif,
                    "else" => TokenKind::Else,
                    "while" => TokenKind::While,
                    "for" => TokenKind::For,
                    "in" => TokenKind::In,
                    "is" => TokenKind::Is,
                    "break" => TokenKind::Break,
                    "continue" => TokenKind::Continue,
                    "struct" => TokenKind::Struct,
                    "extend" => TokenKind::Extend,
                    "class" => TokenKind::Class,
                    "interface" => TokenKind::Interface,
                    "prompt" => TokenKind::Prompt,
                    "grammar" => TokenKind::Grammar,
                    "use" => TokenKind::Use,
                    "raise" => TokenKind::Raise,
                    "try" => TokenKind::Try,
                    "catch" => TokenKind::Catch,
                    "async" => TokenKind::Async,
                    "await" => TokenKind::Await,
                    "yield" => TokenKind::Yield,
                    "from" => TokenKind::From,
                    "as" => TokenKind::As,
                    "true" => TokenKind::True,
                    "false" => TokenKind::False,
                    "and" => TokenKind::AmpAmp,
                    "or" => TokenKind::PipePipe,
                    "not" => TokenKind::Bang,
                    // f-string: `f"…"` / `f"""…"""` or `f'…'` / `f'''…'''`
                    "f" if matches!(chars.get(i), Some(&'"') | Some(&'\'')) => {
                        let quote = chars[i];
                        let start_line = line;
                        let triple =
                            chars.get(i + 1) == Some(&quote) && chars.get(i + 2) == Some(&quote);
                        if triple {
                            col += 3;
                            i += 3;
                        } else {
                            col += 1;
                            i += 1;
                        }
                        let parts = scan_fstr_content(StrScan {
                            chars: &chars,
                            i: &mut i,
                            col: &mut col,
                            line: &mut line,
                            start_line,
                            start_col,
                            triple,
                            quote,
                        })?;
                        TokenKind::FStr(parts)
                    }
                    _ => TokenKind::Identifier(name),
                };
                tokens.push(Token { kind, span: Span { line, col: start_col } });
            }

            // Unambiguous single-character tokens
            '+' => {
                tokens.push(Token { kind: TokenKind::Plus, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            '-' => {
                tokens.push(Token { kind: TokenKind::Minus, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            '*' => {
                tokens.push(Token { kind: TokenKind::Star, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            // `/` or `//` (line comment)
            '/' => {
                if i + 1 < chars.len() && chars[i + 1] == '/' {
                    // Skip everything until the end of the line
                    while i < chars.len() && chars[i] != '\n' {
                        i += 1;
                    }
                } else {
                    tokens.push(Token { kind: TokenKind::Slash, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }
            '%' => {
                tokens.push(Token { kind: TokenKind::Percent, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            // `~` (bitwise NOT) or `~>` (postfix prompt dereference)
            '~' => {
                if i + 1 < chars.len() && chars[i + 1] == '>' {
                    tokens.push(Token { kind: TokenKind::TildeGt, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Tilde, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }
            '^' => {
                tokens.push(Token { kind: TokenKind::Caret, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            '(' => {
                tokens.push(Token { kind: TokenKind::LParen, span: Span { line, col } });
                bracket_depth += 1;
                col += 1;
                i += 1;
            }
            ')' => {
                tokens.push(Token { kind: TokenKind::RParen, span: Span { line, col } });
                bracket_depth -= 1;
                col += 1;
                i += 1;
            }
            '{' => {
                tokens.push(Token { kind: TokenKind::LBrace, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            '}' => {
                tokens.push(Token { kind: TokenKind::RBrace, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            '[' => {
                tokens.push(Token { kind: TokenKind::LBracket, span: Span { line, col } });
                bracket_depth += 1;
                col += 1;
                i += 1;
            }
            ']' => {
                tokens.push(Token { kind: TokenKind::RBracket, span: Span { line, col } });
                bracket_depth -= 1;
                col += 1;
                i += 1;
            }
            ',' => {
                tokens.push(Token { kind: TokenKind::Comma, span: Span { line, col } });
                col += 1;
                i += 1;
            }
            '.' => {
                // `...` is the copy-with base marker. Only the three-dot run is
                // special; `..` has no meaning, so it lexes as two dots and the
                // parser reports what it expected.
                if i + 2 < chars.len() && chars[i + 1] == '.' && chars[i + 2] == '.' {
                    tokens.push(Token { kind: TokenKind::DotDotDot, span: Span { line, col } });
                    col += 3;
                    i += 3;
                } else {
                    tokens.push(Token { kind: TokenKind::Dot, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }
            ':' => {
                if i + 1 < chars.len() && chars[i + 1] == ':' {
                    tokens.push(Token { kind: TokenKind::ColonColon, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Colon, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }

            // `&` or `&&`
            '&' => {
                if i + 1 < chars.len() && chars[i + 1] == '&' {
                    tokens.push(Token { kind: TokenKind::AmpAmp, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Ampersand, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }

            // `|`, `||`, or `|>`
            '|' => {
                if i + 1 < chars.len() && chars[i + 1] == '|' {
                    tokens.push(Token { kind: TokenKind::PipePipe, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else if i + 1 < chars.len() && chars[i + 1] == '>' {
                    tokens.push(Token { kind: TokenKind::PipeGt, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Pipe, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }

            // `=` or `==`
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token { kind: TokenKind::EqEq, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Equals, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }

            // `!` or `!=`
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token { kind: TokenKind::BangEq, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Bang, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }

            // `<`, `<<`, or `<=`
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '<' {
                    tokens.push(Token { kind: TokenKind::LtLt, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token { kind: TokenKind::LtEq, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Lt, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }

            // `>`, `>>`, or `>=`
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '>' {
                    tokens.push(Token { kind: TokenKind::GtGt, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(Token { kind: TokenKind::GtEq, span: Span { line, col } });
                    col += 2;
                    i += 2;
                } else {
                    tokens.push(Token { kind: TokenKind::Gt, span: Span { line, col } });
                    col += 1;
                    i += 1;
                }
            }

            // `?` — prompt dereference operator
            '?' => {
                tokens.push(Token { kind: TokenKind::Question, span: Span { line, col } });
                col += 1;
                i += 1;
            }

            // `@` — decorator prefix
            '@' => {
                tokens.push(Token { kind: TokenKind::At, span: Span { line, col } });
                col += 1;
                i += 1;
            }

            // Anything else is an error
            _ => {
                return Err(JadeError::UnexpectedChar { ch, span: Span { line, col } });
            }
        }
    }

    // Apply semicolon insertion for the final line (no trailing newline case)
    if bracket_depth == 0
        && let Some(last) = tokens.last()
        && is_line_terminator(&last.kind)
    {
        tokens.push(Token { kind: TokenKind::Semicolon, span: Span { line, col } });
    }

    tokens.push(Token { kind: TokenKind::Eof, span: Span { line, col } });

    Ok(tokens)
}
