//! `std::gbnf`: compiling a GBNF grammar into a byte automaton.
//!
//! `grammar YesNo = gbnf.compile("\"yes\" | \"no\"")` is the only place a
//! program names this package. The checker calls [`compile`] on the literal, so
//! a bad grammar is a build error, and the build turns the [`Dfa`] into token
//! tables for each model the grammar is used with (`src/infer/grammar.rs`).
//!
//! GBNF is turned into one regular expression: each rule reference is replaced
//! by the rule's body, and a rule that refers to itself is unrolled
//! [`MAX_DEPTH`] levels deep, past which it matches nothing. `regex-automata`
//! then builds a DFA over bytes from it, which only accepts UTF-8.

use crate::builtins::Package;
use std::collections::{HashMap, VecDeque};

#[cfg(test)]
mod tests;

/// The package entry: `use std::gbnf`, then `gbnf.compile(...)`.
pub static GBNF_PKG: Package =
    Package { import_name: "std/gbnf", global_name: "gbnf", fns: &["compile"] };

/// How many times a rule may appear inside itself before it matches nothing.
pub const MAX_DEPTH: usize = 8;

/// The longest regular expression a grammar may unroll to, in bytes.
const MAX_REGEX_LEN: usize = 1 << 20;

/// The most states a grammar's DFA may have.
const MAX_STATES: usize = 1 << 16;

/// The most memory the NFA, the DFA, and the work of building the DFA may each
/// take, in bytes. Building stops when it is reached, so it also bounds how long
/// a grammar takes to check: a class's JSON object needs well under 1% of it.
const MAX_AUTOMATON_BYTES: usize = 4 << 20;

/// The state from which nothing the grammar allows can follow.
pub const DEAD: u32 = 0;

/// A grammar as a DFA over bytes, keeping only states from which the grammar
/// can still end: every state but [`DEAD`] can reach an accepting one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Dfa {
    /// The state after each byte: `next[state * 256 + byte]`.
    pub next: Vec<u32>,
    /// Whether the reply may end in each state.
    pub accepting: Vec<bool>,
    /// The state before the first byte.
    pub start: u32,
}

impl Dfa {
    /// Purpose: This function gives the number of states, [`DEAD`] included.
    pub fn states(&self) -> usize {
        self.accepting.len()
    }

    /// Purpose: This function reads bytes from a state.
    ///
    /// Outputs: the state after them, [`DEAD`] when the grammar rules them out.
    pub fn walk(&self, from: u32, bytes: &[u8]) -> u32 {
        let mut s = from;
        for b in bytes {
            if s == DEAD {
                break;
            }
            s = self.next[s as usize * 256 + *b as usize];
        }
        s
    }

    /// Purpose: This function says whether the grammar matches the whole text.
    pub fn matches(&self, text: &str) -> bool {
        self.accepting[self.walk(self.start, text.as_bytes()) as usize]
    }
}

/// Why a grammar does not compile, and where: `offset` counts chars from the
/// start of the GBNF text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GbnfError {
    pub offset: usize,
    pub message: String,
}

/// Purpose: This function compiles GBNF text into a DFA.
///
/// Inputs:
/// - `source`: rules written `name ::= ...` with one named `root`, or a bare
///   expression, which is the root.
///
/// Outputs: the DFA, or why the grammar does not compile.
pub fn compile(source: &str) -> Result<Dfa, GbnfError> {
    let rules = Parser::new(source).rules()?;
    let regex = Unroll::new(&rules).root()?;
    build(&regex)
}

/// One element of a sequence.
#[derive(Debug, Clone)]
enum Node {
    /// A quoted literal.
    Lit(String),
    /// `[...]` or `[^...]`: ranges of chars, inclusive.
    Class { negated: bool, ranges: Vec<(char, char)> },
    /// `.`: any char.
    Any,
    /// Another rule, by name, and where the reference is.
    Ref(String, usize),
    /// `( ... )`: alternatives.
    Group(Vec<Vec<Node>>),
    /// An element repeated `min` to `max` times; no `max` is unbounded.
    Repeat(Box<Node>, u32, Option<u32>),
}

/// A rule: its alternatives, each a sequence.
#[derive(Debug, Clone)]
struct Rule {
    alts: Vec<Vec<Node>>,
}

/// Reads GBNF text, char by char.
struct Parser {
    chars: Vec<char>,
    at: usize,
}

impl Parser {
    fn new(source: &str) -> Self {
        Parser { chars: source.chars().collect(), at: 0 }
    }

    fn fail<T>(&self, at: usize, message: impl Into<String>) -> Result<T, GbnfError> {
        Err(GbnfError { offset: at, message: message.into() })
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    /// Purpose: This function skips white space and `#` comments.
    fn skip_space(&mut self) {
        while let Some(c) = self.peek() {
            if c == '#' {
                while let Some(c) = self.peek() {
                    if c == '\n' {
                        break;
                    }
                    self.at += 1;
                }
            } else if c.is_whitespace() {
                self.at += 1;
            } else {
                break;
            }
        }
    }

    fn is_name_char(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '-' || c == '_'
    }

    /// Purpose: This function says whether a rule's head, `name ::=`, starts at
    /// the current char, and gives the name and where its `::=` ends.
    fn rule_head(&self) -> Option<(String, usize)> {
        let mut i = self.at;
        let mut name = String::new();
        while let Some(&c) = self.chars.get(i) {
            if !Self::is_name_char(c) {
                break;
            }
            name.push(c);
            i += 1;
        }
        if name.is_empty() {
            return None;
        }
        while let Some(&c) = self.chars.get(i) {
            if !c.is_whitespace() {
                break;
            }
            i += 1;
        }
        let ends = self.chars.get(i..i + 3)?;
        if ends == [':', ':', '='] { Some((name, i + 3)) } else { None }
    }

    /// Purpose: This function reads the whole text as rules, or as one bare
    /// expression when it does not start with a rule's head.
    fn rules(mut self) -> Result<HashMap<String, Rule>, GbnfError> {
        let mut rules = HashMap::new();
        self.skip_space();
        if self.rule_head().is_none() {
            let alts = self.alternatives(false)?;
            if let Some(c) = self.peek() {
                return self.fail(self.at, format!("unexpected '{c}'"));
            }
            rules.insert("root".to_string(), Rule { alts });
            return Ok(rules);
        }
        while self.peek().is_some() {
            let start = self.at;
            let Some((name, after)) = self.rule_head() else {
                return self.fail(self.at, "expected a rule, written `name ::= ...`");
            };
            self.at = after;
            let alts = self.alternatives(false)?;
            if rules.insert(name.clone(), Rule { alts }).is_some() {
                return self.fail(start, format!("the rule '{name}' is defined twice"));
            }
            self.skip_space();
        }
        if !rules.contains_key("root") {
            return self.fail(0, "the grammar has no rule named 'root'");
        }
        Ok(rules)
    }

    /// Purpose: This function reads alternatives separated by `|`, up to a
    /// `)` when `nested`, or else up to the next rule's head or the end.
    fn alternatives(&mut self, nested: bool) -> Result<Vec<Vec<Node>>, GbnfError> {
        let mut alts = vec![self.sequence(nested)?];
        while self.peek() == Some('|') {
            self.at += 1;
            alts.push(self.sequence(nested)?);
        }
        Ok(alts)
    }

    /// Purpose: This function reads one sequence of elements.
    fn sequence(&mut self, nested: bool) -> Result<Vec<Node>, GbnfError> {
        let mut seq = Vec::new();
        loop {
            self.skip_space();
            let Some(c) = self.peek() else { break };
            if c == '|' || c == ')' {
                break;
            }
            if !nested && self.rule_head().is_some() {
                break;
            }
            let node = self.element()?;
            let node = self.repetition(node)?;
            seq.push(node);
        }
        Ok(seq)
    }

    /// Purpose: This function reads one element, before any repetition.
    fn element(&mut self) -> Result<Node, GbnfError> {
        let start = self.at;
        let c = self.peek().unwrap_or('\0');
        match c {
            '"' => {
                self.at += 1;
                let mut text = String::new();
                loop {
                    match self.peek() {
                        None => return self.fail(start, "a literal is not closed with '\"'"),
                        Some('"') => {
                            self.at += 1;
                            break;
                        }
                        Some(_) => text.push(self.char_in(start)?),
                    }
                }
                Ok(Node::Lit(text))
            }
            '[' => {
                self.at += 1;
                let negated = self.peek() == Some('^');
                if negated {
                    self.at += 1;
                }
                let mut ranges = Vec::new();
                loop {
                    match self.peek() {
                        None => return self.fail(start, "a class is not closed with ']'"),
                        Some(']') => {
                            self.at += 1;
                            break;
                        }
                        Some(_) => {
                            let lo = self.char_in(start)?;
                            let mut hi = lo;
                            let is_range = self.peek() == Some('-')
                                && self.chars.get(self.at + 1).is_some_and(|c| *c != ']');
                            if is_range {
                                self.at += 1;
                                hi = self.char_in(start)?;
                            }
                            if hi < lo {
                                return self
                                    .fail(start, format!("the range {lo}-{hi} is reversed"));
                            }
                            ranges.push((lo, hi));
                        }
                    }
                }
                if ranges.is_empty() && !negated {
                    return self.fail(start, "a class matches no char");
                }
                Ok(Node::Class { negated, ranges })
            }
            '.' => {
                self.at += 1;
                Ok(Node::Any)
            }
            '(' => {
                self.at += 1;
                let alts = self.alternatives(true)?;
                self.skip_space();
                if self.peek() != Some(')') {
                    return self.fail(start, "a group is not closed with ')'");
                }
                self.at += 1;
                Ok(Node::Group(alts))
            }
            c if Self::is_name_char(c) => {
                let mut name = String::new();
                while let Some(c) = self.peek() {
                    if !Self::is_name_char(c) {
                        break;
                    }
                    name.push(c);
                    self.at += 1;
                }
                Ok(Node::Ref(name, start))
            }
            other => self.fail(start, format!("unexpected '{other}'")),
        }
    }

    /// Purpose: This function reads one char of a literal or a class, and its
    /// escape when it starts with `\`.
    fn char_in(&mut self, start: usize) -> Result<char, GbnfError> {
        let Some(c) = self.peek() else {
            return self.fail(start, "the grammar ends inside a literal or class");
        };
        self.at += 1;
        if c != '\\' {
            return Ok(c);
        }
        let escape_at = self.at - 1;
        let Some(e) = self.peek() else {
            return self.fail(escape_at, "the grammar ends inside an escape");
        };
        self.at += 1;
        let digits = match e {
            'n' => return Ok('\n'),
            'r' => return Ok('\r'),
            't' => return Ok('\t'),
            'x' => 2,
            'u' => 4,
            'U' => 8,
            '\\' | '"' | '[' | ']' | '-' | '^' => return Ok(e),
            other => return self.fail(escape_at, format!("'\\{other}' is not an escape")),
        };
        let hex: String = self.chars.iter().skip(self.at).take(digits).collect();
        self.at += hex.chars().count();
        let code = u32::from_str_radix(&hex, 16).ok().filter(|_| hex.len() == digits);
        match code.and_then(char::from_u32) {
            Some(c) => Ok(c),
            None => self.fail(escape_at, format!("'\\{e}{hex}' is not a char")),
        }
    }

    /// Purpose: This function reads a repetition after an element, if any:
    /// `*`, `+`, `?`, `{m}`, `{m,}` or `{m,n}`.
    fn repetition(&mut self, node: Node) -> Result<Node, GbnfError> {
        let (min, max) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => return self.counted(node),
            _ => return Ok(node),
        };
        self.at += 1;
        Ok(Node::Repeat(Box::new(node), min, max))
    }

    /// Purpose: This function reads `{m}`, `{m,}` or `{m,n}`.
    fn counted(&mut self, node: Node) -> Result<Node, GbnfError> {
        let start = self.at;
        let close = self.chars[start..].iter().position(|c| *c == '}');
        let Some(len) = close else {
            return self.fail(start, "a count is not closed with '}'");
        };
        let inside: String = self.chars[start + 1..start + len].iter().collect();
        self.at = start + len + 1;
        let number = |s: &str| s.trim().parse::<u32>().ok().filter(|n| *n <= 1000);
        let (min, max) = match inside.split_once(',') {
            None => {
                let n = number(&inside);
                (n, n)
            }
            Some((lo, hi)) if hi.trim().is_empty() => (number(lo), None),
            Some((lo, hi)) => match number(hi) {
                Some(h) => (number(lo), Some(h)),
                None => (None, None),
            },
        };
        let Some(min) = min else {
            return self.fail(start, format!("'{{{inside}}}' is not a count from 0 to 1000"));
        };
        if max.is_some_and(|m| m < min) {
            return self.fail(start, format!("'{{{inside}}}' counts down"));
        }
        Ok(Node::Repeat(Box::new(node), min, max))
    }
}

/// Writes the rules out as one regular expression.
struct Unroll<'a> {
    rules: &'a HashMap<String, Rule>,
    /// How deep each rule is in the rule being written.
    depth: HashMap<String, usize>,
    out: String,
}

impl<'a> Unroll<'a> {
    fn new(rules: &'a HashMap<String, Rule>) -> Self {
        Unroll { rules, depth: HashMap::new(), out: String::new() }
    }

    /// Purpose: This function writes the root rule.
    fn root(mut self) -> Result<String, GbnfError> {
        self.rule("root", 0)?;
        Ok(self.out)
    }

    fn rule(&mut self, name: &str, at: usize) -> Result<(), GbnfError> {
        let Some(rule) = self.rules.get(name) else {
            return Err(GbnfError { offset: at, message: format!("no rule is named '{name}'") });
        };
        let depth = self.depth.get(name).copied().unwrap_or(0);
        if depth >= MAX_DEPTH {
            // Deeper than this, the rule matches nothing.
            self.out.push_str("[^\\s\\S]");
            return Ok(());
        }
        self.depth.insert(name.to_string(), depth + 1);
        self.alts(&rule.alts, at)?;
        self.depth.insert(name.to_string(), depth);
        Ok(())
    }

    fn alts(&mut self, alts: &[Vec<Node>], at: usize) -> Result<(), GbnfError> {
        self.out.push_str("(?:");
        for (i, seq) in alts.iter().enumerate() {
            if i > 0 {
                self.out.push('|');
            }
            for node in seq {
                self.node(node, at)?;
            }
        }
        self.out.push(')');
        if self.out.len() > MAX_REGEX_LEN {
            let message = "the grammar is too large once its rules are written out".to_string();
            return Err(GbnfError { offset: at, message });
        }
        Ok(())
    }

    fn node(&mut self, node: &Node, at: usize) -> Result<(), GbnfError> {
        match node {
            Node::Lit(text) => {
                self.out.push_str("(?:");
                for c in text.chars() {
                    push_char(&mut self.out, c);
                }
                self.out.push(')');
            }
            Node::Class { negated, ranges } => {
                self.out.push('[');
                if *negated {
                    self.out.push('^');
                }
                if ranges.is_empty() {
                    // `[^]`: any char.
                    self.out.push_str("\\s\\S");
                }
                for (lo, hi) in ranges {
                    push_char(&mut self.out, *lo);
                    if hi != lo {
                        self.out.push('-');
                        push_char(&mut self.out, *hi);
                    }
                }
                self.out.push(']');
            }
            Node::Any => self.out.push_str("(?s:.)"),
            Node::Ref(name, ref_at) => self.rule(name, *ref_at)?,
            Node::Group(alts) => self.alts(alts, at)?,
            Node::Repeat(inner, min, max) => {
                self.out.push_str("(?:");
                self.node(inner, at)?;
                self.out.push(')');
                match max {
                    Some(m) => self.out.push_str(&format!("{{{min},{m}}}")),
                    None => self.out.push_str(&format!("{{{min},}}")),
                }
            }
        }
        Ok(())
    }
}

/// Purpose: This function writes one char into a regular expression, escaped
/// when it is not a letter or a digit.
fn push_char(out: &mut String, c: char) {
    if c.is_ascii_alphanumeric() {
        out.push(c);
    } else {
        out.push_str(&format!("\\x{{{:X}}}", c as u32));
    }
}

/// Purpose: This function builds the DFA of a regular expression: anchored at
/// the start, matching every way it can, so a state carries on as long as any
/// alternative can; then keeps only the states that can still reach a match.
fn build(regex: &str) -> Result<Dfa, GbnfError> {
    use regex_automata::dfa::{Automaton, StartKind, dense};
    use regex_automata::nfa::thompson;
    use regex_automata::util::start;
    use regex_automata::{Anchored, MatchKind};

    let too_large = |e: &dyn std::fmt::Display| GbnfError {
        offset: 0,
        message: format!("the grammar does not compile to an automaton: {e}"),
    };
    let config = dense::Config::new()
        .start_kind(StartKind::Anchored)
        .match_kind(MatchKind::All)
        .dfa_size_limit(Some(MAX_AUTOMATON_BYTES))
        .determinize_size_limit(Some(MAX_AUTOMATON_BYTES));
    let nfa = thompson::Config::new().nfa_size_limit(Some(MAX_AUTOMATON_BYTES));
    let dfa = dense::Builder::new()
        .configure(config)
        .thompson(nfa)
        .build(regex)
        .map_err(|e| too_large(&e))?;
    let start = dfa
        .start_state(&start::Config::new().anchored(Anchored::Yes))
        .map_err(|e| too_large(&e))?;

    // Every state the start reaches, numbered from 1; 0 is DEAD.
    let mut index = HashMap::new();
    index.insert(start, 1u32);
    let mut queue = VecDeque::from([start]);
    let mut edges: Vec<[u32; 256]> = vec![[DEAD; 256]];
    let mut accepting = vec![false];
    while let Some(s) = queue.pop_front() {
        let mut row = [DEAD; 256];
        for b in 0..=255u8 {
            let t = dfa.next_state(s, b);
            if dfa.is_dead_state(t) || dfa.is_quit_state(t) {
                continue;
            }
            let id = match index.get(&t) {
                Some(id) => *id,
                None => {
                    let id = index.len() as u32 + 1;
                    index.insert(t, id);
                    queue.push_back(t);
                    id
                }
            };
            row[b as usize] = id;
        }
        if index.len() > MAX_STATES {
            let message = "the grammar compiles to too many states".to_string();
            return Err(GbnfError { offset: 0, message });
        }
        edges.push(row);
        accepting.push(dfa.is_match_state(dfa.next_eoi_state(s)));
    }
    let dfa = keep_live(&edges, &accepting, 1);
    if dfa.start == DEAD {
        return Err(GbnfError { offset: 0, message: "the grammar matches no text".to_string() });
    }
    Ok(dfa)
}

/// Purpose: This function drops the states that cannot reach an accepting
/// one, sending every way into them to [`DEAD`], and numbers the rest again.
fn keep_live(edges: &[[u32; 256]], accepting: &[bool], start: u32) -> Dfa {
    let n = edges.len();
    let mut into: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (s, row) in edges.iter().enumerate() {
        for t in row {
            if *t != DEAD {
                into[*t as usize].push(s as u32);
            }
        }
    }
    let mut live = accepting.to_vec();
    let mut queue: VecDeque<u32> = (0..n as u32).filter(|s| live[*s as usize]).collect();
    while let Some(t) = queue.pop_front() {
        for s in &into[t as usize] {
            if !live[*s as usize] {
                live[*s as usize] = true;
                queue.push_back(*s);
            }
        }
    }
    let mut renumber = vec![DEAD; n];
    let mut count = 1u32;
    for s in 1..n {
        if live[s] {
            renumber[s] = count;
            count += 1;
        }
    }
    let mut next = vec![DEAD; count as usize * 256];
    let mut kept_accepting = vec![false; count as usize];
    for s in 1..n {
        if !live[s] {
            continue;
        }
        let row = renumber[s] as usize;
        kept_accepting[row] = accepting[s];
        for b in 0..256 {
            next[row * 256 + b] = renumber[edges[s][b] as usize];
        }
    }
    Dfa { next, accepting: kept_accepting, start: renumber[start as usize] }
}

/// The JSON a field of a class takes, by the field's type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonValue {
    /// A whole number of at most 18 digits, as `grammarkit.int` takes.
    Int,
    /// A number with an optional fraction and exponent.
    Float,
    /// `true` or `false`.
    Bool,
    /// A string of one character, or one escape.
    Char,
    /// Any JSON string.
    Str,
}

/// Purpose: This function writes the GBNF for a JSON object with `fields`,
/// each once and in order, with up to 12 spaces, tabs or newlines between its
/// parts, as models lay JSON out.
///
/// Inputs:
/// - `fields`: each field's name, which is a Jade identifier and so needs no
///   escaping, and the JSON its value takes.
///
/// Outputs: the GBNF, which [`compile`] takes.
pub fn json_object(fields: &[(String, JsonValue)]) -> String {
    let mut root = String::from("root ::= \"{\" ws");
    for (i, (name, value)) in fields.iter().enumerate() {
        if i > 0 {
            root.push_str(" \",\" ws");
        }
        let rule = match value {
            JsonValue::Int => "int",
            JsonValue::Float => "float",
            JsonValue::Bool => "bool",
            JsonValue::Char => "char",
            JsonValue::Str => "str",
        };
        root.push_str(&format!(" \"\\\"{name}\\\"\" ws \":\" ws {rule} ws"));
    }
    root.push_str(" \"}\"\n");
    root.push_str(concat!(
        "ws ::= [ \\t\\n]{0,12}\n",
        "int ::= \"-\"? (\"0\" | [1-9] [0-9]{0,17})\n",
        "float ::= int (\".\" [0-9]{1,17})? ([eE] [-+]? [0-9]{1,3})?\n",
        "bool ::= \"true\" | \"false\"\n",
        "esc ::= \"\\\\\" ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})\n",
        "char ::= \"\\\"\" ([^\"\\\\\\x00-\\x1F] | esc) \"\\\"\"\n",
        "str ::= \"\\\"\" ([^\"\\\\\\x00-\\x1F] | esc)* \"\\\"\"\n",
    ));
    root
}
