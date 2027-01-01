use super::string::StringScanner;
use crate::errors::Result;

#[derive(Debug, Clone, PartialEq)]
pub enum RawFStrPart {
    Literal(String),
    /// The parser reads the source between the outer braces as an expression.
    Expr(String),
}

impl StringScanner<'_> {
    pub(super) fn scan_fstring(mut self) -> Result<Vec<RawFStrPart>> {
        let mut parts = Vec::new();
        let mut literal = String::new();
        while !self.consume_closing_quote() {
            match self.advance()? {
                '{' => {
                    if !literal.is_empty() {
                        parts.push(RawFStrPart::Literal(std::mem::take(&mut literal)));
                    }
                    parts.push(RawFStrPart::Expr(self.interpolation()?));
                }
                '\\' => match self.peek() {
                    Some('{' | '}') => literal.push(self.advance()?),
                    _ => literal.push(self.escape()?),
                },
                ch => literal.push(ch),
            }
        }
        if !literal.is_empty() {
            parts.push(RawFStrPart::Literal(literal));
        }
        Ok(parts)
    }

    fn interpolation(&mut self) -> Result<String> {
        let mut source = String::new();
        let mut depth = 1usize;
        loop {
            let ch = self.advance()?;
            match ch {
                '{' => depth += 1,
                '}' if depth == 1 => return Ok(source),
                '}' => depth -= 1,
                _ => {}
            }
            source.push(ch);
        }
    }
}
