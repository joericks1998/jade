use crate::errors::{JadeError, Result, Span};

pub(super) struct StringScanner<'a> {
    chars: &'a [char],
    index: &'a mut usize,
    line: &'a mut usize,
    col: &'a mut usize,
    start: Span,
    quote: char,
    width: usize,
}

impl<'a> StringScanner<'a> {
    pub(super) fn new(
        chars: &'a [char],
        index: &'a mut usize,
        line: &'a mut usize,
        col: &'a mut usize,
        start: Span,
    ) -> Self {
        let quote = chars[*index];
        let width = if chars[*index..].starts_with(&[quote; 3]) { 3 } else { 1 };
        *index += width;
        *col += width;
        Self { chars, index, line, col, start, quote, width }
    }

    pub(super) fn scan_string(mut self) -> Result<String> {
        let mut content = String::new();
        while !self.consume_closing_quote() {
            match self.advance()? {
                '\\' => content.push(self.escape()?),
                ch => content.push(ch),
            }
        }
        Ok(content)
    }

    pub(super) fn consume_closing_quote(&mut self) -> bool {
        let delimiter = [self.quote; 3];
        if !self.chars[*self.index..].starts_with(&delimiter[..self.width]) {
            return false;
        }
        *self.index += self.width;
        *self.col += self.width;
        true
    }

    pub(super) fn advance(&mut self) -> Result<char> {
        let Some(&ch) = self.chars.get(*self.index) else {
            return Err(JadeError::UnterminatedString { span: self.start });
        };
        *self.index += 1;
        if ch == '\n' {
            *self.line += 1;
            *self.col = 1;
        } else {
            *self.col += 1;
        }
        Ok(ch)
    }

    pub(super) fn escape(&mut self) -> Result<char> {
        let span = Span { line: *self.line, col: *self.col };
        match self.advance()? {
            ch if ch == self.quote => Ok(ch),
            '\\' => Ok('\\'),
            'n' => Ok('\n'),
            't' => Ok('\t'),
            'r' => Ok('\r'),
            ch => Err(JadeError::UnexpectedChar { ch, span }),
        }
    }

    pub(super) fn peek(&self) -> Option<char> {
        self.chars.get(*self.index).copied()
    }
}
