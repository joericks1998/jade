//! Source locations and diagnostics shared by the compiler.

#[path = "errors.rs"]
mod diagnostics;

pub use diagnostics::*;

#[cfg(test)]
mod tests;
