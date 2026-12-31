//! Structured IR shared by the parser, type inferer and MIR lowering.

#[path = "ir.rs"]
mod representation;

pub use representation::*;

#[cfg(test)]
mod tests;
