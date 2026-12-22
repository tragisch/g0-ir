//! Low-level graph visualization and Rust source generation.
//!
//! Use [`dot::to_dot`] for Graphviz text and [`vex::to_vex`] for editable VeX
//! documents. These exports describe graph structure without embedding weight
//! payloads. For standalone Rust code use the validated backend entry point
//! [`crate::backends::rust::emit`]. This module also exposes lower-level emitter
//! internals for G0-IR's own backends and tests and may change in any release.

pub mod dot;
/// Standalone Rust source generation.
pub mod rust;
pub mod vex;
