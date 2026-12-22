//! Versioned interchange documents for graphs and backend capability profiles.
//!
//! Use [`json::to_json`] and [`json::from_json`] for concrete graphs, or
//! [`json::from_json_with_dimensions`] to specialize a symbolic template at load time.
//! Backend capability profiles can be exchanged through [`crate::Capabilities`].
//! See [`json`] for the format versions and a round-trip example.

pub mod json;
