use std::fmt::Write;

use crate::graph::{
    AttributeValue, ExternalTensorData, Graph, Node, Operation, TensorData, ValueId,
};
use crate::types::{DType, Quantization};
use crate::validation::ValidationError;

mod constants;
mod graph;
mod operations;
mod planning;
mod state;
use constants::*;
pub use graph::emit_rust;
pub(crate) use graph::{emit_rust_with_packed_weights, PackedWeights};
use operations::emit_operation;
use planning::*;
use state::emit_state_step;
const RUST_HELPERS: &str = include_str!("helpers/numerics.rs");
const BYTES_HELPER: &str = include_str!("helpers/bytes.rs");
const BYTES_HELPER_F64: &str = include_str!("helpers/bytes_f64.rs");
// Source fragments are also included by kernels/mod.rs. Keep their order
// identical so the generated standalone module uses the same implementation.
const KERNELS_SOURCE: &str = concat!(
    include_str!("../../kernels/float.rs"),
    include_str!("../../kernels/indexing.rs"),
    include_str!("../../kernels/elementwise.rs"),
    include_str!("../../kernels/matmul.rs"),
    include_str!("../../kernels/reductions.rs"),
    include_str!("../../kernels/shape.rs"),
    include_str!("../../kernels/convolution.rs"),
    include_str!("../../kernels/matmul_tiles.rs"),
    include_str!("../../kernels/convolution_naive.rs"),
    include_str!("../../kernels/pooling.rs"),
    include_str!("../../kernels/normalization.rs"),
    include_str!("../../kernels/quantization.rs"),
);

/// True when the generated code calls into the embedded kernels module.
// links: DES-RUST-003
// satisfies: REQ-RUST-004
fn needs_kernels(graph: &Graph) -> bool {
    if graph
        .values
        .iter()
        .any(|value| value.tensor.dtype == DType::Float64)
    {
        return true;
    }
    graph.nodes.iter().any(|node| match node.operation {
        Operation::Add | Operation::Transpose => !is_float(graph, node.outputs[0]),
        Operation::Constant => matches!(
            graph.values[node.outputs[0].0].data,
            Some(TensorData::External(_))
        ),
        Operation::Input
        | Operation::ReLU
        | Operation::Sigmoid
        | Operation::Tanh
        | Operation::Reshape => false,
        Operation::Softmax | Operation::MaskedSoftmax => {
            softmax_axis(graph, node) + 1 != graph.values[node.inputs[0].0].tensor.shape.len()
        }
        _ => true,
    })
}

/// A `float32` value, which gets the tuned f32 code paths.
fn is_float(graph: &Graph, value: ValueId) -> bool {
    graph.values[value.0].tensor.dtype == DType::Float32
}

/// A `float64` value, which runs on the generic kernels.
fn is_f64(graph: &Graph, value: ValueId) -> bool {
    graph.values[value.0].tensor.dtype == DType::Float64
}

/// A float literal of `value`'s float type (`f32` unless it is `float64`).
/// Infinities become the type's constants.
fn float_literal(graph: &Graph, value: ValueId, scalar: f64) -> String {
    let element = if is_f64(graph, value) { "f64" } else { "f32" };
    if scalar == f64::INFINITY {
        format!("{element}::INFINITY")
    } else if scalar == f64::NEG_INFINITY {
        format!("{element}::NEG_INFINITY")
    } else if element == "f64" {
        format_f64(scalar)
    } else {
        format_f32(scalar as f32)
    }
}

fn is_integer(graph: &Graph, value: ValueId) -> bool {
    matches!(
        graph.values[value.0].tensor.dtype,
        DType::Int32 | DType::Int64
    )
}

/// The Rust element type of a value: `f32`, `f64`, `i64` (for `int32` and
/// `int64`), or `bool`.
fn rust_type(graph: &Graph, value: ValueId) -> &'static str {
    match graph.values[value.0].tensor.dtype {
        DType::Int32 | DType::Int64 => "i64",
        DType::Bool => "bool",
        DType::Float64 => "f64",
        _ => "f32",
    }
}

/// Formats a scalar attribute as a literal of `value`'s element type. Like
/// the reference executor, integer and boolean targets convert the attribute
/// through `f32`.
fn element_literal(graph: &Graph, value: ValueId, scalar: f64) -> String {
    let narrow = scalar as f32;
    match rust_type(graph, value) {
        "i64" => format!("{}i64", narrow as i64),
        "bool" => (narrow != 0.0).to_string(),
        "f64" => format_f64(scalar),
        _ => format_f32(narrow),
    }
}

fn normalize_axis(axis: i64, rank: usize) -> usize {
    (if axis < 0 { rank as i64 + axis } else { axis }) as usize
}

fn softmax_axis(graph: &Graph, node: &Node) -> usize {
    let rank = graph.values[node.inputs[0].0].tensor.shape.len();
    match node.attributes.get("axis") {
        Some(AttributeValue::Int(axis)) => normalize_axis(*axis, rank),
        _ => rank - 1,
    }
}

fn masked_softmax_value(node: &Node) -> f32 {
    match node.attributes.get("mask_value") {
        Some(AttributeValue::Float(value)) => *value as f32,
        _ => unreachable!("validated MaskedSoftmax mask_value"),
    }
}

fn attribute_ints(node: &Node, name: &str) -> Option<Vec<i64>> {
    match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Some(values.clone()),
        _ => None,
    }
}

fn attribute_usizes(node: &Node, name: &str, default: &[usize]) -> Vec<usize> {
    match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => values.iter().map(|value| *value as usize).collect(),
        Some(AttributeValue::Int(value)) => vec![*value as usize],
        _ => default.to_vec(),
    }
}

/// The `epsilon` attribute (default `1e-5`) as a literal of the node's float type.
fn epsilon_literal(graph: &Graph, node: &Node) -> String {
    if is_f64(graph, node.outputs[0]) {
        format_f64(attribute_f64(node, "epsilon", 1e-5))
    } else {
        format_f32(attribute_float(node, "epsilon", 1e-5))
    }
}

/// A float attribute as written (`f64`), for `float64` code.
fn attribute_f64(node: &Node, name: &str, default: f64) -> f64 {
    match node.attributes.get(name) {
        Some(AttributeValue::Float(value)) => *value,
        Some(AttributeValue::Int(value)) => *value as f64,
        _ => default,
    }
}

fn attribute_float(node: &Node, name: &str, default: f32) -> f32 {
    match node.attributes.get(name) {
        Some(AttributeValue::Float(value)) => *value as f32,
        Some(AttributeValue::Int(value)) => *value as f32,
        _ => default,
    }
}

fn normalized_axes(node: &Node, name: &str, rank: usize) -> Vec<usize> {
    let mut axes = attribute_ints(node, name)
        .unwrap_or_default()
        .iter()
        .map(|axis| normalize_axis(*axis, rank))
        .collect::<Vec<_>>();
    axes.sort_unstable();
    axes
}

fn normalized_axis(node: &Node, name: &str, rank: usize) -> usize {
    match node.attributes.get(name) {
        Some(AttributeValue::Int(axis)) => normalize_axis(*axis, rank),
        _ => 0,
    }
}

fn int_literal(values: &[i64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

// links: DES-RUST-002
// satisfies: REQ-RUST-002
fn binding_names(graph: &Graph) -> Vec<String> {
    let mut used = std::collections::HashSet::new();
    let mut names = Vec::with_capacity(graph.values.len());
    for value in &graph.values {
        let mut name = value
            .name
            .as_deref()
            .map(sanitize_identifier)
            .unwrap_or_else(|| format!("value_{}", value.id.0));
        if name.starts_with("g0_ir_") {
            name.insert_str(0, "value_");
        }
        if name == "state"
            && !graph.state.is_empty()
            && graph
                .step_inputs()
                .into_iter()
                .any(|i| graph.inputs[i] == value.id)
        {
            name.push('_');
        }
        while !used.insert(name.clone()) {
            name.push_str(&format!("_{}", value.id.0));
        }
        names.push(name);
    }
    names
}

fn shape_literal(shape: &[usize]) -> String {
    let dimensions = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{dimensions}]")
}

fn element_count(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn format_f64(value: f64) -> String {
    // `Debug` prints the shortest round-tripping form and always includes a
    // `.` or an exponent, so the suffix makes a valid literal.
    format!("{value:?}f64")
}

fn format_f32(value: f32) -> String {
    let value = value.to_string();
    if value.contains(['.', 'e', 'E']) {
        format!("{value}f32")
    } else {
        format!("{value}.0f32")
    }
}

fn sanitize_identifier(name: &str) -> String {
    let mut clean = String::new();
    for character in name.chars() {
        if character.is_ascii_alphanumeric() || character == '_' {
            clean.push(character);
        } else {
            clean.push('_');
        }
    }
    if clean.is_empty() || clean.chars().next().is_some_and(char::is_numeric) {
        clean.insert(0, 'v');
    }
    // Keywords (for example a PyTorch node named `where`) and `_` alone are not
    // valid binding names.
    if clean == "_" || is_rust_keyword(&clean) {
        clean.push('_');
    }
    clean
}

fn is_rust_keyword(name: &str) -> bool {
    matches!(
        name,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "gen"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "macro"
            | "override"
            | "priv"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
            | "try"
    )
}

#[cfg(test)]
#[allow(dead_code)]
mod standalone {
    use crate::kernels as g0_ir_kernels;
    include!("helpers/matmul.rs");
    include!("helpers/numerics.rs");

    // clarifies: REQ-RUST-005
    // libtest-module: emitters::rust::standalone
    #[test]
    fn matrix_product_handles_tail_rows_and_columns() {
        for (m, k, n) in [(1, 3, 7), (5, 11, 19), (1, 65, 33)] {
            let a = vec![2.; m * k];
            let b: Vec<_> = (0..k * n).map(|i| (i % 7) as f32).collect();
            let c = g0_ir_matmul(&a, &b, m, k, n);
            for (i, &value) in c.iter().enumerate() {
                assert_eq!(value, (0..k).map(|j| 2. * b[j * n + i % n]).sum::<f32>());
            }
        }
    }
}
