use super::*;

// links: DES-RUST-003
// satisfies: REQ-RUST-008
pub(super) fn emit_constant(
    graph: &Graph,
    output: ValueId,
    output_name: &str,
    packed: Option<&[u8]>,
    matrix_vector: bool,
    code: &mut String,
) {
    if matrix_vector {
        let value = &graph.values[output.0];
        let Some(TensorData::Float32(values)) = &value.data else {
            unreachable!("planned f32 matrix")
        };
        let n = value.tensor.shape[1];
        let mut bytes = String::with_capacity(values.len() * 16);
        for col in (0..n).step_by(32) {
            for row in values.chunks_exact(n) {
                for x in &row[col..col + 32] {
                    for byte in x.to_le_bytes() {
                        write!(bytes, "\\x{byte:02x}").unwrap();
                    }
                }
            }
        }
        writeln!(code,"    static CONSTANT_{id}: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();\n    let {output_name}: &[f32] = CONSTANT_{id}.get_or_init(|| g0_ir_f32_from_bytes(b\"{bytes}\"));",id=output.0).unwrap();
        return;
    }
    match packed {
        Some(bytes) => {
            let tensor = &graph.values[output.0].tensor;
            let Some(Quantization::Linear(spec)) = &tensor.quantization else {
                unreachable!("validated packed quantized constant")
            };
            let granularity = match crate::runtime::quant_granularity(&spec.granularity) {
                crate::kernels::QuantGranularity::PerTensor => "PerTensor".to_string(),
                crate::kernels::QuantGranularity::PerChannel(axis) => {
                    format!("PerChannel({axis})")
                }
                crate::kernels::QuantGranularity::PerBlock(axis, block_size) => {
                    format!("PerBlock({axis}, {block_size})")
                }
            };
            let literal = bytes
                .iter()
                .map(|byte| format!("\\x{byte:02x}"))
                .collect::<String>();
            let scales = spec
                .scales
                .iter()
                .map(|scale| format_f32(*scale))
                .collect::<Vec<_>>()
                .join(", ");
            let zero_points = crate::runtime::quantization_zero_points(spec)
                .iter()
                .map(|zero_point| format!("{zero_point}i32"))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                    code,
                    "    // {storage} weights, {count} elements, packed\n    static CONSTANT_{id}: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();\n    let {output_name}: &[f32] = CONSTANT_{id}.get_or_init(|| g0_ir_kernels::dequantize_linear(b\"{literal}\", {count}, &{shape}, {bits}, {signed}, g0_ir_kernels::QuantGranularity::{granularity}, &[{scales}], &[{zero_points}]));",
                    storage = spec.storage_dtype,
                    count = element_count(&tensor.shape),
                    id = output.0,
                    shape = shape_literal(&tensor.shape),
                    bits = crate::runtime::quantized_bits(&spec.storage_dtype),
                    signed = crate::runtime::quantized_signed(&spec.storage_dtype),
                )
                .expect("write to string");
        }
        None if !matches!(
            graph.values[output.0].data,
            Some(TensorData::Float32(_) | TensorData::Float64(_))
        ) =>
        {
            let (element, literals) = match graph.values[output.0].data.as_ref() {
                Some(TensorData::Int64(values)) => {
                    ("i64", values.iter().map(i64::to_string).collect::<Vec<_>>())
                }
                Some(TensorData::Bool(values)) => (
                    "bool",
                    values.iter().map(bool::to_string).collect::<Vec<_>>(),
                ),
                _ => unreachable!("validated executable constant"),
            };
            writeln!(
                code,
                "    let {output_name}: &[{element}] = &[{}];",
                literals.join(", ")
            )
            .expect("write to string");
        }
        None => {
            let (element, bytes, literals): (&str, Vec<u8>, Vec<String>) =
                match graph.values[output.0].data.as_ref() {
                    Some(TensorData::Float64(values)) => (
                        "f64",
                        values
                            .iter()
                            .flat_map(|value| value.to_le_bytes())
                            .collect(),
                        values.iter().map(|value| format_f64(*value)).collect(),
                    ),
                    Some(TensorData::Float32(values)) => (
                        "f32",
                        values
                            .iter()
                            .flat_map(|value| value.to_le_bytes())
                            .collect(),
                        values.iter().map(|value| format_f32(*value)).collect(),
                    ),
                    _ => unreachable!("validated executable constant"),
                };
            if literals.len() >= LARGE_CONSTANT_ELEMENTS {
                // Large tensors become one byte-string literal decoded on
                // first use; a float array literal this size compiles slowly.
                let bytes = bytes
                    .iter()
                    .map(|byte| format!("\\x{byte:02x}"))
                    .collect::<String>();
                writeln!(
                        code,
                        "    static CONSTANT_{id}: std::sync::OnceLock<Vec<{element}>> = std::sync::OnceLock::new();\n    let {output_name}: &[{element}] = CONSTANT_{id}.get_or_init(|| g0_ir_{element}_from_bytes(b\"{bytes}\"));",
                        id = output.0,
                    )
                    .expect("write to string");
            } else {
                writeln!(
                    code,
                    "    let {output_name}: &[{element}] = &[{}];",
                    literals.join(", ")
                )
                .expect("write to string");
            }
        }
    }
}

/// Constants with at least this many elements are embedded as byte strings.
pub(super) const LARGE_CONSTANT_ELEMENTS: usize = 4096;

/// True when a large inline constant of the given float data kind exists.
pub(super) fn has_large_constants_of(graph: &Graph, float64: bool) -> bool {
    graph.nodes.iter().any(|node| {
        node.operation == Operation::Constant
            && match graph.values[node.outputs[0].0].data {
                Some(TensorData::Float32(_)) => !float64,
                Some(TensorData::Float64(_)) => float64,
                _ => false,
            }
            && element_count(&graph.values[node.outputs[0].0].tensor.shape)
                >= LARGE_CONSTANT_ELEMENTS
    })
}
