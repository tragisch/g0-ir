use super::*;

// links: DES-CLI-002
// satisfies: REQ-CLI-004
// satisfies: REQ-CLI-005
pub(super) fn run_reference_executor(
    graph_path: &str,
    graph: crate::graph::Graph,
    options: &Options,
) -> Result<String, String> {
    graph
        .validate()
        .map_err(|error| format_validation_error(&graph, &error))?;
    let graph = if options.emit.no_optimize {
        graph
    } else {
        optimizer::optimize(&graph).map_err(|error| error.to_string())?
    };

    let default_weights_dir = options.emit.weights_dir.clone().or_else(|| {
        Path::new(graph_path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .or_else(|| env::current_dir().ok())
    });

    let mut input_values = Vec::with_capacity(graph.inputs.len());
    for &input_id in &graph.inputs {
        let value = graph
            .values
            .get(input_id.0)
            .ok_or_else(|| format!("missing input value {}", input_id.0))?;
        let key = value.name.clone().unwrap_or_else(|| input_id.0.to_string());
        let count = value
            .tensor
            .shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| format!("input `{key}` element count overflows usize"))?;
        let default_val = match value.tensor.dtype {
            DType::Float32 | DType::Float16 | DType::BFloat16 => TensorValue::F32(vec![0.0; count]),
            DType::Float64 => TensorValue::F64(vec![0.0; count]),
            DType::Int32 | DType::Int64 => TensorValue::I64(vec![0; count]),
            DType::Bool => TensorValue::Bool(vec![false; count]),
            ref other => {
                return Err(format!("input `{key}` has unsupported dtype {other}"));
            }
        };
        input_values.push(default_val);
    }

    for (name, raw_values) in &options.inputs {
        let Some((pos, &input_id)) = graph.inputs.iter().enumerate().find(|(_, &id)| {
            graph
                .values
                .get(id.0)
                .and_then(|v| v.name.as_deref())
                .is_some_and(|n| n == name)
                || id.0.to_string() == *name
        }) else {
            return Err(format!("unknown graph input `{name}`"));
        };
        let value = graph.values.get(input_id.0).expect("input value exists");
        let key = value.name.clone().unwrap_or_else(|| input_id.0.to_string());
        let parsed = parse_tensor_input(&key, &value.tensor.dtype, raw_values)?;
        input_values[pos] = parsed;
    }

    let output_meta: Vec<(String, DType, Vec<usize>)> = graph
        .outputs
        .iter()
        .map(|&output_id| {
            let value = graph.values.get(output_id.0).expect("output value exists");
            let name = value
                .name
                .clone()
                .unwrap_or_else(|| format!("v{}", output_id.0));
            (name, value.tensor.dtype.clone(), value.tensor.shape.clone())
        })
        .collect();

    let executor = match default_weights_dir {
        Some(dir) => {
            let resolver = FileWeightResolver::new(dir);
            ReferenceExecutor::new_with_resolver(graph, resolver)
                .map_err(|error| error.to_string())?
        }
        None => ReferenceExecutor::new(graph).map_err(|error| error.to_string())?,
    };

    let outputs = executor
        .execute_typed_outputs_positional(&input_values)
        .map_err(|error| error.to_string())?;
    let mut text = String::new();
    for ((name, dtype, shape), tensor_value) in output_meta.iter().zip(outputs.iter()) {
        let formatted_values = match tensor_value {
            TensorValue::F32(vals) => vals
                .iter()
                .map(|v| format!("{v}"))
                .collect::<Vec<_>>()
                .join(", "),
            TensorValue::F64(vals) => vals
                .iter()
                .map(|v| format!("{v}"))
                .collect::<Vec<_>>()
                .join(", "),
            TensorValue::I64(vals) => vals
                .iter()
                .map(|v| format!("{v}"))
                .collect::<Vec<_>>()
                .join(", "),
            TensorValue::Bool(vals) => vals
                .iter()
                .map(|v| format!("{v}"))
                .collect::<Vec<_>>()
                .join(", "),
        };
        text.push_str(&format!(
            "{name} ({dtype} {shape:?}): [{formatted_values}]\n"
        ));
    }
    Ok(text)
}

// links: DES-CLI-002
// satisfies: REQ-CLI-004
fn parse_tensor_input(name: &str, dtype: &DType, raw: &str) -> Result<TensorValue, String> {
    let items: Vec<&str> = if raw.trim().is_empty() {
        Vec::new()
    } else {
        raw.split(',').map(str::trim).collect()
    };
    match dtype {
        DType::Float32 | DType::Float16 | DType::BFloat16 => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                let parsed = item
                    .parse::<f32>()
                    .map_err(|_| format!("input `{name}`: invalid float `{item}`"))?;
                values.push(parsed);
            }
            Ok(TensorValue::F32(values))
        }
        DType::Float64 => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                let parsed = item
                    .parse::<f64>()
                    .map_err(|_| format!("input `{name}`: invalid float `{item}`"))?;
                values.push(parsed);
            }
            Ok(TensorValue::F64(values))
        }
        DType::Int32 => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                let parsed = item
                    .parse::<i32>()
                    .map_err(|_| format!("input `{name}`: invalid int32 `{item}`"))?;
                values.push(i64::from(parsed));
            }
            Ok(TensorValue::I64(values))
        }
        DType::Int64 => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                let parsed = item
                    .parse::<i64>()
                    .map_err(|_| format!("input `{name}`: invalid int64 `{item}`"))?;
                values.push(parsed);
            }
            Ok(TensorValue::I64(values))
        }
        DType::Bool => {
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                let parsed = match item {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => return Err(format!("input `{name}`: invalid bool `{item}`")),
                };
                values.push(parsed);
            }
            Ok(TensorValue::Bool(values))
        }
        other => Err(format!("input `{name}`: unsupported dtype {other}")),
    }
}
