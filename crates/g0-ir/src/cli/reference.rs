use super::*;

pub(super) const SCAN_BUDGET: usize = 1_000_000;

pub(super) fn scan_input_shapes(
    model: &crate::ScanModel,
    options: &Options,
) -> Result<Vec<Vec<usize>>, String> {
    if !options.dims.is_empty() || options.shapes.len() != 2 {
        return Err("Scan requires one --shape per public input".into());
    }
    model
        .inputs
        .iter()
        .map(|name| {
            options
                .shapes
                .get(name)
                .cloned()
                .ok_or_else(|| format!("missing --shape for {name}"))
        })
        .collect()
}

pub(super) fn run_scan_executor(
    model: crate::ScanModel,
    options: &Options,
) -> Result<String, String> {
    let shapes = scan_input_shapes(&model, options)?;
    model.check_shapes(&shapes, SCAN_BUDGET)?;
    let supplied: std::collections::BTreeMap<_, _> = options.inputs.iter().cloned().collect();
    if options.inputs.len() != 2 || supplied.len() != 2 {
        return Err("Scan requires one --input per public input".into());
    }
    let inputs = model
        .inputs
        .iter()
        .zip(shapes)
        .map(|(name, shape)| {
            let value = parse_tensor_input(
                name,
                &DType::Float32,
                supplied
                    .get(name)
                    .ok_or_else(|| format!("missing --input for {name}"))?,
            )?;
            Ok(crate::RuntimeTensor {
                dtype: DType::Float32,
                shape,
                value,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let names = model.outputs.clone();
    let result = crate::ScanSession::new(model)?.execute(&inputs, SCAN_BUDGET)?;
    Ok(format_runtime_outputs(names.iter(), result))
}

/// Run a region program (runtime version 3); its inputs have fixed shapes.
// links: DES-DYN-003
// satisfies: REQ-DYN-008
pub(super) fn run_region_executor(
    program: crate::RegionProgram,
    options: &Options,
) -> Result<String, String> {
    if !options.shapes.is_empty() || !options.dims.is_empty() {
        return Err("region programs declare fixed input shapes; omit --shape and --dim".into());
    }
    let mut supplied: std::collections::BTreeMap<_, _> = options.inputs.iter().cloned().collect();
    if supplied.len() != options.inputs.len() {
        return Err("each region program input takes one --input".into());
    }
    let inputs = program
        .body()
        .inputs
        .iter()
        .map(|port| {
            let raw = supplied
                .remove(&port.name)
                .ok_or_else(|| format!("missing --input for {}", port.name))?;
            Ok(crate::RuntimeTensor {
                dtype: port.ty.dtype.clone(),
                shape: port.ty.shape.clone(),
                value: parse_tensor_input(&port.name, &port.ty.dtype, &raw)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if let Some(name) = supplied.keys().next() {
        return Err(format!("unknown region program input `{name}`"));
    }
    let names = program.body().outputs.clone();
    let result = crate::RegionSession::new(program)?.execute(&inputs, SCAN_BUDGET)?;
    Ok(format_runtime_outputs(names.iter(), result))
}

pub(super) fn runtime_input_shapes(
    model: &crate::RuntimeGraph,
    options: &Options,
) -> Result<Vec<Vec<usize>>, String> {
    if !options.dims.is_empty() {
        return Err("runtime models bind invocation shapes with --shape, not --dim".into());
    }
    let mut supplied = options.shapes.clone();
    let mut shapes = Vec::new();
    for id in &model.graph.inputs {
        let name = model.graph.values[id.0]
            .name
            .clone()
            .unwrap_or_else(|| id.0.to_string());
        shapes.push(
            supplied
                .remove(&name)
                .ok_or_else(|| format!("missing --shape for runtime input `{name}`"))?,
        );
    }
    if let Some(name) = supplied.keys().next() {
        return Err(format!("unknown runtime input shape `{name}`"));
    }
    Ok(shapes)
}

pub(super) fn run_runtime_executor(
    path: &str,
    model: crate::RuntimeGraph,
    options: &Options,
) -> Result<String, String> {
    let shapes = runtime_input_shapes(&model, options)?;
    let mut supplied: std::collections::BTreeMap<_, _> = options.inputs.iter().cloned().collect();
    if supplied.len() != options.inputs.len() {
        return Err("duplicate runtime input".into());
    }
    let mut inputs = Vec::new();
    for (id, shape) in model.graph.inputs.iter().zip(shapes) {
        let v = &model.graph.values[id.0];
        let name = v.name.clone().unwrap_or_else(|| id.0.to_string());
        let raw = supplied
            .remove(&name)
            .ok_or_else(|| format!("missing --input for runtime input `{name}`"))?;
        inputs.push(crate::RuntimeTensor {
            dtype: v.tensor.dtype.clone(),
            shape,
            value: parse_tensor_input(&name, &v.tensor.dtype, &raw)?,
        });
    }
    if let Some(name) = supplied.keys().next() {
        return Err(format!("unknown runtime input `{name}`"));
    }
    let names: Vec<_> = model
        .graph
        .outputs
        .iter()
        .map(|id| {
            model.graph.values[id.0]
                .name
                .clone()
                .unwrap_or_else(|| format!("v{}", id.0))
        })
        .collect();
    let directory = options.emit.weights_dir.clone().unwrap_or_else(|| {
        Path::new(path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf()
    });
    let mut session =
        crate::RuntimeSession::with_resolver(model, FileWeightResolver::new(directory));
    let result = session.execute(&inputs).map_err(|e| e.to_string())?;
    Ok(format_runtime_outputs(names.iter(), result))
}

fn format_runtime_outputs<'a>(
    names: impl Iterator<Item = &'a String>,
    result: Vec<crate::RuntimeTensor>,
) -> String {
    let mut text = String::new();
    for (name, output) in names.zip(result) {
        let values = match output.value {
            TensorValue::F32(v) => v.iter().map(ToString::to_string).collect::<Vec<_>>(),
            TensorValue::F64(v) => v.iter().map(ToString::to_string).collect(),
            TensorValue::I64(v) => v.iter().map(ToString::to_string).collect(),
            TensorValue::Bool(v) => v.iter().map(ToString::to_string).collect(),
        }
        .join(", ");
        text.push_str(&format!(
            "{name} ({} {:?}): [{values}]\n",
            output.dtype, output.shape
        ));
    }
    text
}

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
