//! Read the runtime v1 envelope without changing the static JSON reader.

use super::*;
use crate::runtime::dynamic::{
    DimensionBounds, ExpressionTarget, ReshapeMode, RuntimeDimension, RuntimeGraph,
};

fn schema(message: impl Into<String>) -> JsonError {
    JsonError::Schema(message.into())
}

fn object_mut<'a>(
    value: &'a mut JsonValue,
    context: &str,
) -> Result<&'a mut BTreeMap<String, JsonValue>, JsonError> {
    match value {
        JsonValue::Object(object) => Ok(object),
        _ => Err(schema(format!("{context} must be an object"))),
    }
}

fn array_mut<'a>(
    value: &'a mut JsonValue,
    context: &str,
) -> Result<&'a mut Vec<JsonValue>, JsonError> {
    match value {
        JsonValue::Array(array) => Ok(array),
        _ => Err(schema(format!("{context} must be an array"))),
    }
}

fn field_mut<'a>(
    object: &'a mut BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<&'a mut JsonValue, JsonError> {
    object
        .get_mut(key)
        .ok_or_else(|| schema(format!("missing runtime graph field `{key}`")))
}

pub(crate) fn read_runtime_graph(input: &str) -> Result<RuntimeGraph, JsonError> {
    let mut envelope = Parser::new(input).parse()?;
    let root = object_mut(&mut envelope, "runtime envelope")?;
    let version = expect_i64(
        required(root, "runtime_version", "runtime envelope")?,
        "runtime_version",
    )?;
    if version != 1 {
        return Err(schema(format!("unsupported runtime_version {version}")));
    }
    let declaration = expect_object(
        required(root, "dimensions", "runtime envelope")?,
        "dimensions",
    )?;
    let mut bounds = BTreeMap::new();
    for (name, value) in declaration {
        let valid = name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid {
            return Err(schema(format!("invalid runtime dimension name `{name}`")));
        }
        let value = expect_object(value, "dimension bounds")?;
        let min = value
            .get("min")
            .map(|v| expect_usize(v, "dimension min"))
            .transpose()?
            .unwrap_or(0);
        let max = value
            .get("max")
            .map(|v| expect_usize(v, "dimension max"))
            .transpose()?;
        if max.is_some_and(|max| max < min) || value.keys().any(|key| key != "min" && key != "max")
        {
            return Err(schema(format!(
                "invalid bounds for runtime dimension `{name}`"
            )));
        }
        bounds.insert(name.clone(), DimensionBounds { min, max });
    }
    let dummy: BTreeMap<_, _> = bounds.keys().map(|name| (name.clone(), 0)).collect();
    // Internal shape expressions may refer to a particular anonymous input
    // extent. This does not turn its public unknown dimension into a symbol.
    let mut anonymous_sources = BTreeMap::new();
    if let Some(sources) = root.get("anonymous_sources") {
        for (name, source) in expect_object(sources, "anonymous_sources")? {
            let source = expect_object(source, "anonymous source")?;
            let value = expect_usize(
                required(source, "value", "anonymous source")?,
                "anonymous value",
            )?;
            let axis = expect_usize(
                required(source, "axis", "anonymous source")?,
                "anonymous axis",
            )?;
            if !bounds.contains_key(name)
                || anonymous_sources
                    .values()
                    .any(|pair| *pair == (value, axis))
            {
                return Err(schema(format!(
                    "invalid anonymous runtime dimension `{name}`"
                )));
            }
            anonymous_sources.insert(name.clone(), (value, axis));
        }
    }
    let graph_value = field_mut(root, "graph")?;
    let graph = object_mut(graph_value, "runtime graph")?;
    if expect_i64(
        required(graph, "format_version", "runtime graph")?,
        "format_version",
    )? != 4
        || graph.contains_key("dimensions")
    {
        return Err(schema(
            "runtime graph requires JSON format 4 and envelope-level dimensions",
        ));
    }

    let mut shapes = Vec::new();
    let mut expressions = Vec::new();
    let values = array_mut(field_mut(graph, "values")?, "values")?;
    for (id, value) in values.iter_mut().enumerate() {
        let value = object_mut(value, "runtime value")?;
        let tensor = object_mut(field_mut(value, "tensor")?, "runtime tensor")?;
        let shape = array_mut(field_mut(tensor, "shape")?, "runtime tensor shape")?;
        let mut dims = Vec::with_capacity(shape.len());
        for (axis, dimension) in shape.iter_mut().enumerate() {
            let context = format!("runtime tensor v{id} dimension {axis}");
            let dim = match dimension {
                JsonValue::String(expr) => {
                    evaluate_dimension(expr, &dummy, &context)?;
                    let result = RuntimeDimension::Expression(expr.clone());
                    *dimension = JsonValue::Number(JsonNumber::from(1));
                    result
                }
                JsonValue::Null => {
                    *dimension = JsonValue::Number(JsonNumber::from(1));
                    RuntimeDimension::Unknown
                }
                _ => RuntimeDimension::Fixed(expect_usize(dimension, &context)?),
            };
            dims.push(dim);
        }
        shapes.push(dims);
        if let Some(JsonValue::Object(data)) = value.get_mut("data") {
            if data.get("kind") == Some(&JsonValue::String("inline".into()))
                && data.get("storage_dtype") == Some(&JsonValue::String("int64".into()))
            {
                if let Some(JsonValue::Array(items)) = data.get_mut("values") {
                    for (index, item) in items.iter_mut().enumerate() {
                        if let JsonValue::String(expr) = item {
                            evaluate_dimension(expr, &dummy, "runtime constant value")?;
                            expressions.push((
                                ExpressionTarget::Constant { value: id, index },
                                expr.clone(),
                            ));
                            *item = JsonValue::Number(JsonNumber::from(0));
                        }
                    }
                }
            }
        }
    }
    let mut reshape_modes = BTreeMap::new();
    for (id, node) in array_mut(field_mut(graph, "nodes")?, "nodes")?
        .iter_mut()
        .enumerate()
    {
        let node = object_mut(node, "runtime node")?;
        let is_reshape = node.get("operation") == Some(&JsonValue::String("Reshape".into()));
        let attributes = object_mut(field_mut(node, "attributes")?, "runtime attributes")?;
        if let Some(mode) = attributes.remove("reshape_mode") {
            if !is_reshape {
                return Err(schema("reshape_mode is only valid on runtime Reshape"));
            }
            let mode = match expect_string(&mode, "reshape_mode")? {
                "copy_zero" => ReshapeMode::CopyZero,
                "literal_zero" => ReshapeMode::LiteralZero,
                _ => return Err(schema("unknown runtime reshape_mode")),
            };
            reshape_modes.insert(id, mode);
        }
        for (name, attribute) in attributes {
            if let JsonValue::Array(items) = attribute {
                for (index, item) in items.iter_mut().enumerate() {
                    if let JsonValue::String(expr) = item {
                        evaluate_dimension(expr, &dummy, "runtime attribute expression")?;
                        expressions.push((
                            ExpressionTarget::Attribute {
                                node: id,
                                name: name.clone(),
                                index,
                            },
                            expr.clone(),
                        ));
                        *item = JsonValue::Number(JsonNumber::from(0));
                    }
                }
            }
        }
    }
    let graph = read_graph(graph_value)?;
    let order = crate::validation::topological_order(&graph).map_err(|e| schema(e.to_string()))?;
    if graph.outputs.is_empty() || graph.nodes.iter().any(|node| node.outputs.len() != 1) {
        return Err(schema(
            "runtime graph requires outputs and single-output tensor operations",
        ));
    }
    for id in &graph.inputs {
        let producer = graph.values[id.0]
            .producer
            .ok_or_else(|| schema("runtime input has no producer"))?;
        if graph.nodes[producer.0].operation != Operation::Input {
            return Err(schema("runtime input is not produced by Input"));
        }
    }
    for node in &graph.nodes {
        if node.operation == Operation::Input && !graph.inputs.contains(&node.outputs[0]) {
            return Err(schema("runtime Input is not a public port"));
        }
    }
    for name in bounds.keys() {
        let direct = graph.inputs.iter().any(|id| {
            shapes[id.0]
                .iter()
                .any(|d| d == &RuntimeDimension::Expression(name.clone()))
        });
        if let Some(&(value, axis)) = anonymous_sources.get(name) {
            if direct
                || !graph.inputs.contains(&ValueId(value))
                || shapes.get(value).and_then(|shape| shape.get(axis))
                    != Some(&RuntimeDimension::Unknown)
            {
                return Err(schema(format!(
                    "anonymous source `{name}` must identify an unknown input extent"
                )));
            }
        } else if !direct {
            return Err(schema(format!(
                "runtime dimension `{name}` must occur directly in an input"
            )));
        }
    }
    let lifetimes = crate::backends::memory::lifetimes(&graph, order.iter().copied());
    Ok(RuntimeGraph {
        graph,
        shapes,
        bounds,
        anonymous_sources,
        expressions,
        reshape_modes,
        order,
        lifetimes,
    })
}
