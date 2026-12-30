//! Read and write region programs (runtime version 3).

use super::*;
use crate::runtime::region::{Region, RegionPort, RegionProgram, RegionStep, RegionType};

fn schema(message: impl Into<String>) -> JsonError {
    JsonError::Schema(message.into())
}

fn only_keys(
    object: &BTreeMap<String, JsonValue>,
    keys: &[&str],
    context: &str,
) -> Result<(), JsonError> {
    match object.keys().find(|key| !keys.contains(&key.as_str())) {
        Some(key) => Err(schema(format!("{context} has unknown field `{key}`"))),
        None => Ok(()),
    }
}

fn names(
    object: &BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<Vec<String>, JsonError> {
    expect_array(required(object, key, context)?, key)?
        .iter()
        .map(|value| expect_string(value, &format!("{context} {key}")).map(str::to_owned))
        .collect()
}

pub(crate) fn read_region_program(input: &str) -> Result<RegionProgram, JsonError> {
    let value = Parser::new(input).parse()?;
    let root = expect_object(&value, "region program")?;
    only_keys(root, &["runtime_version", "name", "body"], "region program")?;
    if expect_i64(
        required(root, "runtime_version", "region program")?,
        "runtime_version",
    )? != 3
    {
        return Err(schema("region programs require runtime_version 3"));
    }
    let name = expect_string(required(root, "name", "region program")?, "name")?;
    let body = read_region(required(root, "body", "region program")?, "body")?;
    RegionProgram::new(name, body).map_err(JsonError::Schema)
}

fn read_region(value: &JsonValue, path: &str) -> Result<Region, JsonError> {
    let object = expect_object(value, path)?;
    only_keys(object, &["inputs", "steps", "outputs"], path)?;
    let inputs = expect_array(required(object, "inputs", path)?, "inputs")?
        .iter()
        .map(|port| {
            let port = expect_object(port, &format!("{path} input"))?;
            let context = format!("{path} input");
            only_keys(port, &["name", "dtype", "shape"], &context)?;
            let name = expect_string(required(port, "name", &context)?, "name")?;
            let dtype_name = expect_string(required(port, "dtype", &context)?, "dtype")?;
            let dtype = DType::from_str(dtype_name)
                .ok_or_else(|| schema(format!("{context} `{name}`: unknown dtype {dtype_name}")))?;
            let shape = read_usize_array(required(port, "shape", &context)?, "shape")?;
            Ok(RegionPort::new(name, RegionType::new(dtype, shape)))
        })
        .collect::<Result<_, JsonError>>()?;
    let steps = expect_array(required(object, "steps", path)?, "steps")?
        .iter()
        .enumerate()
        .map(|(index, step)| read_step(step, &format!("{path}.steps[{index}]")))
        .collect::<Result<_, JsonError>>()?;
    Ok(Region {
        inputs,
        steps,
        outputs: names(object, "outputs", path)?,
    })
}

fn read_step(value: &JsonValue, path: &str) -> Result<RegionStep, JsonError> {
    let object = expect_object(value, path)?;
    let kind = expect_string(required(object, "kind", path)?, "kind")?;
    let inputs = names(object, "inputs", path)?;
    let outputs = names(object, "outputs", path)?;
    Ok(match kind {
        "graph" => {
            only_keys(object, &["kind", "inputs", "outputs", "graph"], path)?;
            let graph = required(object, "graph", path)?;
            let fields = expect_object(graph, &format!("{path}.graph"))?;
            if expect_i64(required(fields, "format_version", path)?, "format_version")? != 4
                || fields.contains_key("dimensions")
                || fields.contains_key("runtime_version")
            {
                return Err(schema(format!(
                    "{path}: graphs in regions are concrete JSON v4"
                )));
            }
            RegionStep::Graph {
                graph: read_graph(graph).map_err(|e| schema(format!("{path}.graph: {e}")))?,
                inputs,
                outputs,
            }
        }
        "if" => {
            only_keys(
                object,
                &["kind", "condition", "inputs", "then", "else", "outputs"],
                path,
            )?;
            RegionStep::If {
                condition: expect_string(required(object, "condition", path)?, "condition")?
                    .to_owned(),
                inputs,
                then_region: read_region(required(object, "then", path)?, &format!("{path}.then"))?,
                else_region: read_region(required(object, "else", path)?, &format!("{path}.else"))?,
                outputs,
            }
        }
        "while" => {
            only_keys(
                object,
                &["kind", "inputs", "condition", "body", "outputs"],
                path,
            )?;
            RegionStep::While {
                inputs,
                condition: read_region(
                    required(object, "condition", path)?,
                    &format!("{path}.condition"),
                )?,
                body: read_region(required(object, "body", path)?, &format!("{path}.body"))?,
                outputs,
            }
        }
        other => return Err(schema(format!("{path}: unknown step kind `{other}`"))),
    })
}

fn write_names(json: &mut String, key: &str, names: &[String]) {
    write_quoted(json, key);
    json.push_str(":[");
    for (index, name) in names.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        write_quoted(json, name);
    }
    json.push(']');
}

fn write_region(json: &mut String, region: &Region) {
    json.push_str("{\"inputs\":[");
    for (index, port) in region.inputs.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        json.push_str("{\"name\":");
        write_quoted(json, &port.name);
        json.push_str(",\"dtype\":");
        write_quoted(json, port.ty.dtype.as_str());
        json.push_str(",\"shape\":[");
        let shape: Vec<_> = port.ty.shape.iter().map(usize::to_string).collect();
        json.push_str(&shape.join(","));
        json.push_str("]}");
    }
    json.push_str("],\"steps\":[");
    for (index, step) in region.steps.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        match step {
            RegionStep::Graph {
                graph,
                inputs,
                outputs,
            } => {
                json.push_str("{\"kind\":\"graph\",");
                write_names(json, "inputs", inputs);
                json.push(',');
                write_names(json, "outputs", outputs);
                json.push_str(",\"graph\":");
                json.push_str(to_json(graph).trim_end());
                json.push('}');
            }
            RegionStep::If {
                condition,
                inputs,
                then_region,
                else_region,
                outputs,
            } => {
                json.push_str("{\"kind\":\"if\",\"condition\":");
                write_quoted(json, condition);
                json.push(',');
                write_names(json, "inputs", inputs);
                json.push_str(",\"then\":");
                write_region(json, then_region);
                json.push_str(",\"else\":");
                write_region(json, else_region);
                json.push(',');
                write_names(json, "outputs", outputs);
                json.push('}');
            }
            RegionStep::While {
                inputs,
                condition,
                body,
                outputs,
            } => {
                json.push_str("{\"kind\":\"while\",");
                write_names(json, "inputs", inputs);
                json.push_str(",\"condition\":");
                write_region(json, condition);
                json.push_str(",\"body\":");
                write_region(json, body);
                json.push(',');
                write_names(json, "outputs", outputs);
                json.push('}');
            }
        }
    }
    json.push_str("],");
    write_names(json, "outputs", &region.outputs);
    json.push('}');
}

pub(crate) fn write_region_program(program: &RegionProgram) -> String {
    let mut json = String::from("{\"runtime_version\":3,\"name\":");
    write_quoted(&mut json, program.name());
    json.push_str(",\"body\":");
    write_region(&mut json, program.body());
    json.push_str("}\n");
    json
}
