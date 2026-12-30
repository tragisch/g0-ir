//! Read and write versioned G0-IR JSON documents.
//!
//! Graph layout version [`FORMAT_VERSION`] is written; [`READABLE_FORMAT_VERSIONS`]
//! lists accepted layouts. A graph's opset independently versions its operations.
//! [`declared_dimensions`] lists a template's symbols and [`from_json_with_dimensions`]
//! binds them before graph construction. Use [`crate::Graph::validate`] after reading.
//! [`parse_profile`] and [`write_profile`] handle capability profile documents.
//!
//! # Example
//!
//! ```rust
//! use g0_ir::{DType, Graph, TensorType};
//! use g0_ir::serialization::json::{from_json, to_json};
//!
//! let mut graph = Graph::new("identity");
//! let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
//! graph.set_output(x)?;
//! let restored = from_json(&to_json(&graph))?;
//! restored.validate()?;
//! assert_eq!(restored, graph);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::BTreeMap;
use std::fmt::{self, Write};

mod region;
mod runtime;
pub(crate) use region::{read_region_program, write_region_program};
pub(crate) use runtime::read_runtime_graph;
pub use runtime::template_to_runtime;

pub(crate) fn runtime_version(input: &str) -> Result<i64, JsonError> {
    let value = Parser::new(input).parse()?;
    let root = expect_object(&value, "runtime model")?;
    expect_i64(
        required(root, "runtime_version", "runtime model")?,
        "runtime_version",
    )
}

pub(crate) fn read_scan_model(input: &str) -> Result<crate::ScanModel, JsonError> {
    let value = Parser::new(input).parse()?;
    let root = expect_object(&value, "Scan program")?;
    if expect_i64(
        required(root, "runtime_version", "Scan program")?,
        "runtime_version",
    )? != 2
    {
        return Err(JsonError::Schema("Scan requires runtime_version 2".into()));
    }
    let ports = |name| -> Result<[String; 2], JsonError> {
        let names = expect_array(required(root, name, "Scan program")?, name)?;
        let names: Vec<_> = names
            .iter()
            .map(|v| expect_string(v, name).map(str::to_owned))
            .collect::<Result<_, _>>()?;
        names
            .try_into()
            .map_err(|_| JsonError::Schema(format!("Scan requires two {name}")))
    };
    let length = match required(root, "length", "Scan program")? {
        JsonValue::Null => crate::RuntimeDimension::Unknown,
        JsonValue::String(name) if !name.is_empty() => {
            crate::RuntimeDimension::Expression(name.clone())
        }
        other => crate::RuntimeDimension::Fixed(expect_usize(other, "Scan length")?),
    };
    let body = required(root, "body", "Scan program")?;
    let fields = expect_object(body, "Scan body")?;
    if expect_i64(
        required(fields, "format_version", "Scan body")?,
        "format_version",
    )? != 4
        || fields.contains_key("dimensions")
    {
        return Err(JsonError::Schema(
            "Scan body requires concrete JSON v4".into(),
        ));
    }
    let body = read_graph(body)?;
    crate::ScanModel::new(body, ports("inputs")?, ports("outputs")?, length)
        .map_err(JsonError::Schema)
}

use crate::graph::{
    AttributeValue, ExternalTensorData, Graph, Node, NodeId, Operation, StatePair, TensorData,
    Value, ValueId,
};
use crate::types::{
    DType, LinearQuantization, Quantization, QuantizationGranularity, QuantizationScheme,
    QuantizedStorageDType, TensorType, WeightStorageDType,
};

/// The `format_version` [`to_json`] writes.
// links: DES-JSON-001
// satisfies: REQ-JSON-009
pub const FORMAT_VERSION: u32 = 4;
/// The `format_version`s [`from_json`] reads.
pub const READABLE_FORMAT_VERSIONS: [u32; 4] = [1, 2, 3, 4];
/// The capability profile `profile_version` this crate reads and writes.
pub const PROFILE_VERSION: u32 = 1;

/// Invalid JSON syntax, document schema, version or operation availability.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum JsonError {
    Parse {
        offset: usize,
        message: String,
    },
    Schema(String),
    UnsupportedVersion(i64),
    UnsupportedOpsetVersion(i64),
    RuntimeModel,
    UnsupportedOperationForOpset {
        operation: String,
        opset_version: i64,
    },
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse { offset, message } => write!(f, "JSON parse error at {offset}: {message}"),
            Self::Schema(message) => write!(f, "JSON schema error: {message}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported G0-IR JSON format_version {version}")
            }
            Self::UnsupportedOpsetVersion(version) => {
                write!(f, "unsupported G0-IR opset_version {version}")
            }
            Self::RuntimeModel => f.write_str(
                "runtime model requires runtime-aware execution or explicit specialization",
            ),
            Self::UnsupportedOperationForOpset {
                operation,
                opset_version,
            } => write!(
                f,
                "operation `{operation}` is not available in G0-IR opset_version {opset_version}"
            ),
        }
    }
}

impl std::error::Error for JsonError {}

// links: DES-JSON-001
// links: DES-STA-001
// satisfies: REQ-JSON-001
// satisfies: REQ-JSON-005
// satisfies: REQ-JSON-007
// satisfies: REQ-JSON-008
// satisfies: REQ-STA-006
pub fn to_json(graph: &Graph) -> String {
    let mut json = String::new();
    json.push('{');
    write!(
        &mut json,
        "\"format_version\":{FORMAT_VERSION},\"opset_version\":{}",
        graph.opset_version
    )
    .expect("write to string");
    write_string_field(&mut json, "name", &graph.name, true);
    json.push_str(",\"metadata\":");
    write_string_map(&mut json, &graph.metadata);
    json.push_str(",\"inputs\":");
    write_value_ids(&mut json, &graph.inputs);
    json.push_str(",\"outputs\":");
    write_value_ids(&mut json, &graph.outputs);
    if !graph.state.is_empty() {
        json.push_str(",\"state\":[");
        for (index, pair) in graph.state.iter().enumerate() {
            if index > 0 {
                json.push(',');
            }
            write!(
                &mut json,
                "{{\"input\":{},\"output\":{}",
                pair.input, pair.output
            )
            .expect("write to string");
            if pair.depth != 1 {
                write!(&mut json, ",\"depth\":{}", pair.depth).expect("write to string");
            }
            json.push('}');
        }
        json.push(']');
    }
    json.push_str(",\"values\":[");
    for (index, value) in graph.values.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        json.push('{');
        write_usize_field(&mut json, "id", value.id.0, false);
        json.push_str(",\"name\":");
        write_optional_string(&mut json, value.name.as_deref());
        json.push_str(",\"producer\":");
        match value.producer {
            Some(id) => write!(&mut json, "{}", id.0).expect("write to string"),
            None => json.push_str("null"),
        }
        json.push_str(",\"tensor\":");
        write_tensor(&mut json, &value.tensor);
        json.push_str(",\"data\":");
        write_tensor_data(&mut json, value.data.as_ref());
        json.push('}');
    }
    json.push_str("],\"nodes\":[");
    for (index, node) in graph.nodes.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        json.push('{');
        write_usize_field(&mut json, "id", node.id.0, false);
        json.push_str(",\"name\":");
        write_optional_string(&mut json, node.name.as_deref());
        write_string_field(&mut json, "operation", node.operation.as_str(), true);
        json.push_str(",\"inputs\":");
        write_value_ids(&mut json, &node.inputs);
        json.push_str(",\"outputs\":");
        write_value_ids(&mut json, &node.outputs);
        json.push_str(",\"attributes\":");
        write_attribute_map(&mut json, &node.attributes);
        json.push_str(",\"metadata\":");
        write_string_map(&mut json, &node.metadata);
        json.push('}');
    }
    json.push_str("]}");
    json
}

/// A backend capability profile document (see `docs/specifications/plugin-protocol.md`), parsed but
/// not yet interpreted: names stay strings so unknown entries can be reported.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ProfileDocument {
    pub profile_version: u32,
    pub backend: String,
    /// `g0_ir.format_versions`, if given.
    pub format_versions: Option<Vec<i64>>,
    /// `g0_ir.opset_versions`, if given.
    pub opset_versions: Option<Vec<i64>>,
    /// Optional runtime envelope versions; absence means static graphs only.
    pub runtime_versions: Option<Vec<i64>>,
    pub dtypes: Vec<String>,
    /// Dtypes the backend accepts but computes in a wider type (for example
    /// 16-bit floats run in `float32`); a subset of `dtypes`.
    pub promoted_dtypes: Vec<String>,
    pub supports_quantization: bool,
    pub supports_external_weights: bool,
    /// Storage dtypes of readable external weights, if given.
    pub external_storage_dtypes: Option<Vec<String>>,
    pub requires_constant_data: bool,
    /// Missing in profiles written before the field existed.
    pub supports_multiple_outputs: Option<bool>,
    pub operations: Vec<ProfileOperation>,
}

/// Attribute constraints and named rules for one operation in a capability profile.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ProfileOperation {
    pub name: String,
    /// Attribute name to the values that are allowed for it.
    pub allowed: BTreeMap<String, Vec<AttributeValue>>,
    pub rules: Vec<String>,
}

/// Writes a profile document, one operation per line, keys in a fixed order.
pub fn write_profile(document: &ProfileDocument) -> String {
    let strings = |json: &mut String, list: &[String]| {
        json.push('[');
        for (index, item) in list.iter().enumerate() {
            if index > 0 {
                json.push_str(", ");
            }
            write_quoted(json, item);
        }
        json.push(']');
    };
    let integers = |json: &mut String, list: &[i64]| {
        json.push('[');
        for (index, item) in list.iter().enumerate() {
            if index > 0 {
                json.push_str(", ");
            }
            write!(json, "{item}").expect("write to string");
        }
        json.push(']');
    };
    let mut json = String::from("{\n");
    write!(
        json,
        "  \"profile_version\": {},\n  \"backend\": ",
        document.profile_version
    )
    .expect("write to string");
    write_quoted(&mut json, &document.backend);
    json.push_str(",\n");
    if document.format_versions.is_some()
        || document.opset_versions.is_some()
        || document.runtime_versions.is_some()
    {
        json.push_str("  \"g0_ir\": {");
        if let Some(versions) = &document.format_versions {
            json.push_str("\"format_versions\": ");
            integers(&mut json, versions);
        }
        if let Some(versions) = &document.opset_versions {
            if document.format_versions.is_some() {
                json.push_str(", ");
            }
            json.push_str("\"opset_versions\": ");
            integers(&mut json, versions);
        }
        if let Some(versions) = &document.runtime_versions {
            if document.format_versions.is_some() || document.opset_versions.is_some() {
                json.push_str(", ");
            }
            json.push_str("\"runtime_versions\": ");
            integers(&mut json, versions);
        }
        json.push_str("},\n");
    }
    json.push_str("  \"dtypes\": ");
    strings(&mut json, &document.dtypes);
    json.push_str(",\n  \"promoted_dtypes\": ");
    strings(&mut json, &document.promoted_dtypes);
    write!(
        json,
        ",\n  \"supports_quantization\": {},\n  \"supports_external_weights\": {}",
        document.supports_quantization, document.supports_external_weights
    )
    .expect("write to string");
    if let Some(dtypes) = &document.external_storage_dtypes {
        json.push_str(",\n  \"external_storage_dtypes\": ");
        strings(&mut json, dtypes);
    }
    write!(
        json,
        ",\n  \"requires_constant_data\": {}",
        document.requires_constant_data
    )
    .expect("write to string");
    if let Some(supported) = document.supports_multiple_outputs {
        write!(json, ",\n  \"supports_multiple_outputs\": {supported}").expect("write to string");
    }
    json.push_str(",\n  \"operations\": [");
    for (index, operation) in document.operations.iter().enumerate() {
        json.push_str(if index > 0 { ",\n    " } else { "\n    " });
        json.push_str("{\"name\": ");
        write_quoted(&mut json, &operation.name);
        if !operation.allowed.is_empty() {
            json.push_str(", \"attributes\": {");
            for (index, (name, values)) in operation.allowed.iter().enumerate() {
                if index > 0 {
                    json.push_str(", ");
                }
                write_quoted(&mut json, name);
                json.push_str(": {\"allowed\": [");
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        json.push_str(", ");
                    }
                    write_attribute_value(&mut json, value);
                }
                json.push_str("]}");
            }
            json.push('}');
        }
        if !operation.rules.is_empty() {
            json.push_str(", \"rules\": ");
            strings(&mut json, &operation.rules);
        }
        json.push('}');
    }
    json.push_str(if document.operations.is_empty() {
        "]\n}\n"
    } else {
        "\n  ]\n}\n"
    });
    json
}

/// Parses a capability profile JSON document.
// links: DES-CAP-001
// satisfies: REQ-CAP-001
// satisfies: REQ-CAP-002
// satisfies: REQ-CAP-003
pub fn parse_profile(input: &str) -> Result<ProfileDocument, JsonError> {
    let root = Parser::new(input).parse()?;
    let object = expect_object(&root, "profile")?;
    let version = expect_i64(
        required(object, "profile_version", "profile")?,
        "profile_version",
    )?;
    if version != i64::from(PROFILE_VERSION) {
        return Err(JsonError::UnsupportedVersion(version));
    }
    let integer_list = |list: &JsonValue, context: &str| -> Result<Vec<i64>, JsonError> {
        expect_array(list, context)?
            .iter()
            .map(|item| expect_i64(item, context))
            .collect()
    };
    let string_list = |list: &JsonValue, context: &str| -> Result<Vec<String>, JsonError> {
        expect_array(list, context)?
            .iter()
            .map(|item| expect_string(item, context).map(str::to_string))
            .collect()
    };
    let (format_versions, opset_versions, runtime_versions) = match object.get("g0_ir") {
        None => (None, None, None),
        Some(g0_ir) => {
            let g0_ir = expect_object(g0_ir, "g0_ir")?;
            (
                g0_ir
                    .get("format_versions")
                    .map(|list| integer_list(list, "g0_ir.format_versions"))
                    .transpose()?,
                g0_ir
                    .get("opset_versions")
                    .map(|list| integer_list(list, "g0_ir.opset_versions"))
                    .transpose()?,
                g0_ir
                    .get("runtime_versions")
                    .map(|list| integer_list(list, "g0_ir.runtime_versions"))
                    .transpose()?,
            )
        }
    };
    let external_storage_dtypes = object
        .get("external_storage_dtypes")
        .map(|list| string_list(list, "external_storage_dtypes[]"))
        .transpose()?;
    let supports_multiple_outputs = object
        .get("supports_multiple_outputs")
        .map(|value| expect_bool(value, "supports_multiple_outputs"))
        .transpose()?;
    let mut dtypes = Vec::new();
    for item in expect_array(required(object, "dtypes", "profile")?, "dtypes")? {
        dtypes.push(expect_string(item, "dtypes[]")?.to_string());
    }
    let mut promoted_dtypes = Vec::new();
    if let Some(list) = object.get("promoted_dtypes") {
        for item in expect_array(list, "promoted_dtypes")? {
            promoted_dtypes.push(expect_string(item, "promoted_dtypes[]")?.to_string());
        }
    }
    let mut operations = Vec::new();
    for item in expect_array(required(object, "operations", "profile")?, "operations")? {
        let entry = expect_object(item, "operations[]")?;
        let name = expect_string(
            required(entry, "name", "operations[]")?,
            "operations[].name",
        )?;
        let mut allowed = BTreeMap::new();
        if let Some(attributes) = entry.get("attributes") {
            for (attribute, spec) in expect_object(attributes, "attributes")? {
                let spec = expect_object(spec, "attributes.<name>")?;
                let values =
                    expect_array(required(spec, "allowed", "attributes.<name>")?, "allowed")?;
                let mut list = Vec::new();
                for value in values {
                    list.push(read_attribute_value(value, attribute)?);
                }
                allowed.insert(attribute.clone(), list);
            }
        }
        let mut rules = Vec::new();
        if let Some(list) = entry.get("rules") {
            for rule in expect_array(list, "rules")? {
                rules.push(expect_string(rule, "rules[]")?.to_string());
            }
        }
        operations.push(ProfileOperation {
            name: name.to_string(),
            allowed,
            rules,
        });
    }
    Ok(ProfileDocument {
        profile_version: PROFILE_VERSION,
        format_versions,
        opset_versions,
        runtime_versions,
        external_storage_dtypes,
        supports_multiple_outputs,
        backend: expect_string(required(object, "backend", "profile")?, "backend")?.to_string(),
        dtypes,
        promoted_dtypes,
        supports_quantization: expect_bool(
            required(object, "supports_quantization", "profile")?,
            "supports_quantization",
        )?,
        supports_external_weights: expect_bool(
            required(object, "supports_external_weights", "profile")?,
            "supports_external_weights",
        )?,
        requires_constant_data: expect_bool(
            required(object, "requires_constant_data", "profile")?,
            "requires_constant_data",
        )?,
        operations,
    })
}

/// Checks that `input` is one well-formed JSON value, without reading it as a
/// graph. Not part of the stable API.
#[doc(hidden)]
pub fn check_syntax(input: &str) -> Result<(), JsonError> {
    Parser::new(input).parse().map(|_| ())
}

/// Reads a G0-IR JSON document. A document that declares symbolic
/// `dimensions` is a template: read it with [`from_json_with_dimensions`].
pub fn from_json(input: &str) -> Result<Graph, JsonError> {
    from_json_with_dimensions(input, &BTreeMap::new())
}

/// Returns the symbolic dimension names a document declares in its
/// `dimensions` member, in order (empty for a concrete graph).
pub fn declared_dimensions(input: &str) -> Result<Vec<String>, JsonError> {
    let value = Parser::new(input).parse()?;
    let root = expect_object(&value, "root")?;
    if root.contains_key("runtime_version") {
        return Err(JsonError::RuntimeModel);
    }
    read_declared_dimensions(root)
}

/// Reads a G0-IR JSON template and binds its symbolic dimensions.
///
/// Every name in the document's `dimensions` must be bound in `dimensions`,
/// and every binding must name a declared dimension. Each occurrence of a
/// name, in a tensor `shape`, in an integer-array attribute, or in the
/// values of an inline `int64` constant, is replaced by its size before the
/// document is read, so the result is an ordinary concrete graph.
pub fn from_json_with_dimensions(
    input: &str,
    dimensions: &BTreeMap<String, usize>,
) -> Result<Graph, JsonError> {
    let mut value = Parser::new(input).parse()?;
    specialize_dimensions(&mut value, dimensions)?;
    read_graph(&value)
}

fn read_declared_dimensions(root: &BTreeMap<String, JsonValue>) -> Result<Vec<String>, JsonError> {
    let Some(list) = root.get("dimensions") else {
        return Ok(Vec::new());
    };
    let mut names = Vec::new();
    for entry in expect_array(list, "dimensions")? {
        let name = expect_string(entry, "dimensions[]")?;
        let mut chars = name.chars();
        let valid = chars
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
            && chars.all(|rest| rest.is_ascii_alphanumeric() || rest == '_');
        if !valid {
            return Err(JsonError::Schema(format!(
                "dimension name `{name}` must start with a letter or `_` and contain only letters, digits and `_`"
            )));
        }
        if names.iter().any(|existing| existing == name) {
            return Err(JsonError::Schema(format!(
                "dimension `{name}` is declared twice"
            )));
        }
        names.push(name.to_string());
    }
    Ok(names)
}

// links: DES-JSON-002
// satisfies: REQ-JSON-006
// satisfies: REQ-JSON-013
// satisfies: REQ-JSON-014
fn specialize_dimensions(
    value: &mut JsonValue,
    bindings: &BTreeMap<String, usize>,
) -> Result<(), JsonError> {
    let JsonValue::Object(root) = value else {
        return Err(JsonError::Schema("root must be an object".to_string()));
    };
    if root.contains_key("runtime_version") {
        return Err(JsonError::RuntimeModel);
    }
    let declared = read_declared_dimensions(root)?;
    for name in bindings.keys() {
        if !declared.contains(name) {
            return Err(JsonError::Schema(format!(
                "dimension `{name}` is not declared by the document"
            )));
        }
    }
    let unbound = declared
        .iter()
        .filter(|name| !bindings.contains_key(*name))
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>();
    if !unbound.is_empty() {
        return Err(JsonError::Schema(format!(
            "symbolic dimension {} not bound; specialize the template (CLI: --dim <name>=<size>)",
            unbound.join(", ")
        )));
    }
    root.remove("dimensions");
    if declared.is_empty() {
        return Ok(());
    }
    if root.get("format_version")
        != Some(&JsonValue::Number(JsonNumber::from(
            FORMAT_VERSION as usize,
        )))
    {
        return Err(JsonError::Schema(format!(
            "symbolic dimensions need format_version {FORMAT_VERSION}"
        )));
    }
    let substitute = |entries: &mut Vec<JsonValue>,
                      context: &str,
                      allow_negative: bool|
     -> Result<(), JsonError> {
        for entry in entries {
            if let JsonValue::String(expression) = entry {
                let size = evaluate_dimension(expression, bindings, context)?;
                if size < 0 && !allow_negative {
                    return Err(JsonError::Schema(format!(
                        "`{expression}` in {context} is negative ({size})"
                    )));
                }
                *entry = JsonValue::Number(JsonNumber {
                    text: size.to_string(),
                });
            }
        }
        Ok(())
    };
    if let Some(JsonValue::Array(values)) = root.get_mut("values") {
        for value in values {
            let JsonValue::Object(value) = value else {
                continue;
            };
            if let Some(JsonValue::Object(tensor)) = value.get_mut("tensor") {
                if let Some(JsonValue::Array(shape)) = tensor.get_mut("shape") {
                    substitute(shape, "tensor.shape", false)?;
                }
            }
            if let Some(JsonValue::Object(data)) = value.get_mut("data") {
                let int64_inline = data.get("kind") == Some(&JsonValue::String("inline".into()))
                    && data.get("storage_dtype") == Some(&JsonValue::String("int64".into()));
                if int64_inline {
                    if let Some(JsonValue::Array(values)) = data.get_mut("values") {
                        substitute(values, "value.data.values", true)?;
                    }
                }
            }
        }
    }
    if let Some(JsonValue::Array(nodes)) = root.get_mut("nodes") {
        for node in nodes {
            let JsonValue::Object(node) = node else {
                continue;
            };
            if let Some(JsonValue::Object(attributes)) = node.get_mut("attributes") {
                for (name, attribute) in attributes.iter_mut() {
                    if let JsonValue::Array(entries) = attribute {
                        substitute(entries, &format!("attribute `{name}`"), true)?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Evaluates a dimension expression of a template: a sum or difference of
/// terms, each a product of declared dimension names and non-negative
/// integers (`N`, `B*5`, `N+1`, `B*T-2`). There are no parentheses.
// links: DES-JSON-002
// satisfies: REQ-JSON-006
// satisfies: REQ-JSON-013
pub(crate) fn evaluate_dimension(
    expression: &str,
    bindings: &BTreeMap<String, usize>,
    context: &str,
) -> Result<i64, JsonError> {
    let invalid = || {
        JsonError::Schema(format!(
            "`{expression}` in {context} is not a dimension expression (names and integers joined by `*`, `+`, `-`)"
        ))
    };
    let overflow = || JsonError::Schema(format!("`{expression}` in {context} overflows"));
    let mut total: i64 = 0;
    let mut sign = 1i64;
    let mut rest = expression;
    loop {
        let end = rest.find(['+', '-']).unwrap_or(rest.len());
        let (term, tail) = rest.split_at(end);
        let mut product: i64 = 1;
        for factor in term.split('*').map(str::trim) {
            let value = if factor.chars().all(|c| c.is_ascii_digit()) && !factor.is_empty() {
                factor.parse::<i64>().map_err(|_| overflow())?
            } else if factor
                .chars()
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
                && factor
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                let size = bindings.get(factor).ok_or_else(|| {
                    JsonError::Schema(format!(
                        "`{factor}` in {context} is not a declared dimension"
                    ))
                })?;
                i64::try_from(*size).map_err(|_| overflow())?
            } else {
                return Err(invalid());
            };
            product = product.checked_mul(value).ok_or_else(overflow)?;
        }
        total = total
            .checked_add(sign.checked_mul(product).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        let Some(operator) = tail.chars().next() else {
            break;
        };
        sign = if operator == '+' { 1 } else { -1 };
        rest = &tail[1..];
    }
    Ok(total)
}

// links: DES-JSON-001
// satisfies: REQ-JSON-003
// satisfies: REQ-JSON-004
// satisfies: REQ-JSON-005
// satisfies: REQ-JSON-007
// satisfies: REQ-JSON-008
// satisfies: REQ-JSON-010
// links: DES-DYN-001
// satisfies: REQ-DYN-001
fn read_graph(value: &JsonValue) -> Result<Graph, JsonError> {
    let root = expect_object(value, "root")?;
    if root.contains_key("runtime_version") {
        return Err(JsonError::RuntimeModel);
    }

    let format_version = root
        .get("format_version")
        .map(|version| expect_i64(version, "format_version"))
        .transpose()?
        .unwrap_or(1);
    if !READABLE_FORMAT_VERSIONS
        .iter()
        .any(|version| i64::from(*version) == format_version)
    {
        return Err(JsonError::UnsupportedVersion(format_version));
    }
    let opset_version = root
        .get("opset_version")
        .map(|version| expect_i64(version, "opset_version"))
        .transpose()?
        .unwrap_or(1);
    if format_version >= 2 && !root.contains_key("opset_version") {
        return Err(JsonError::Schema(format!(
            "root is missing `opset_version` for format_version {format_version}"
        )));
    }
    if !matches!(opset_version, 1..=5) {
        return Err(JsonError::UnsupportedOpsetVersion(opset_version));
    }

    let name = expect_string(required(root, "name", "root")?, "name")?.to_string();
    let metadata = read_string_map(required(root, "metadata", "root")?, "metadata")?;
    let inputs = read_value_ids(required(root, "inputs", "root")?, "inputs")?;
    let outputs = read_value_ids(required(root, "outputs", "root")?, "outputs")?;
    let values = read_values(
        required(root, "values", "root")?,
        format_version >= 2,
        format_version,
    )?;
    let nodes = read_nodes(required(root, "nodes", "root")?, opset_version)?;

    let state = match root.get("state") {
        Some(list) => read_state(list, inputs.len(), outputs.len())?,
        None => Vec::new(),
    };

    check_references(&inputs, &outputs, &values, &nodes)?;
    reject_opset1_batched_matmul(opset_version, &values, &nodes)?;

    Ok(Graph {
        name,
        opset_version: opset_version as u32,
        values,
        nodes,
        inputs,
        outputs,
        metadata,
        state,
    })
}

// links: DES-STA-001
// satisfies: REQ-STA-006
fn read_state(
    value: &JsonValue,
    input_count: usize,
    output_count: usize,
) -> Result<Vec<StatePair>, JsonError> {
    let mut pairs = Vec::new();
    for entry in expect_array(value, "state")? {
        let object = expect_object(entry, "state[]")?;
        let input = expect_usize(required(object, "input", "state[]")?, "state[].input")?;
        let output = expect_usize(required(object, "output", "state[]")?, "state[].output")?;
        if input >= input_count {
            return Err(JsonError::Schema(format!(
                "state[].input {input} is not a position in `inputs`"
            )));
        }
        if output >= output_count {
            return Err(JsonError::Schema(format!(
                "state[].output {output} is not a position in `outputs`"
            )));
        }
        let depth = match object.get("depth") {
            Some(depth) => expect_usize(depth, "state[].depth")?,
            None => 1,
        };
        if depth == 0 {
            return Err(JsonError::Schema(
                "state[].depth must be at least 1".to_string(),
            ));
        }
        pairs.push(StatePair::new(input, output).with_depth(depth));
    }
    Ok(pairs)
}

fn write_tensor(json: &mut String, tensor: &TensorType) {
    json.push('{');
    write_string_field(json, "dtype", tensor.dtype.as_str(), false);
    json.push_str(",\"shape\":[");
    for (index, dim) in tensor.shape.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        write!(json, "{dim}").expect("write to string");
    }
    json.push_str("],\"layout\":");
    write_optional_string(json, tensor.layout.as_deref());
    json.push_str(",\"quantization\":");
    write_quantization(json, tensor.quantization.as_ref());
    json.push_str(",\"name\":");
    write_optional_string(json, tensor.name.as_deref());
    json.push('}');
}

// links: DES-QNT-001
// satisfies: REQ-QNT-001
fn write_quantization(json: &mut String, quantization: Option<&Quantization>) {
    match quantization {
        None => json.push_str("null"),
        Some(Quantization::Legacy(value)) => {
            json.push_str("{\"kind\":\"legacy\",\"value\":");
            write_quoted(json, value);
            json.push('}');
        }
        Some(Quantization::Linear(spec)) => {
            json.push_str("{\"kind\":\"linear\",\"storage_dtype\":");
            write_quoted(json, spec.storage_dtype.as_str());
            json.push_str(",\"scheme\":");
            write_quoted(json, spec.scheme.as_str());
            json.push_str(",\"granularity\":");
            match &spec.granularity {
                QuantizationGranularity::PerTensor => {
                    json.push_str("{\"kind\":\"per_tensor\"}");
                }
                QuantizationGranularity::PerChannel { axis } => {
                    write!(json, "{{\"kind\":\"per_channel\",\"axis\":{axis}}}")
                        .expect("write to string");
                }
                QuantizationGranularity::PerBlock { axis, block_size } => {
                    write!(
                        json,
                        "{{\"kind\":\"per_block\",\"axis\":{axis},\"block_size\":{block_size}}}"
                    )
                    .expect("write to string");
                }
            }
            json.push_str(",\"scales\":[");
            for (index, scale) in spec.scales.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                write_f32(json, *scale, "quantization scale");
            }
            json.push_str("],\"zero_points\":");
            match &spec.zero_points {
                None => json.push_str("null"),
                Some(zero_points) => {
                    json.push('[');
                    for (index, zero_point) in zero_points.iter().enumerate() {
                        if index > 0 {
                            json.push(',');
                        }
                        write!(json, "{zero_point}").expect("write to string");
                    }
                    json.push(']');
                }
            }
            json.push('}');
        }
    }
}

fn write_tensor_data(json: &mut String, data: Option<&TensorData>) {
    match data {
        None => json.push_str("null"),
        Some(TensorData::Float32(values)) => {
            json.push_str("{\"kind\":\"inline\",\"storage_dtype\":\"float32\",\"values\":[");
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                write_f32(json, *value, "tensor data");
            }
            json.push_str("]}");
        }
        Some(TensorData::Float64(values)) => {
            json.push_str("{\"kind\":\"inline\",\"storage_dtype\":\"float64\",\"values\":[");
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                write_float(json, *value);
            }
            json.push_str("]}");
        }
        Some(TensorData::Int64(values)) => {
            json.push_str("{\"kind\":\"inline\",\"storage_dtype\":\"int64\",\"values\":[");
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                write!(json, "{value}").expect("write to string");
            }
            json.push_str("]}");
        }
        Some(TensorData::Bool(values)) => {
            json.push_str("{\"kind\":\"inline\",\"storage_dtype\":\"bool\",\"values\":[");
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                json.push_str(if *value { "true" } else { "false" });
            }
            json.push_str("]}");
        }
        Some(TensorData::External(reference)) => {
            json.push_str("{\"kind\":\"external\",\"package\":");
            write_quoted(json, &reference.package);
            write!(
                json,
                ",\"offset\":{},\"byte_length\":{},\"element_count\":{}",
                reference.offset, reference.byte_length, reference.element_count
            )
            .expect("write to string");
            json.push_str(",\"storage_dtype\":");
            write_quoted(json, reference.storage_dtype.as_str());
            json.push('}');
        }
    }
}

fn write_f32(json: &mut String, value: f32, context: &str) {
    assert!(
        value.is_finite(),
        "G0-IR JSON cannot encode non-finite {context}"
    );
    let value = value.to_string();
    json.push_str(&value);
    if !value.contains(['.', 'e', 'E']) {
        json.push_str(".0");
    }
}

// links: DES-JSON-001
// satisfies: REQ-JSON-012
pub(crate) fn write_attribute_map(
    json: &mut String,
    attributes: &BTreeMap<String, AttributeValue>,
) {
    json.push('{');
    for (index, (key, value)) in attributes.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        write_quoted(json, key);
        json.push(':');
        write_attribute_value(json, value);
    }
    json.push('}');
}

fn write_attribute_value(json: &mut String, value: &AttributeValue) {
    match value {
        AttributeValue::Int(value) => write!(json, "{value}").expect("write to string"),
        AttributeValue::Float(value) => write_float(json, *value),
        AttributeValue::Bool(value) => json.push_str(if *value { "true" } else { "false" }),
        AttributeValue::String(value) => write_quoted(json, value),
        AttributeValue::Ints(values) => {
            json.push('[');
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                write!(json, "{value}").expect("write to string");
            }
            json.push(']');
        }
        AttributeValue::Floats(values) => {
            json.push('[');
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                write_float(json, *value);
            }
            json.push(']');
        }
    }
}

fn write_float(json: &mut String, value: f64) {
    assert!(
        value.is_finite(),
        "G0-IR JSON cannot encode non-finite float attributes"
    );
    let value = value.to_string();
    json.push_str(&value);
    if !value.contains(['.', 'e', 'E']) {
        json.push_str(".0");
    }
}

// links: DES-JSON-001
// satisfies: REQ-JSON-011
fn write_string_map(json: &mut String, map: &BTreeMap<String, String>) {
    json.push('{');
    for (index, (key, value)) in map.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        write_quoted(json, key);
        json.push(':');
        write_quoted(json, value);
    }
    json.push('}');
}

fn write_value_ids(json: &mut String, values: &[ValueId]) {
    json.push('[');
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        write!(json, "{}", value.0).expect("write to string");
    }
    json.push(']');
}

fn write_string_field(json: &mut String, key: &str, value: &str, with_leading_comma: bool) {
    if with_leading_comma {
        json.push(',');
    }
    write_quoted(json, key);
    json.push(':');
    write_quoted(json, value);
}

fn write_usize_field(json: &mut String, key: &str, value: usize, with_leading_comma: bool) {
    if with_leading_comma {
        json.push(',');
    }
    write_quoted(json, key);
    json.push(':');
    write!(json, "{value}").expect("write to string");
}

fn write_optional_string(json: &mut String, value: Option<&str>) {
    match value {
        Some(value) => write_quoted(json, value),
        None => json.push_str("null"),
    }
}

// links: DES-JSON-001
// satisfies: REQ-JSON-011
fn write_quoted(json: &mut String, value: &str) {
    json.push('"');
    for ch in value.chars() {
        match ch {
            '"' => json.push_str("\\\""),
            '\\' => json.push_str("\\\\"),
            '\n' => json.push_str("\\n"),
            '\r' => json.push_str("\\r"),
            '\t' => json.push_str("\\t"),
            ch if ch.is_control() => write!(json, "\\u{:04x}", ch as u32).expect("write to string"),
            ch => json.push(ch),
        }
    }
    json.push('"');
}

fn read_values(
    value: &JsonValue,
    require_data: bool,
    format_version: i64,
) -> Result<Vec<Value>, JsonError> {
    let array = expect_array(value, "values")?;
    let mut values = Vec::with_capacity(array.len());
    for (index, value) in array.iter().enumerate() {
        let object = expect_object(value, "values[]")?;
        let id = ValueId(expect_usize(required(object, "id", "value")?, "value.id")?);
        if id.0 != index {
            return Err(JsonError::Schema(format!(
                "value id {} does not match array index {index}",
                id.0
            )));
        }
        values.push(Value {
            id,
            name: expect_optional_string(required(object, "name", "value")?, "value.name")?,
            producer: expect_optional_usize(
                required(object, "producer", "value")?,
                "value.producer",
            )?
            .map(NodeId),
            tensor: read_tensor(required(object, "tensor", "value")?, format_version)?,
            data: match object.get("data") {
                Some(data) => read_tensor_data(data, "value.data", format_version)?,
                None if require_data => {
                    return Err(JsonError::Schema("value is missing `data`".to_string()));
                }
                None => None,
            },
        });
    }
    Ok(values)
}

// links: DES-JSON-001
// satisfies: REQ-JSON-010
// satisfies: REQ-JSON-012
fn read_tensor_data(
    value: &JsonValue,
    context: &str,
    format_version: i64,
) -> Result<Option<TensorData>, JsonError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Array(values) if format_version < i64::from(FORMAT_VERSION) => {
            let mut output = Vec::with_capacity(values.len());
            for value in values {
                let JsonValue::Number(number) = value else {
                    return Err(JsonError::Schema(format!(
                        "{context} must be null or an array of numbers"
                    )));
                };
                let value = number.as_f64(context)? as f32;
                if !value.is_finite() {
                    return Err(JsonError::Schema(format!(
                        "{context} values must fit into finite float32"
                    )));
                }
                output.push(value);
            }
            Ok(Some(TensorData::Float32(output)))
        }
        JsonValue::Object(object) if format_version >= i64::from(FORMAT_VERSION) => {
            let kind = expect_string(required(object, "kind", context)?, "value.data.kind")?;
            match kind {
                "inline" => {
                    let storage_dtype = expect_string(
                        required(object, "storage_dtype", context)?,
                        "value.data.storage_dtype",
                    )?;
                    let values =
                        expect_array(required(object, "values", context)?, "value.data.values")?;
                    match storage_dtype {
                        "float32" => {
                            let mut output = Vec::with_capacity(values.len());
                            for value in values {
                                let JsonValue::Number(number) = value else {
                                    return Err(JsonError::Schema(
                                        "value.data.values must contain numbers".to_string(),
                                    ));
                                };
                                let value = number.as_f64("value.data.values")? as f32;
                                if !value.is_finite() {
                                    return Err(JsonError::Schema(
                                        "value.data.values must fit into finite float32"
                                            .to_string(),
                                    ));
                                }
                                output.push(value);
                            }
                            Ok(Some(TensorData::Float32(output)))
                        }
                        "float64" => {
                            let mut output = Vec::with_capacity(values.len());
                            for value in values {
                                let JsonValue::Number(number) = value else {
                                    return Err(JsonError::Schema(
                                        "value.data.values must contain numbers".to_string(),
                                    ));
                                };
                                output.push(number.as_f64("value.data.values")?);
                            }
                            Ok(Some(TensorData::Float64(output)))
                        }
                        "int64" => {
                            let mut output = Vec::with_capacity(values.len());
                            for value in values {
                                let JsonValue::Number(number) = value else {
                                    return Err(JsonError::Schema(
                                        "value.data.values must contain integers".to_string(),
                                    ));
                                };
                                output.push(number.as_i64("value.data.values")?);
                            }
                            Ok(Some(TensorData::Int64(output)))
                        }
                        "bool" => {
                            let mut output = Vec::with_capacity(values.len());
                            for value in values {
                                let JsonValue::Bool(value) = value else {
                                    return Err(JsonError::Schema(
                                        "value.data.values must contain booleans".to_string(),
                                    ));
                                };
                                output.push(*value);
                            }
                            Ok(Some(TensorData::Bool(output)))
                        }
                        _ => Err(JsonError::Schema(
                            "inline value.data supports float32, float64, int64, and bool"
                                .to_string(),
                        )),
                    }
                }
                "external" => {
                    let storage_dtype = WeightStorageDType::from_str(expect_string(
                        required(object, "storage_dtype", context)?,
                        "value.data.storage_dtype",
                    )?)
                    .ok_or_else(|| {
                        JsonError::Schema("unknown value.data storage_dtype".to_string())
                    })?;
                    Ok(Some(TensorData::External(ExternalTensorData {
                        package: expect_string(
                            required(object, "package", context)?,
                            "value.data.package",
                        )?
                        .to_string(),
                        offset: expect_u64(
                            required(object, "offset", context)?,
                            "value.data.offset",
                        )?,
                        byte_length: expect_u64(
                            required(object, "byte_length", context)?,
                            "value.data.byte_length",
                        )?,
                        element_count: expect_usize(
                            required(object, "element_count", context)?,
                            "value.data.element_count",
                        )?,
                        storage_dtype,
                    })))
                }
                _ => Err(JsonError::Schema(format!(
                    "unknown value.data kind `{kind}`"
                ))),
            }
        }
        JsonValue::Array(_) => Err(JsonError::Schema(format!(
            "{context} arrays require format_version 1, 2, or 3"
        ))),
        JsonValue::Object(_) => Err(JsonError::Schema(format!(
            "{context} objects require format_version 4"
        ))),
        _ => Err(JsonError::Schema(format!(
            "{context} must be null, an array of numbers, or a tagged object"
        ))),
    }
}

fn read_nodes(value: &JsonValue, opset_version: i64) -> Result<Vec<Node>, JsonError> {
    let array = expect_array(value, "nodes")?;
    let mut nodes = Vec::with_capacity(array.len());
    for (index, value) in array.iter().enumerate() {
        let object = expect_object(value, "nodes[]")?;
        let id = NodeId(expect_usize(required(object, "id", "node")?, "node.id")?);
        if id.0 != index {
            return Err(JsonError::Schema(format!(
                "node id {} does not match array index {index}",
                id.0
            )));
        }
        let operation_name =
            expect_string(required(object, "operation", "node")?, "node.operation")?;
        let operation = Operation::from_str(operation_name)
            .ok_or_else(|| JsonError::Schema(format!("unknown operation `{operation_name}`")))?;
        if operation.minimum_opset_version() as i64 > opset_version {
            return Err(JsonError::UnsupportedOperationForOpset {
                operation: operation_name.to_string(),
                opset_version,
            });
        }
        nodes.push(Node {
            id,
            name: expect_optional_string(required(object, "name", "node")?, "node.name")?,
            operation,
            inputs: read_value_ids(required(object, "inputs", "node")?, "node.inputs")?,
            outputs: read_value_ids(required(object, "outputs", "node")?, "node.outputs")?,
            attributes: read_attribute_map(required(object, "attributes", "node")?)?,
            metadata: read_string_map(required(object, "metadata", "node")?, "node.metadata")?,
        });
    }
    Ok(nodes)
}

fn reject_opset1_batched_matmul(
    opset_version: i64,
    values: &[Value],
    nodes: &[Node],
) -> Result<(), JsonError> {
    if opset_version != 1 {
        return Ok(());
    }

    for node in nodes {
        if node.operation != Operation::MatMul || node.inputs.len() != 2 {
            continue;
        }
        let left = &values[node.inputs[0].0];
        let right = &values[node.inputs[1].0];
        if left.tensor.shape.len() > 2 || right.tensor.shape.len() > 2 {
            return Err(JsonError::UnsupportedOperationForOpset {
                operation: node.operation.as_str().to_string(),
                opset_version,
            });
        }
    }
    Ok(())
}

fn read_tensor(value: &JsonValue, format_version: i64) -> Result<TensorType, JsonError> {
    let object = expect_object(value, "tensor")?;
    let dtype_name = expect_string(required(object, "dtype", "tensor")?, "tensor.dtype")?;
    let dtype = DType::from_str(dtype_name)
        .ok_or_else(|| JsonError::Schema(format!("unknown dtype `{dtype_name}`")))?;
    Ok(TensorType {
        dtype,
        shape: read_usize_array(required(object, "shape", "tensor")?, "tensor.shape")?,
        layout: expect_optional_string(required(object, "layout", "tensor")?, "tensor.layout")?,
        quantization: read_quantization(
            required(object, "quantization", "tensor")?,
            format_version,
        )?,
        name: expect_optional_string(required(object, "name", "tensor")?, "tensor.name")?,
    })
}

// links: DES-QNT-001
// satisfies: REQ-QNT-001
// links: DES-JSON-001
// satisfies: REQ-JSON-010
fn read_quantization(
    value: &JsonValue,
    format_version: i64,
) -> Result<Option<Quantization>, JsonError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::String(value) if format_version < 3 => {
            Ok(Some(Quantization::Legacy(value.clone())))
        }
        JsonValue::String(_) => Err(JsonError::Schema(
            "tensor.quantization must be null or an object in format_version 3 or later"
                .to_string(),
        )),
        JsonValue::Object(object) if format_version >= 3 => {
            let kind = expect_string(
                required(object, "kind", "tensor.quantization")?,
                "tensor.quantization.kind",
            )?;
            match kind {
                "legacy" => Ok(Some(Quantization::Legacy(
                    expect_string(
                        required(object, "value", "tensor.quantization")?,
                        "tensor.quantization.value",
                    )?
                    .to_string(),
                ))),
                "linear" => Ok(Some(Quantization::Linear(LinearQuantization {
                    storage_dtype: QuantizedStorageDType::from_str(expect_string(
                        required(object, "storage_dtype", "tensor.quantization")?,
                        "tensor.quantization.storage_dtype",
                    )?)
                    .ok_or_else(|| {
                        JsonError::Schema("unknown quantization storage_dtype".to_string())
                    })?,
                    scheme: QuantizationScheme::from_str(expect_string(
                        required(object, "scheme", "tensor.quantization")?,
                        "tensor.quantization.scheme",
                    )?)
                    .ok_or_else(|| JsonError::Schema("unknown quantization scheme".to_string()))?,
                    granularity: read_quantization_granularity(required(
                        object,
                        "granularity",
                        "tensor.quantization",
                    )?)?,
                    scales: read_f32_array(
                        required(object, "scales", "tensor.quantization")?,
                        "tensor.quantization.scales",
                    )?,
                    zero_points: read_optional_i32_array(
                        required(object, "zero_points", "tensor.quantization")?,
                        "tensor.quantization.zero_points",
                    )?,
                }))),
                _ => Err(JsonError::Schema(format!(
                    "unknown quantization kind `{kind}`"
                ))),
            }
        }
        JsonValue::Object(_) => Err(JsonError::Schema(
            "tensor.quantization object requires format_version 3 or later".to_string(),
        )),
        _ => Err(JsonError::Schema(
            "tensor.quantization must be null, a legacy string, or an object".to_string(),
        )),
    }
}

fn read_quantization_granularity(value: &JsonValue) -> Result<QuantizationGranularity, JsonError> {
    let object = expect_object(value, "tensor.quantization.granularity")?;
    let kind = expect_string(
        required(object, "kind", "tensor.quantization.granularity")?,
        "tensor.quantization.granularity.kind",
    )?;
    match kind {
        "per_tensor" => Ok(QuantizationGranularity::PerTensor),
        "per_channel" => Ok(QuantizationGranularity::PerChannel {
            axis: expect_usize(
                required(object, "axis", "tensor.quantization.granularity")?,
                "tensor.quantization.granularity.axis",
            )?,
        }),
        "per_block" => Ok(QuantizationGranularity::PerBlock {
            axis: expect_usize(
                required(object, "axis", "tensor.quantization.granularity")?,
                "tensor.quantization.granularity.axis",
            )?,
            block_size: expect_usize(
                required(object, "block_size", "tensor.quantization.granularity")?,
                "tensor.quantization.granularity.block_size",
            )?,
        }),
        _ => Err(JsonError::Schema(format!(
            "unknown quantization granularity `{kind}`"
        ))),
    }
}

fn read_f32_array(value: &JsonValue, context: &str) -> Result<Vec<f32>, JsonError> {
    expect_array(value, context)?
        .iter()
        .map(|value| {
            let JsonValue::Number(number) = value else {
                return Err(JsonError::Schema(format!("{context} must contain numbers")));
            };
            let value = number.as_f64(context)? as f32;
            if !value.is_finite() {
                return Err(JsonError::Schema(format!(
                    "{context} values must fit into finite float32"
                )));
            }
            Ok(value)
        })
        .collect()
}

fn read_optional_i32_array(
    value: &JsonValue,
    context: &str,
) -> Result<Option<Vec<i32>>, JsonError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Array(values) => values
            .iter()
            .map(|value| {
                let integer = expect_i64(value, context)?;
                i32::try_from(integer)
                    .map_err(|_| JsonError::Schema(format!("{context} values must fit into int32")))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        _ => Err(JsonError::Schema(format!(
            "{context} must be null or an array"
        ))),
    }
}

fn read_attribute_map(value: &JsonValue) -> Result<BTreeMap<String, AttributeValue>, JsonError> {
    let object = expect_object(value, "attributes")?;
    let mut attributes = BTreeMap::new();
    for (key, value) in object {
        attributes.insert(key.clone(), read_attribute_value(value, key)?);
    }
    Ok(attributes)
}

// links: DES-JSON-001
// satisfies: REQ-JSON-012
fn read_attribute_value(value: &JsonValue, name: &str) -> Result<AttributeValue, JsonError> {
    match value {
        JsonValue::Bool(value) => Ok(AttributeValue::Bool(*value)),
        JsonValue::String(value) => Ok(AttributeValue::String(value.clone())),
        JsonValue::Number(number) if number.is_integer() => {
            Ok(AttributeValue::Int(number.as_i64(name)?))
        }
        JsonValue::Number(number) => Ok(AttributeValue::Float(number.as_f64(name)?)),
        JsonValue::Array(values) => {
            if values
                .iter()
                .all(|value| matches!(value, JsonValue::Number(number) if number.is_integer()))
            {
                let mut output = Vec::with_capacity(values.len());
                for value in values {
                    let JsonValue::Number(number) = value else {
                        unreachable!("checked above");
                    };
                    output.push(number.as_i64(name)?);
                }
                Ok(AttributeValue::Ints(output))
            } else if values
                .iter()
                .all(|value| matches!(value, JsonValue::Number(_)))
            {
                let mut output = Vec::with_capacity(values.len());
                for value in values {
                    let JsonValue::Number(number) = value else {
                        unreachable!("checked above");
                    };
                    output.push(number.as_f64(name)?);
                }
                Ok(AttributeValue::Floats(output))
            } else {
                Err(JsonError::Schema(format!(
                    "attribute `{name}` arrays must contain only numbers"
                )))
            }
        }
        JsonValue::Null | JsonValue::Object(_) => Err(JsonError::Schema(format!(
            "attribute `{name}` has unsupported JSON value"
        ))),
    }
}

fn read_string_map(
    value: &JsonValue,
    context: &str,
) -> Result<BTreeMap<String, String>, JsonError> {
    let object = expect_object(value, context)?;
    let mut map = BTreeMap::new();
    for (key, value) in object {
        map.insert(key.clone(), expect_string(value, context)?.to_string());
    }
    Ok(map)
}

fn read_value_ids(value: &JsonValue, context: &str) -> Result<Vec<ValueId>, JsonError> {
    read_usize_array(value, context).map(|values| values.into_iter().map(ValueId).collect())
}

fn read_usize_array(value: &JsonValue, context: &str) -> Result<Vec<usize>, JsonError> {
    let array = expect_array(value, context)?;
    array
        .iter()
        .map(|value| expect_usize(value, context))
        .collect()
}

// links: DES-JSON-001
// satisfies: REQ-JSON-003
fn check_references(
    inputs: &[ValueId],
    outputs: &[ValueId],
    values: &[Value],
    nodes: &[Node],
) -> Result<(), JsonError> {
    for value in inputs.iter().chain(outputs.iter()) {
        check_value_id(*value, values, "graph input/output")?;
    }
    for value in values {
        if let Some(producer) = value.producer {
            check_node_id(producer, nodes, "value producer")?;
        }
    }
    for node in nodes {
        for input in &node.inputs {
            check_value_id(*input, values, "node input")?;
        }
        for output in &node.outputs {
            check_value_id(*output, values, "node output")?;
        }
    }
    Ok(())
}

fn check_value_id(value: ValueId, values: &[Value], context: &str) -> Result<(), JsonError> {
    if value.0 < values.len() {
        Ok(())
    } else {
        Err(JsonError::Schema(format!(
            "{context} references unknown value v{}",
            value.0
        )))
    }
}

fn check_node_id(node: NodeId, nodes: &[Node], context: &str) -> Result<(), JsonError> {
    if node.0 < nodes.len() {
        Ok(())
    } else {
        Err(JsonError::Schema(format!(
            "{context} references unknown node n{}",
            node.0
        )))
    }
}

fn required<'a>(
    object: &'a BTreeMap<String, JsonValue>,
    key: &str,
    context: &str,
) -> Result<&'a JsonValue, JsonError> {
    object
        .get(key)
        .ok_or_else(|| JsonError::Schema(format!("{context} is missing `{key}`")))
}

fn expect_object<'a>(
    value: &'a JsonValue,
    context: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, JsonError> {
    match value {
        JsonValue::Object(value) => Ok(value),
        _ => Err(JsonError::Schema(format!("{context} must be an object"))),
    }
}

fn expect_array<'a>(value: &'a JsonValue, context: &str) -> Result<&'a [JsonValue], JsonError> {
    match value {
        JsonValue::Array(value) => Ok(value),
        _ => Err(JsonError::Schema(format!("{context} must be an array"))),
    }
}

fn expect_string<'a>(value: &'a JsonValue, context: &str) -> Result<&'a str, JsonError> {
    match value {
        JsonValue::String(value) => Ok(value),
        _ => Err(JsonError::Schema(format!("{context} must be a string"))),
    }
}

fn expect_optional_string(value: &JsonValue, context: &str) -> Result<Option<String>, JsonError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::String(value) => Ok(Some(value.clone())),
        _ => Err(JsonError::Schema(format!(
            "{context} must be a string or null"
        ))),
    }
}

fn expect_optional_usize(value: &JsonValue, context: &str) -> Result<Option<usize>, JsonError> {
    match value {
        JsonValue::Null => Ok(None),
        _ => expect_usize(value, context).map(Some),
    }
}

fn expect_i64(value: &JsonValue, context: &str) -> Result<i64, JsonError> {
    match value {
        JsonValue::Number(value) if value.is_integer() => value.as_i64(context),
        _ => Err(JsonError::Schema(format!("{context} must be an integer"))),
    }
}

fn expect_u64(value: &JsonValue, context: &str) -> Result<u64, JsonError> {
    match value {
        JsonValue::Number(value) if value.is_integer() => value
            .text
            .parse::<u64>()
            .map_err(|_| JsonError::Schema(format!("{context} must fit into u64"))),
        _ => Err(JsonError::Schema(format!("{context} must be an integer"))),
    }
}

fn expect_bool(value: &JsonValue, context: &str) -> Result<bool, JsonError> {
    match value {
        JsonValue::Bool(value) => Ok(*value),
        _ => Err(JsonError::Schema(format!("{context} must be a boolean"))),
    }
}

fn expect_usize(value: &JsonValue, context: &str) -> Result<usize, JsonError> {
    let value = expect_i64(value, context)?;
    usize::try_from(value)
        .map_err(|_| JsonError::Schema(format!("{context} must be a non-negative integer")))
}

#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(JsonNumber),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

#[derive(Clone, Debug, PartialEq)]
struct JsonNumber {
    text: String,
}

impl From<usize> for JsonNumber {
    fn from(value: usize) -> Self {
        Self {
            text: value.to_string(),
        }
    }
}

impl JsonNumber {
    fn is_integer(&self) -> bool {
        !self.text.contains('.') && !self.text.contains('e') && !self.text.contains('E')
    }

    fn as_i64(&self, context: &str) -> Result<i64, JsonError> {
        self.text
            .parse::<i64>()
            .map_err(|_| JsonError::Schema(format!("{context} must fit into i64")))
    }

    fn as_f64(&self, context: &str) -> Result<f64, JsonError> {
        let value = self
            .text
            .parse::<f64>()
            .map_err(|_| JsonError::Schema(format!("{context} must be a valid float")))?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(JsonError::Schema(format!("{context} must be finite")))
        }
    }
}

struct Parser<'a> {
    input: &'a str,
    offset: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self { input, offset: 0 }
    }

    // links: DES-JSON-001
    // satisfies: REQ-JSON-002
    fn parse(mut self) -> Result<JsonValue, JsonError> {
        let value = self.parse_value()?;
        self.skip_whitespace();
        if self.offset == self.input.len() {
            Ok(value)
        } else {
            Err(self.error("trailing characters"))
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, JsonError> {
        self.skip_whitespace();
        match self.peek() {
            Some('n') => self.parse_literal("null", JsonValue::Null),
            Some('t') => self.parse_literal("true", JsonValue::Bool(true)),
            Some('f') => self.parse_literal("false", JsonValue::Bool(false)),
            Some('"') => self.parse_string().map(JsonValue::String),
            Some('[') => self.parse_array(),
            Some('{') => self.parse_object(),
            Some('-' | '0'..='9') => self.parse_number().map(JsonValue::Number),
            Some(_) => Err(self.error("expected JSON value")),
            None => Err(self.error("unexpected end of input")),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: JsonValue) -> Result<JsonValue, JsonError> {
        if self.input[self.offset..].starts_with(literal) {
            self.offset += literal.len();
            Ok(value)
        } else {
            Err(self.error("invalid literal"))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, JsonError> {
        self.expect_char('{')?;
        let mut object = BTreeMap::new();
        self.skip_whitespace();
        if self.consume_char('}') {
            return Ok(JsonValue::Object(object));
        }

        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            if object.contains_key(&key) {
                return Err(self.error("duplicate object member"));
            }
            self.skip_whitespace();
            self.expect_char(':')?;
            let value = self.parse_value()?;
            object.insert(key, value);
            self.skip_whitespace();
            if self.consume_char('}') {
                break;
            }
            self.expect_char(',')?;
        }

        Ok(JsonValue::Object(object))
    }

    fn parse_array(&mut self) -> Result<JsonValue, JsonError> {
        self.expect_char('[')?;
        let mut array = Vec::new();
        self.skip_whitespace();
        if self.consume_char(']') {
            return Ok(JsonValue::Array(array));
        }

        loop {
            array.push(self.parse_value()?);
            self.skip_whitespace();
            if self.consume_char(']') {
                break;
            }
            self.expect_char(',')?;
        }

        Ok(JsonValue::Array(array))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.expect_char('"')?;
        let mut output = String::new();
        loop {
            let Some(ch) = self.next_char() else {
                return Err(self.error("unterminated string"));
            };
            match ch {
                '"' => return Ok(output),
                '\\' => output.push(self.parse_escape()?),
                ch if ch.is_control() => return Err(self.error("control character in string")),
                ch => output.push(ch),
            }
        }
    }

    fn parse_escape(&mut self) -> Result<char, JsonError> {
        let Some(ch) = self.next_char() else {
            return Err(self.error("unterminated escape"));
        };
        match ch {
            '"' => Ok('"'),
            '\\' => Ok('\\'),
            '/' => Ok('/'),
            'b' => Ok('\u{0008}'),
            'f' => Ok('\u{000c}'),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            'u' => self.parse_unicode_escape(),
            _ => Err(self.error("invalid string escape")),
        }
    }

    // links: DES-JSON-001
    // satisfies: REQ-JSON-011
    fn parse_unicode_escape(&mut self) -> Result<char, JsonError> {
        let value = self.read_hex4()?;
        match value {
            0xd800..=0xdbff => {
                if !self.consume_char('\\') || !self.consume_char('u') {
                    return Err(self.error("high surrogate must be followed by a low surrogate"));
                }
                let low = self.read_hex4()?;
                if !(0xdc00..=0xdfff).contains(&low) {
                    return Err(self.error("invalid low surrogate"));
                }
                let scalar = 0x10000 + ((value - 0xd800) << 10) + (low - 0xdc00);
                char::from_u32(scalar)
                    .ok_or_else(|| self.error("invalid unicode escape scalar value"))
            }
            0xdc00..=0xdfff => Err(self.error("unexpected low surrogate")),
            _ => char::from_u32(value)
                .ok_or_else(|| self.error("invalid unicode escape scalar value")),
        }
    }

    fn read_hex4(&mut self) -> Result<u32, JsonError> {
        let mut value = 0u32;
        for _ in 0..4 {
            let Some(ch) = self.next_char() else {
                return Err(self.error("unterminated unicode escape"));
            };
            value <<= 4;
            value += ch
                .to_digit(16)
                .ok_or_else(|| self.error("invalid unicode escape"))?;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonNumber, JsonError> {
        let start = self.offset;
        self.consume_char('-');
        match self.peek() {
            Some('0') => {
                self.next_char();
            }
            Some('1'..='9') => {
                self.next_char();
                while matches!(self.peek(), Some('0'..='9')) {
                    self.next_char();
                }
            }
            _ => return Err(self.error("invalid number")),
        }
        if self.consume_char('.') {
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err(self.error("invalid number fraction"));
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.next_char();
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.next_char();
            if matches!(self.peek(), Some('+' | '-')) {
                self.next_char();
            }
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err(self.error("invalid number exponent"));
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.next_char();
            }
        }
        Ok(JsonNumber {
            text: self.input[start..self.offset].to_string(),
        })
    }

    fn expect_char(&mut self, expected: char) -> Result<(), JsonError> {
        if self.consume_char(expected) {
            Ok(())
        } else {
            Err(self.error(&format!("expected `{expected}`")))
        }
    }

    fn consume_char(&mut self, expected: char) -> bool {
        if self.peek() == Some(expected) {
            self.next_char();
            true
        } else {
            false
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(' ' | '\n' | '\r' | '\t')) {
            self.next_char();
        }
    }

    fn peek(&self) -> Option<char> {
        self.input[self.offset..].chars().next()
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.offset += ch.len_utf8();
        Some(ch)
    }

    fn error(&self, message: &str) -> JsonError {
        JsonError::Parse {
            offset: self.offset,
            message: message.to_string(),
        }
    }
}

/// One case of a conformance corpus manifest, as written (see
/// [`crate::conformance`]).
pub(crate) struct ManifestCase {
    pub(crate) name: String,
    pub(crate) support: String,
    pub(crate) graph: String,
    /// The single float input file of a case without `inputs`.
    pub(crate) input: Option<String>,
    /// `(name, dtype, shape, file)` of each typed input.
    pub(crate) inputs: Vec<(String, String, Vec<usize>, String)>,
    pub(crate) expected: Option<String>,
    pub(crate) outputs: Vec<String>,
    pub(crate) output_values: Option<usize>,
    pub(crate) tolerance: Option<f64>,
}

/// Reads a conformance corpus `manifest.json`: the default tolerance and the
/// cases.
pub(crate) fn read_corpus_manifest(input: &str) -> Result<(f64, Vec<ManifestCase>), JsonError> {
    let value = Parser::new(input).parse()?;
    let root = expect_object(&value, "manifest")?;
    let number = |value: &JsonValue, context: &str| match value {
        JsonValue::Number(number) => number.as_f64(context),
        _ => Err(JsonError::Schema(format!("{context} must be a number"))),
    };
    let tolerance = number(required(root, "tolerance", "manifest")?, "tolerance")?;
    let optional_string = |object: &BTreeMap<String, JsonValue>, key: &str| {
        object
            .get(key)
            .map(|value| expect_string(value, key).map(str::to_string))
            .transpose()
    };
    let mut cases = Vec::new();
    for entry in expect_array(required(root, "cases", "manifest")?, "cases")? {
        let case = expect_object(entry, "cases[]")?;
        let string =
            |key: &str| expect_string(required(case, key, "cases[]")?, key).map(str::to_string);
        let mut inputs = Vec::new();
        if let Some(list) = case.get("inputs") {
            for input in expect_array(list, "inputs")? {
                let input = expect_object(input, "inputs[]")?;
                let field = |key: &str| {
                    expect_string(required(input, key, "inputs[]")?, key).map(str::to_string)
                };
                let shape = expect_array(required(input, "shape", "inputs[]")?, "shape")?
                    .iter()
                    .map(|dim| expect_usize(dim, "shape[]"))
                    .collect::<Result<Vec<_>, _>>()?;
                inputs.push((field("name")?, field("dtype")?, shape, field("file")?));
            }
        }
        cases.push(ManifestCase {
            name: string("name")?,
            support: string("support")?,
            graph: string("graph")?,
            input: optional_string(case, "input")?,
            inputs,
            expected: optional_string(case, "expected")?,
            outputs: match case.get("outputs") {
                None => Vec::new(),
                Some(list) => expect_array(list, "outputs")?
                    .iter()
                    .map(|file| expect_string(file, "output file").map(str::to_owned))
                    .collect::<Result<_, _>>()?,
            },
            output_values: case
                .get("output_values")
                .map(|value| expect_usize(value, "output_values"))
                .transpose()?,
            tolerance: case
                .get("tolerance")
                .map(|value| number(value, "tolerance"))
                .transpose()?,
        });
    }
    Ok((tolerance, cases))
}
