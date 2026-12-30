//! What a backend can run, as data.
//!
//! A [`Capabilities`] value describes the graphs a backend accepts: opset
//! versions, operations, dtypes, weight handling, output count, and
//! per-operation attribute limits and rules. [`Capabilities::check`] tests a
//! graph against it, so G0-IR can reject a graph before handing it to a
//! backend, also to one in another process (see `docs/specifications/plugin-protocol.md`).
//!
//! The same data has a JSON form, the capability profile
//! ([`Capabilities::from_profile_json`], [`Capabilities::to_profile_json`]).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use crate::backends::BackendError;
use crate::graph::{AttributeValue, Graph, Node, Operation, TensorData};
use crate::serialization::json::{
    parse_profile, write_profile, JsonError, ProfileDocument, ProfileOperation, PROFILE_VERSION,
    READABLE_FORMAT_VERSIONS,
};
use crate::types::{DType, WeightStorageDType};

/// Opset versions this crate defines.
pub const KNOWN_OPSET_VERSIONS: [u32; 5] = [1, 2, 3, 4, 5];

/// What a profile document without `g0_ir.opset_versions` accepts: the
/// opsets that existed when the key was introduced. Later opsets must be
/// listed, so an older profile never silently claims them.
const PROFILE_DEFAULT_OPSET_VERSIONS: [u32; 4] = [1, 2, 3, 4];

/// What a profile document with external weights but without
/// `external_storage_dtypes` accepts: the storage types that existed when the
/// key was introduced (`float64` came later and must be listed).
const PROFILE_DEFAULT_STORAGE_DTYPES: [WeightStorageDType; 7] = [
    WeightStorageDType::Float16,
    WeightStorageDType::BFloat16,
    WeightStorageDType::Float32,
    WeightStorageDType::Int4,
    WeightStorageDType::UInt4,
    WeightStorageDType::Int8,
    WeightStorageDType::UInt8,
];

/// The graphs a backend accepts.
///
/// [`Capabilities::new`] accepts nothing; the `with_*` methods add what the
/// backend supports. Lists are explicit on purpose: a backend compiled against
/// an older G0-IR never claims operations or opsets it has not seen.
///
/// Capabilities are a necessary condition. A backend may reject a graph that
/// passes [`Capabilities::check`] when it has rules a profile cannot express;
/// its `emit` stays authoritative.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Capabilities {
    /// Backend name used in error messages, for example `nm_lib`.
    pub backend: String,
    /// G0-IR JSON `format_version`s the backend reads. Backends that take a
    /// [`Graph`] through this crate read every version it reads; the field
    /// matters for programs that parse G0-IR JSON themselves.
    pub format_versions: Vec<u32>,
    /// Accepted `opset_version`s. A graph with another opset is rejected even
    /// if it only uses operations of an accepted one.
    pub opset_versions: Vec<u32>,
    /// Accepted runtime-envelope versions. Empty for static-only backends.
    pub runtime_versions: Vec<u32>,
    pub operations: Vec<Operation>,
    pub dtypes: Vec<DType>,
    /// Accepted dtypes that run in a wider type: results follow `float32`
    /// arithmetic and differ from a true 16-bit run by rounding.
    pub promoted_dtypes: Vec<DType>,
    pub supports_quantization: bool,
    pub supports_external_weights: bool,
    /// Storage dtypes of external weights the backend reads, if it reads
    /// external weights at all.
    pub external_storage_dtypes: Vec<WeightStorageDType>,
    /// Every `Constant` must carry data (inline, or external if supported).
    pub requires_constant_data: bool,
    /// More than one graph output is allowed; otherwise exactly one is required.
    pub supports_multiple_outputs: bool,
    /// Attribute limits and named rules per operation name. Operations without
    /// an entry have none.
    pub limits: BTreeMap<String, OperationLimits>,
}

/// Limits a backend puts on one operation beyond "supported or not".
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct OperationLimits {
    /// Attribute name to the values it may take; a missing attribute passes.
    pub allowed: BTreeMap<String, Vec<AttributeValue>>,
    pub rules: Vec<ProfileRule>,
}

impl OperationLimits {
    pub fn new() -> Self {
        Self::default()
    }

    /// Restricts attribute `name` to `values`.
    pub fn with_allowed(
        mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = AttributeValue>,
    ) -> Self {
        self.allowed
            .insert(name.into(), values.into_iter().collect());
        self
    }

    pub fn with_rule(mut self, rule: ProfileRule) -> Self {
        self.rules.push(rule);
        self
    }
}

/// Structural rules a profile can name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProfileRule {
    /// `axis`, if given, is the last axis (`-1` or `rank - 1`).
    LastAxis,
    /// `Conv2D` carries a bias (three inputs).
    BiasRequired,
    /// `pads = [top, left, bottom, right]` with `top == bottom`, `left == right`.
    SymmetricPads,
    /// The result is a matrix `[batch, features]`.
    FlattenTo2d,
    /// Every input is a float type (`float32`, `bfloat16` or `float16`); the
    /// backend computes the operation for floats only.
    FloatInputs,
}

impl ProfileRule {
    /// Every rule, in declaration order.
    pub const ALL: &'static [ProfileRule] = &[
        Self::LastAxis,
        Self::BiasRequired,
        Self::SymmetricPads,
        Self::FlattenTo2d,
        Self::FloatInputs,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::LastAxis => "last_axis",
            Self::BiasRequired => "bias_required",
            Self::SymmetricPads => "symmetric_pads",
            Self::FlattenTo2d => "flatten_to_2d",
            Self::FloatInputs => "float_inputs",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|rule| rule.as_str() == name)
    }
}

/// Why a capability profile document could not be turned into capabilities.
#[derive(Debug)]
#[non_exhaustive]
pub enum ProfileError {
    Json(JsonError),
    /// The profile is for another backend than the caller expected.
    WrongBackend(String),
    UnknownOperation(String),
    UnknownDType(String),
    UnknownRule(String),
    /// A version number outside the `u32` range or not known to this crate.
    UnknownVersion(String),
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(f, "{error}"),
            Self::WrongBackend(name) => write!(f, "profile is for backend `{name}`"),
            Self::UnknownOperation(name) => write!(f, "profile names unknown operation `{name}`"),
            Self::UnknownDType(name) => write!(f, "profile names unknown dtype `{name}`"),
            Self::UnknownRule(name) => write!(f, "profile names unknown rule `{name}`"),
            Self::UnknownVersion(message) => write!(f, "profile names {message}"),
        }
    }
}

impl std::error::Error for ProfileError {}

impl From<JsonError> for ProfileError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl Capabilities {
    /// Capabilities that accept no graph. Every JSON format version this crate
    /// reads is set, since a backend receiving a [`Graph`] never sees JSON.
    pub fn new(backend: impl Into<String>) -> Self {
        Self {
            backend: backend.into(),
            format_versions: READABLE_FORMAT_VERSIONS.to_vec(),
            opset_versions: Vec::new(),
            runtime_versions: Vec::new(),
            operations: Vec::new(),
            dtypes: Vec::new(),
            promoted_dtypes: Vec::new(),
            supports_quantization: false,
            supports_external_weights: false,
            external_storage_dtypes: Vec::new(),
            requires_constant_data: true,
            supports_multiple_outputs: false,
            limits: BTreeMap::new(),
        }
    }

    pub fn with_format_versions(mut self, versions: impl IntoIterator<Item = u32>) -> Self {
        self.format_versions = versions.into_iter().collect();
        self
    }

    pub fn with_opset_versions(mut self, versions: impl IntoIterator<Item = u32>) -> Self {
        self.opset_versions = versions.into_iter().collect();
        self
    }

    pub fn with_operations(mut self, operations: impl IntoIterator<Item = Operation>) -> Self {
        self.operations = operations.into_iter().collect();
        self
    }

    pub fn with_dtypes(mut self, dtypes: impl IntoIterator<Item = DType>) -> Self {
        self.dtypes = dtypes.into_iter().collect();
        self
    }

    /// Marks accepted dtypes as computed in `float32`; they must also be in
    /// [`Capabilities::dtypes`].
    pub fn with_promoted_dtypes(mut self, dtypes: impl IntoIterator<Item = DType>) -> Self {
        self.promoted_dtypes = dtypes.into_iter().collect();
        self
    }

    pub fn with_quantization(mut self, supported: bool) -> Self {
        self.supports_quantization = supported;
        self
    }

    /// Accepts external weights stored as one of `storage_dtypes`.
    pub fn with_external_weights(
        mut self,
        storage_dtypes: impl IntoIterator<Item = WeightStorageDType>,
    ) -> Self {
        self.supports_external_weights = true;
        self.external_storage_dtypes = storage_dtypes.into_iter().collect();
        self
    }

    pub fn with_constant_data_required(mut self, required: bool) -> Self {
        self.requires_constant_data = required;
        self
    }

    pub fn with_multiple_outputs(mut self, supported: bool) -> Self {
        self.supports_multiple_outputs = supported;
        self
    }

    pub fn with_limits(mut self, operation: Operation, limits: OperationLimits) -> Self {
        self.limits.insert(operation.as_str().to_string(), limits);
        self
    }

    pub fn supports_opset_version(&self, version: u32) -> bool {
        self.opset_versions.contains(&version)
    }

    pub fn supports_format_version(&self, version: u32) -> bool {
        self.format_versions.contains(&version)
    }

    pub fn supports_operation(&self, operation: &Operation) -> bool {
        self.operations
            .iter()
            .any(|candidate| candidate == operation)
    }

    pub fn supports_dtype(&self, dtype: &DType) -> bool {
        self.dtypes.iter().any(|candidate| candidate == dtype)
    }

    /// True if `dtype` is accepted but computed in `float32`.
    // links: DES-CAP-003
    // satisfies: REQ-CAP-010
    pub fn promotes_dtype(&self, dtype: &DType) -> bool {
        self.promoted_dtypes
            .iter()
            .any(|candidate| candidate == dtype)
    }

    /// Check a runtime version 1 model: the opset, outputs, dtypes, constant
    /// data and operations of its loaded topology. Profile limits are left
    /// out because they may depend on extents that are only known when a
    /// shape is bound; the backend checks them then.
    // links: DES-PLG-001
    // satisfies: REQ-PLG-005
    pub fn check_runtime(&self, model: &crate::RuntimeGraph) -> Result<(), BackendError> {
        let mut profile = self.clone();
        profile.limits.clear();
        profile.check_validated(model.graph())
    }

    /// Validates `graph` and checks it against these capabilities.
    // links: DES-CAP-002
    // satisfies: REQ-CAP-004
    pub fn check(&self, graph: &Graph) -> Result<(), BackendError> {
        graph.validate().map_err(BackendError::from)?;
        self.check_validated(graph)
    }

    /// [`Capabilities::check`] for a graph that already passed validation.
    /// Checks run in a fixed order: opset, outputs, then each value (dtype,
    /// quantization, constant data), then each node (operation, limits).
    // links: DES-CAP-002
    // satisfies: REQ-CAP-004
    // satisfies: REQ-CAP-005
    // satisfies: REQ-CAP-006
    // satisfies: REQ-CAP-007
    // satisfies: REQ-CAP-008
    // links: DES-DYN-001
    // satisfies: REQ-DYN-004
    pub fn check_validated(&self, graph: &Graph) -> Result<(), BackendError> {
        let backend = || Cow::Owned(self.backend.clone());
        if !self.supports_opset_version(graph.opset_version) {
            return Err(BackendError::UnsupportedOpsetVersion {
                backend: backend(),
                version: graph.opset_version,
            });
        }
        if !self.supports_multiple_outputs && graph.outputs.len() != 1 {
            return Err(BackendError::RequiresSingleOutput { backend: backend() });
        }

        for value in &graph.values {
            if !self.supports_dtype(&value.tensor.dtype) {
                return Err(BackendError::UnsupportedDType {
                    backend: backend(),
                    value: value.id,
                    dtype: value.tensor.dtype.clone(),
                });
            }
            if value.tensor.quantization.is_some() && !self.supports_quantization {
                return Err(BackendError::UnsupportedQuantization {
                    backend: backend(),
                    value: value.id,
                });
            }
            match value.data.as_ref() {
                Some(TensorData::External(reference))
                    if !self.supports_external_weights
                        || !self
                            .external_storage_dtypes
                            .contains(&reference.storage_dtype) =>
                {
                    return Err(BackendError::UnsupportedExternalWeights {
                        backend: backend(),
                        value: value.id,
                    });
                }
                None if self.requires_constant_data
                    && value.producer.is_some_and(|producer| {
                        graph.nodes[producer.0].operation == Operation::Constant
                    }) =>
                {
                    return Err(BackendError::MissingConstantData {
                        backend: backend(),
                        value: value.id,
                    });
                }
                _ => {}
            }
        }

        for node in &graph.nodes {
            if !self.supports_operation(&node.operation) {
                return Err(BackendError::UnsupportedOperation {
                    backend: backend(),
                    node: node.id,
                    operation: node.operation.clone(),
                });
            }
            if let Some(limits) = self.limits.get(node.operation.as_str()) {
                check_limits(graph, node, limits).map_err(|reason| {
                    BackendError::ProfileViolation {
                        backend: backend(),
                        node: node.id,
                        reason,
                    }
                })?;
            }
        }
        Ok(())
    }

    /// Reads a capability profile document (`profile_version` 1).
    // links: DES-CAP-001
    // satisfies: REQ-CAP-001
    // satisfies: REQ-CAP-002
    // satisfies: REQ-CAP-003
    pub fn from_profile_json(input: &str) -> Result<Self, ProfileError> {
        let document = parse_profile(input)?;
        let versions = |list: Option<Vec<i64>>, name: &str, known: &[u32]| {
            let Some(list) = list else {
                return Ok(known.to_vec());
            };
            list.into_iter()
                .map(|version| {
                    u32::try_from(version)
                        .ok()
                        .filter(|version| *version >= 1)
                        .ok_or_else(|| ProfileError::UnknownVersion(format!("{name} {version}")))
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let format_versions = versions(
            document.format_versions,
            "format_version",
            &READABLE_FORMAT_VERSIONS,
        )?;
        let opset_versions = versions(
            document.opset_versions,
            "opset_version",
            &PROFILE_DEFAULT_OPSET_VERSIONS,
        )?;
        let runtime_versions = versions(document.runtime_versions, "runtime_version", &[])?;

        let mut operations = Vec::new();
        let mut limits = BTreeMap::new();
        for entry in document.operations {
            let operation = Operation::from_str(&entry.name)
                .ok_or_else(|| ProfileError::UnknownOperation(entry.name.clone()))?;
            let mut rules = Vec::new();
            for rule in &entry.rules {
                rules.push(
                    ProfileRule::from_name(rule)
                        .ok_or_else(|| ProfileError::UnknownRule(rule.clone()))?,
                );
            }
            if !entry.allowed.is_empty() || !rules.is_empty() {
                limits.insert(
                    entry.name,
                    OperationLimits {
                        allowed: entry.allowed,
                        rules,
                    },
                );
            }
            operations.push(operation);
        }
        let mut dtypes = Vec::new();
        for name in document.dtypes {
            dtypes.push(DType::from_str(&name).ok_or(ProfileError::UnknownDType(name))?);
        }
        let mut promoted_dtypes = Vec::new();
        for name in document.promoted_dtypes {
            let dtype = DType::from_str(&name).ok_or(ProfileError::UnknownDType(name))?;
            if !dtypes.contains(&dtype) {
                return Err(ProfileError::UnknownDType(format!(
                    "{} (promoted but not listed in dtypes)",
                    dtype.as_str()
                )));
            }
            promoted_dtypes.push(dtype);
        }
        let external_storage_dtypes = match document.external_storage_dtypes {
            None if document.supports_external_weights => PROFILE_DEFAULT_STORAGE_DTYPES.to_vec(),
            None => Vec::new(),
            Some(names) => names
                .into_iter()
                .map(|name| {
                    WeightStorageDType::from_str(&name).ok_or(ProfileError::UnknownDType(name))
                })
                .collect::<Result<_, _>>()?,
        };
        Ok(Self {
            backend: document.backend,
            format_versions,
            opset_versions,
            runtime_versions,
            operations,
            dtypes,
            promoted_dtypes,
            supports_quantization: document.supports_quantization,
            supports_external_weights: document.supports_external_weights,
            external_storage_dtypes,
            requires_constant_data: document.requires_constant_data,
            supports_multiple_outputs: document.supports_multiple_outputs.unwrap_or(true),
            limits,
        })
    }

    /// Like [`Capabilities::from_profile_json`], but fails unless the profile
    /// names `backend`.
    // links: DES-CAP-001
    // satisfies: REQ-CAP-001
    pub fn from_profile_json_for(input: &str, backend: &str) -> Result<Self, ProfileError> {
        let capabilities = Self::from_profile_json(input)?;
        if capabilities.backend != backend {
            return Err(ProfileError::WrongBackend(capabilities.backend));
        }
        Ok(capabilities)
    }

    /// Writes these capabilities as a profile document that
    /// [`Capabilities::from_profile_json`] reads back unchanged.
    // links: DES-CAP-001
    // satisfies: REQ-CAP-001
    pub fn to_profile_json(&self) -> String {
        let names = |list: &[DType]| {
            list.iter()
                .map(|dtype| dtype.as_str().to_string())
                .collect()
        };
        write_profile(&ProfileDocument {
            profile_version: PROFILE_VERSION,
            backend: self.backend.clone(),
            format_versions: Some(self.format_versions.iter().map(|v| i64::from(*v)).collect()),
            opset_versions: Some(self.opset_versions.iter().map(|v| i64::from(*v)).collect()),
            runtime_versions: (!self.runtime_versions.is_empty()).then(|| {
                self.runtime_versions
                    .iter()
                    .map(|v| i64::from(*v))
                    .collect()
            }),
            dtypes: names(&self.dtypes),
            promoted_dtypes: names(&self.promoted_dtypes),
            supports_quantization: self.supports_quantization,
            supports_external_weights: self.supports_external_weights,
            external_storage_dtypes: self.supports_external_weights.then(|| {
                self.external_storage_dtypes
                    .iter()
                    .map(|dtype| dtype.as_str().to_string())
                    .collect()
            }),
            requires_constant_data: self.requires_constant_data,
            supports_multiple_outputs: Some(self.supports_multiple_outputs),
            operations: self
                .operations
                .iter()
                .map(|operation| {
                    let limits = self.limits.get(operation.as_str());
                    ProfileOperation {
                        name: operation.as_str().to_string(),
                        allowed: limits
                            .map(|limits| limits.allowed.clone())
                            .unwrap_or_default(),
                        rules: limits
                            .map(|limits| {
                                limits
                                    .rules
                                    .iter()
                                    .map(|rule| rule.as_str().to_string())
                                    .collect()
                            })
                            .unwrap_or_default(),
                    }
                })
                .collect(),
        })
    }
}

// links: DES-CAP-002
// satisfies: REQ-CAP-006
// satisfies: REQ-CAP-007
fn check_limits(graph: &Graph, node: &Node, limits: &OperationLimits) -> Result<(), String> {
    for (name, allowed) in &limits.allowed {
        if let Some(value) = node.attributes.get(name) {
            if !allowed.contains(value) {
                return Err(format!("attribute `{name}` = {value:?} is not supported"));
            }
        }
    }
    for rule in &limits.rules {
        match rule {
            ProfileRule::LastAxis => {
                if let Some(AttributeValue::Int(axis)) = node.attributes.get("axis") {
                    let rank = graph.values[node.inputs[0].0].tensor.shape.len() as i64;
                    if *axis != -1 && *axis != rank - 1 {
                        return Err("only the last axis is supported".to_string());
                    }
                }
            }
            ProfileRule::BiasRequired => {
                if node.inputs.len() != 3 {
                    return Err("a bias input is required".to_string());
                }
            }
            ProfileRule::SymmetricPads => {
                if let Some(AttributeValue::Ints(pads)) = node.attributes.get("pads") {
                    if pads.len() == 4 && (pads[0] != pads[2] || pads[1] != pads[3]) {
                        return Err("pads must be symmetric".to_string());
                    }
                }
            }
            ProfileRule::FloatInputs => {
                for input in &node.inputs {
                    let dtype = &graph.values[input.0].tensor.dtype;
                    if !matches!(dtype, DType::Float32 | DType::BFloat16 | DType::Float16) {
                        return Err(format!(
                            "input dtype {} is not a float type",
                            dtype.as_str()
                        ));
                    }
                }
            }
            ProfileRule::FlattenTo2d => {
                if graph.values[node.outputs[0].0].tensor.shape.len() != 2 {
                    return Err("only reshapes to [batch, features] are supported".to_string());
                }
            }
        }
    }
    Ok(())
}
