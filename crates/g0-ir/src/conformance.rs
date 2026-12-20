//! The conformance corpus as a reusable check for backend plugins.
//!
//! G0-IR keeps a corpus of small graphs under `tests/fixtures/conformance`
//! (written by `tests/conformance_corpus.rs`): each case is a G0-IR JSON
//! document, its inputs, the reference executor's output and a tolerance,
//! listed in `manifest.json`. A backend runs the corpus against its own
//! capability profile; the contract is in `docs/specifications/conformance.md`
//! ("Conformance corpus"). In short:
//!
//! 1. Every case is accepted or rejected. A rejection is correct when it is a
//!    capability error ([`BackendError`] other than `Validation` and
//!    `Optimization`: every corpus graph is valid), raised by the profile
//!    check ([`Verdict::RejectedByProfile`]) or by the backend's own rules in
//!    `emit` ([`Verdict::RejectedByBackend`]). [`Corpus::check_profile`] and
//!    [`Corpus::check_backend`] report it per case; a backend's tests pin the
//!    list of cases it accepts.
//! 2. A backend that runs graphs reproduces the expected output of every case
//!    it accepts within the case's tolerance ([`CorpusCase::compare`]).
//!
//! The manifest's `support` field ([`CorpusCase::nm_lib_support`]) is the
//! split for the nm_lib profile the corpus was first written for; other
//! backends derive theirs from their own profile.
//!
//! This module is public for plugin tests; it may change in any release.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::backends::{prepare, Backend, BackendError, EmitOptions};
use crate::graph::{Graph, TensorData};
use crate::runtime::TensorValue;
use crate::serialization::json;

/// A conformance corpus read from its directory.
#[derive(Clone, Debug)]
pub struct Corpus {
    directory: PathBuf,
    cases: Vec<CorpusCase>,
}

/// One case of a [`Corpus`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CorpusCase {
    /// The case name, also the graph name.
    pub name: String,
    /// `true` if the manifest lists the case as `supported` (by nm_lib).
    pub nm_lib_support: bool,
    /// The graph, read and not yet validated.
    pub graph: Graph,
    /// The graph inputs by name. Empty if the corpus has no data for the
    /// case (unsupported cases that use only float inputs).
    pub inputs: Vec<(String, TensorValue)>,
    /// The reference executor's output as `f32`, all outputs concatenated,
    /// if the corpus has it.
    pub expected: Option<Vec<f32>>,
    /// Exact values in graph output order, before any compatibility conversion.
    pub outputs: Vec<TensorValue>,
    /// Absolute tolerance for [`CorpusCase::compare`]: the case's own or the
    /// manifest's default.
    pub tolerance: f64,
}

/// What a backend does with one corpus case.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Verdict {
    /// The profile check and (for [`Corpus::check_backend`]) `emit` pass.
    Accepted,
    /// `g0_ir::prepare` rejects the case against the capability profile.
    RejectedByProfile(BackendError),
    /// The profile accepts the case, but the backend's `emit` rejects it
    /// with a rule the profile cannot express.
    RejectedByBackend(BackendError),
}

/// The [`Verdict`] for one named case.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CaseReport {
    pub name: String,
    pub verdict: Verdict,
}

/// A corpus that cannot be read, or a case a backend handles incorrectly.
#[derive(Debug)]
#[non_exhaustive]
pub enum ConformanceError {
    Io {
        path: PathBuf,
        error: std::io::Error,
    },
    Json {
        path: PathBuf,
        error: json::JsonError,
    },
    /// A manifest entry or data file that does not fit its case.
    Corpus { case: String, reason: String },
    /// A valid corpus graph was rejected as invalid (`Validation` or
    /// `Optimization`): a bug in the backend or in G0-IR.
    InvalidRejection { case: String, error: BackendError },
    /// An output differs from the expected one.
    Mismatch { case: String, reason: String },
}

impl fmt::Display for ConformanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Json { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Corpus { case, reason } => write!(f, "case {case}: {reason}"),
            Self::InvalidRejection { case, error } => {
                write!(
                    f,
                    "case {case}: a valid graph was rejected as invalid: {error}"
                )
            }
            Self::Mismatch { case, reason } => write!(f, "case {case}: {reason}"),
        }
    }
}

impl std::error::Error for ConformanceError {}

impl Corpus {
    /// Reads `manifest.json` and every graph and data file it names from
    /// `directory`.
    // links: DES-CONF-001
    // links: DES-CONF-004
    // satisfies: REQ-CONF-001
    // satisfies: REQ-CONF-007
    // links: DES-VAL-004
    // satisfies: REQ-VAL-010
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, ConformanceError> {
        let directory = directory.as_ref().to_path_buf();
        let read = |name: &str| {
            let path = directory.join(name);
            fs::read(&path).map_err(|error| ConformanceError::Io { path, error })
        };
        let manifest_path = directory.join("manifest.json");
        let manifest = String::from_utf8_lossy(&read("manifest.json")?).into_owned();
        let (default_tolerance, entries) =
            json::read_corpus_manifest(&manifest).map_err(|error| ConformanceError::Json {
                path: manifest_path,
                error,
            })?;
        let mut cases = Vec::with_capacity(entries.len());
        for entry in entries {
            let corpus_error = |reason: String| ConformanceError::Corpus {
                case: entry.name.clone(),
                reason,
            };
            let graph_text = String::from_utf8_lossy(&read(&entry.graph)?).into_owned();
            let graph = json::from_json(&graph_text).map_err(|error| ConformanceError::Json {
                path: directory.join(&entry.graph),
                error,
            })?;
            let count = |shape: &[usize]| {
                shape
                    .iter()
                    .copied()
                    .try_fold(1usize, usize::checked_mul)
                    .ok_or_else(|| corpus_error("shape overflow".into()))
            };
            let mut inputs = Vec::new();
            if entry.input.is_some() || !entry.inputs.is_empty() {
                if entry.inputs.len() + usize::from(entry.input.is_some()) != graph.inputs.len() {
                    return Err(corpus_error("input count mismatch".into()));
                }
                for id in &graph.inputs {
                    let input = graph
                        .values
                        .get(id.0)
                        .ok_or_else(|| corpus_error("invalid input".into()))?;
                    let name = input.name.as_deref().unwrap_or("input");
                    let dtype = storage_type(input.tensor.dtype.as_str());
                    let file = match &entry.input {
                        Some(file) if graph.inputs.len() == 1 && dtype == "float32" => file,
                        _ => {
                            &entry
                                .inputs
                                .iter()
                                .find(|(n, d, shape, _)| {
                                    n == name && d == dtype && *shape == input.tensor.shape
                                })
                                .ok_or_else(|| corpus_error(format!("input mismatch for {name}")))?
                                .3
                        }
                    };
                    let value = decode(dtype, &read(file)?).map_err(corpus_error)?;
                    if value.len() != count(&input.tensor.shape)? {
                        return Err(corpus_error(format!("input length mismatch for {name}")));
                    }
                    inputs.push((name.to_owned(), value));
                }
            }
            let mut expected = match &entry.expected {
                Some(file) => match decode("float32", &read(file)?).map_err(corpus_error)? {
                    TensorValue::F32(values) => Some(values),
                    _ => unreachable!("decoded as float32"),
                },
                None => None,
            };
            if let (Some(expected), Some(count)) = (&expected, entry.output_values) {
                if expected.len() != count {
                    return Err(corpus_error(format!(
                        "{} expected values, the manifest says {count}",
                        expected.len()
                    )));
                }
            }
            let mut outputs = Vec::new();
            if !entry.outputs.is_empty() {
                if entry.outputs.len() != graph.outputs.len() {
                    return Err(corpus_error("output count mismatch".into()));
                }
                for (file, id) in entry.outputs.iter().zip(&graph.outputs) {
                    let tensor = &graph
                        .values
                        .get(id.0)
                        .ok_or_else(|| corpus_error("invalid output".into()))?
                        .tensor;
                    let dtype = storage_type(tensor.dtype.as_str());
                    let value = decode(dtype, &read(file)?).map_err(corpus_error)?;
                    if value.len() != count(&tensor.shape)? {
                        return Err(corpus_error("output shape mismatch".into()));
                    }
                    outputs.push(value);
                }
                expected = Some(outputs.iter().flat_map(TensorValue::to_f32).collect());
            } else if let Some(data) = &expected {
                let mut rest = data.as_slice();
                for id in &graph.outputs {
                    let tensor = &graph
                        .values
                        .get(id.0)
                        .ok_or_else(|| corpus_error("invalid output".into()))?
                        .tensor;
                    let count = count(&tensor.shape)?;
                    let (values, tail) = rest
                        .split_at_checked(count)
                        .ok_or_else(|| corpus_error("short output".into()))?;
                    outputs.push(TensorValue::F32(values.to_vec()));
                    rest = tail;
                }
                if !rest.is_empty() {
                    return Err(corpus_error("extra output data".into()));
                }
            }
            cases.push(CorpusCase {
                outputs,
                nm_lib_support: match entry.support.as_str() {
                    "supported" => true,
                    "unsupported" => false,
                    other => return Err(corpus_error(format!("unknown support `{other}`"))),
                },
                name: entry.name,
                graph,
                inputs,
                expected,
                tolerance: entry.tolerance.unwrap_or(default_tolerance),
            });
        }
        Ok(Self { directory, cases })
    }

    /// The directory the corpus was read from; weight packages of the
    /// 16-bit cases sit there (`EmitOptions::with_weights_dir`).
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn cases(&self) -> &[CorpusCase] {
        &self.cases
    }

    /// The case named `name`.
    pub fn case(&self, name: &str) -> Option<&CorpusCase> {
        self.cases.iter().find(|case| case.name == name)
    }

    /// Runs every case through `g0_ir::prepare` (validate, optimize,
    /// capability check) against `capabilities`.
    // links: DES-CONF-002
    // satisfies: REQ-CONF-002
    pub fn check_profile(
        &self,
        capabilities: &crate::Capabilities,
    ) -> Result<Vec<CaseReport>, ConformanceError> {
        self.cases
            .iter()
            .map(|case| {
                let verdict = match prepare(&case.graph, capabilities) {
                    Ok(_) => Verdict::Accepted,
                    Err(error) => Verdict::RejectedByProfile(capability_error(case, error)?),
                };
                Ok(CaseReport {
                    name: case.name.clone(),
                    verdict,
                })
            })
            .collect()
    }

    /// Like [`Self::check_profile`] with `backend.capabilities()`, and calls
    /// `backend.emit` on every case the profile accepts, as `g0-ir <name>`
    /// would: with `--weights <corpus directory>` for a graph with external
    /// weights, without options otherwise.
    // links: DES-CONF-002
    // satisfies: REQ-CONF-002
    // satisfies: REQ-CONF-003
    pub fn check_backend(
        &self,
        backend: &dyn Backend,
    ) -> Result<Vec<CaseReport>, ConformanceError> {
        let capabilities = backend.capabilities();
        self.cases
            .iter()
            .map(|case| {
                let verdict = match prepare(&case.graph, &capabilities) {
                    Err(error) => Verdict::RejectedByProfile(capability_error(case, error)?),
                    Ok(_) => match backend.emit(&case.graph, &self.emit_options(case)) {
                        Ok(_) => Verdict::Accepted,
                        Err(error) => Verdict::RejectedByBackend(capability_error(case, error)?),
                    },
                };
                Ok(CaseReport {
                    name: case.name.clone(),
                    verdict,
                })
            })
            .collect()
    }
}

impl Corpus {
    fn emit_options(&self, case: &CorpusCase) -> EmitOptions {
        let external = case
            .graph
            .values
            .iter()
            .any(|value| matches!(value.data, Some(TensorData::External(_))));
        if external {
            EmitOptions::new().with_weights_dir(&self.directory)
        } else {
            EmitOptions::new()
        }
    }
}

/// The names of the accepted cases in `reports`, in corpus order.
// links: DES-CONF-002
// satisfies: REQ-CONF-003
pub fn accepted(reports: &[CaseReport]) -> Vec<&str> {
    reports
        .iter()
        .filter(|report| report.verdict == Verdict::Accepted)
        .map(|report| report.name.as_str())
        .collect()
}

impl CorpusCase {
    /// The inputs as `(&str, TensorValue)` pairs, the form
    /// `ReferenceExecutor::execute_typed` takes.
    pub fn named_inputs(&self) -> Vec<(&str, TensorValue)> {
        self.inputs
            .iter()
            .map(|(name, value)| (name.as_str(), value.clone()))
            .collect()
    }

    /// Compare outputs in graph order, including their actual shapes.
    /// Integer and boolean outputs never pass through floating point.
    // links: DES-CONF-003
    // satisfies: REQ-CONF-004
    // satisfies: REQ-CONF-005
    // links: DES-VAL-004
    // satisfies: REQ-VAL-010
    pub fn compare_typed(
        &self,
        backend: &str,
        actual: &[(Vec<usize>, TensorValue)],
        rtol: f64,
    ) -> Result<(), ConformanceError> {
        let error = |reason: String| ConformanceError::Mismatch {
            case: self.name.clone(),
            reason: format!("{backend}: {reason}"),
        };
        if !rtol.is_finite() || rtol < 0. || !self.tolerance.is_finite() || self.tolerance < 0. {
            return Err(error("invalid tolerance".into()));
        }
        if actual.len() != self.graph.outputs.len() || actual.len() != self.outputs.len() {
            return Err(error(format!(
                "{} outputs, expected {}",
                actual.len(),
                self.graph.outputs.len()
            )));
        }
        for (i, ((shape, value), expected)) in actual.iter().zip(&self.outputs).enumerate() {
            let want = &self.graph.values[self.graph.outputs[i].0].tensor.shape;
            if shape != want || value.len() != expected.len() {
                return Err(error(format!(
                    "output {i}: shape {shape:?} with {} elements, expected {want:?} with {}",
                    value.len(),
                    expected.len()
                )));
            }
            macro_rules! check {
                ($values:expr,$expected:expr,$eq:expr) => {
                    for (j, (&a, &e)) in $values.iter().zip($expected).enumerate() {
                        if !($eq)(a, e) {
                            return Err(error(format!("output {i}[{j}]: expected {e}, got {a}")));
                        }
                    }
                };
            }
            let close = |a: f64, e: f64| matches_float(a, e, self.tolerance, rtol);
            match (value, expected) {
                (TensorValue::F32(a), TensorValue::F32(e)) => {
                    check!(a, e, |a: f32, e: f32| close(a.into(), e.into()))
                }
                (TensorValue::F64(a), TensorValue::F64(e)) => check!(a, e, close),
                (TensorValue::I64(a), TensorValue::I64(e)) => check!(a, e, |a, e| a == e),
                (TensorValue::Bool(a), TensorValue::Bool(e)) => check!(a, e, |a, e| a == e),
                _ => {
                    return Err(error(format!(
                        "output {i}: wrong tensor type, expected {expected:?}, got {value:?}"
                    )))
                }
            }
        }
        Ok(())
    }

    /// Checks `actual` (all outputs as `f32`, concatenated) against the
    /// expected output: same length, every element within the absolute
    /// tolerance; NaN only where NaN is expected.
    // links: DES-CONF-003
    // satisfies: REQ-CONF-006
    pub fn compare(&self, actual: &[f32]) -> Result<(), ConformanceError> {
        let mismatch = |reason: String| ConformanceError::Mismatch {
            case: self.name.clone(),
            reason,
        };
        let expected = self
            .expected
            .as_ref()
            .ok_or_else(|| mismatch("the corpus has no expected output".to_string()))?;
        if actual.len() != expected.len() {
            return Err(mismatch(format!(
                "{} output values, expected {}",
                actual.len(),
                expected.len()
            )));
        }
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let close = matches_float(a.into(), e.into(), self.tolerance, 0.);
            if !close {
                return Err(mismatch(format!(
                    "output {index} is {a}, expected {e} (tolerance {})",
                    self.tolerance
                )));
            }
        }
        Ok(())
    }
}

/// Accepts `error` as a correct rejection unless it says the graph is
/// invalid.
fn capability_error(
    case: &CorpusCase,
    error: BackendError,
) -> Result<BackendError, ConformanceError> {
    match error {
        BackendError::Validation(_) | BackendError::Optimization(_) => {
            Err(ConformanceError::InvalidRejection {
                case: case.name.clone(),
                error,
            })
        }
        error => Ok(error),
    }
}

fn storage_type(dtype: &str) -> &str {
    match dtype {
        "int32" => "int64",
        "float16" | "bfloat16" => "float32",
        other => other,
    }
}

/// Decodes a little-endian corpus data file (`bool`: one byte per element).
/// Decode a little-endian corpus tensor payload.
// links: DES-CONF-001
// satisfies: REQ-CONF-001
pub fn decode(dtype: &str, bytes: &[u8]) -> Result<TensorValue, String> {
    let words = |width: usize| {
        if bytes.len() % width == 0 {
            Ok(bytes.chunks_exact(width))
        } else {
            Err(format!(
                "{} bytes is not a whole number of {dtype} values",
                bytes.len()
            ))
        }
    };
    Ok(match dtype {
        "float32" => TensorValue::F32(
            words(4)?
                .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4 bytes")))
                .collect(),
        ),
        "float64" => TensorValue::F64(
            words(8)?
                .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("8 bytes")))
                .collect(),
        ),
        "int64" => TensorValue::I64(
            words(8)?
                .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8 bytes")))
                .collect(),
        ),
        "bool" => TensorValue::Bool(bytes.iter().map(|byte| *byte != 0).collect()),
        other => return Err(format!("unknown input dtype `{other}`")),
    })
}

// links: DES-CONF-003
// satisfies: REQ-CONF-005
// satisfies: REQ-CONF-006
fn matches_float(a: f64, e: f64, atol: f64, rtol: f64) -> bool {
    a == e
        || (a.is_nan() && e.is_nan())
        || (a.is_finite() && e.is_finite() && (a - e).abs() <= atol + rtol * e.abs())
}
