//! G0-IR (Graph Zero – Intermediate Representation) is a small, typed graph
//! format for neural-network models. A graph is built in Rust or imported from
//! another framework, validated and optimized once, and then executed by the
//! reference executor or handed to a backend.
//!
//! ```text
//! frontends ──► G0-IR (validate, optimize) ──► backends
//! ```
//!
//! - **Frontends:** Rust builder, G0-IR JSON, PyTorch, TensorFlow, ONNX, Burn
//! - **Backends:** reference executor, standalone Rust source, PyTorch,
//!   TensorFlow, ONNX export, Core AI, CubeCL, nm_lib
//!
//! Which paths work for a given model depends on importer coverage and the
//! backend's [`Capabilities`]. Framework integrations are separate
//! [plugins](https://github.com/tragisch/g0-ir/tree/main/plugins). This crate
//! contains the core, the [CLI](cli), [weight packages](weights) and
//! [DOT](emitters::dot) / [VeX](emitters::vex) export.
//!
//! [Source repository](https://github.com/tragisch/g0-ir) ·
//! [Guides](https://github.com/tragisch/g0-ir/tree/main/docs/guides) ·
//! [Specifications](https://github.com/tragisch/g0-ir/tree/main/docs/specifications)
//!
//! # Getting started
//!
//! Add G0-IR to your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! g0-ir = "0.9"
//! ```
//!
//! Build, validate and execute a simple ReLU graph:
//!
//! ```rust
//! use g0_ir::{DType, Graph, ReferenceExecutor, TensorType};
//!
//! let mut graph = Graph::new("relu");
//! let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
//! let y = graph.relu("y", x)?;
//! graph.set_output(y)?;
//! graph.validate()?;
//!
//! let executor = ReferenceExecutor::new(graph)?;
//! let result = executor.execute(&[("x", &[-1.0, 2.0])])?;
//! assert_eq!(result, [0.0, 2.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Find the right API
//!
//! | I want to… | Start here |
//! | --- | --- |
//! | Construct a tensor graph | [`Graph`], [`TensorType`], [`Operation`] |
//! | Inspect graph structure | [`Node`], [`Value`], [`ValueId`] |
//! | Validate a graph | [`Graph::validate`], [`validation`] |
//! | Optimize a graph | [`optimize`], [`optimize_with_options`] |
//! | Execute a graph in Rust | [`ReferenceExecutor`], [`TensorValue`] |
//! | Exchange graphs as JSON | [`serialization::json::to_json`], [`serialization::json::from_json`] |
//! | Bind symbolic dimensions on import | [`serialization::json::from_json_with_dimensions`] |
//! | Run a graph with runtime shapes | [`RuntimeGraph`], [`RuntimeSession`] |
//! | Execute recurrent state updates | [`Graph::add_state`], [`ExecutorState`], [`ReferenceExecutor::execute_step`] |
//! | Store weights separately from the graph | [`WeightPackageBuilder`], [`FileWeightResolver`] |
//! | Generate standalone Rust source | [`backends::rust::emit`] |
//! | Integrate another code generator | [`Backend`], [`Capabilities`], [`prepare`] |
//!
//! # Exchange and lower a graph
//!
//! Round-trip a graph through JSON and generate standalone Rust source:
//!
//! ```rust
//! use g0_ir::{backends::rust, DType, Graph, TensorType};
//! use g0_ir::serialization::json::{from_json, to_json};
//!
//! let mut graph = Graph::new("relu");
//! let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
//! let y = graph.relu("y", x)?;
//! graph.set_output(y)?;
//!
//! let document = to_json(&graph);
//! let imported = from_json(&document)?;
//! let source = rust::emit(&imported)?;
//! assert!(!source.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`prepare`] validates, optimizes and checks backend support, returning an
//! execution order and memory plan. The Rust emitter uses only the standard library.
//!
//! # Scope and compatibility
//!
//! A [`Graph`] is a directed acyclic graph with concrete tensor shapes. JSON
//! templates bind symbolic dimensions at load time, and explicit [`StatePair`]s
//! give fixed delays between steps. The [`runtime`] module adds graphs whose
//! shapes are only known at run time ([`RuntimeGraph`], [`RuntimeSession`]),
//! bounded Scan programs ([`ScanSession`]) and typed If/While regions
//! ([`RegionProgram`]).
//!
//! | Interface | Supported versions |
//! | --- | --- |
//! | JSON layout | Writes v4; reads v1–v4 |
//! | Graph operations (opset) | 1–5 |
//! | Capability profile | 1 |
//! | External plugin protocol | 1 |
//!
//! The API is experimental: a new 0.x minor version may require source changes.
//! An accepted JSON layout does not guarantee backend support. Check
//! [`Capabilities`] before preparing a graph and consult the
//! [operation contracts](https://github.com/tragisch/g0-ir/blob/main/docs/specifications/operations.md).
//!
//! # Extending G0-IR
//!
//! Frontends write [G0-IR JSON](https://github.com/tragisch/g0-ir/blob/main/crates/g0-ir/spec/g0-ir-json.md)
//! or build a [`Graph`] in process. Backends implement [`Backend`] and describe
//! what they run as [`Capabilities`]; they run inside a custom binary through
//! [`cli::run_with`] or as a separate `g0-ir-<name>` program ([`plugin::serve`]).
//! See the [plugin protocol specification](https://github.com/tragisch/g0-ir/blob/main/docs/specifications/plugin-protocol.md).
//!
//! # Stability
//!
//! The stable API, covered by the [versioning rules](https://github.com/tragisch/g0-ir/blob/main/docs/specifications/versioning.md), is what
//! this crate root re-exports plus the modules [`backends`] (with the built-in
//! backends' public functions), [`cli`], [`plugin`], [`serialization::json`],
//! [`graph`], [`types`], [`weights`], [`optimizer`] and [`validation`].
//! [`runtime`] (the reference executor) is stable in its re-exported types.
//! [`kernels`], [`halfprec`] and [`emitters`] are public for G0-IR's own
//! backends and tests, and [`conformance`] for plugin tests; they may change
//! in any release. Items marked
//! `#[doc(hidden)]` are not part of the API.
//!
//! Handle specific failures and keep a fallback for new variants of
//! [`GraphError`], [`ValidationError`], [`OptimizeError`], [`ExecutorError`]
//! and [`WeightPackageError`]. Other extensible types include
//! [`Operation`], [`DType`], [`WeightStorageDType`], [`TensorData`],
//! [`TensorValue`], [`TensorType`], [`BackendError`], [`Capabilities`],
//! [`JsonError`] and others. Match them with a wildcard arm and build them
//! through their constructors.

pub mod backends;
pub mod cli;
pub mod conformance;
pub mod emitters;
pub mod graph;
pub mod halfprec;
pub mod kernels;
mod layout;
pub mod optimizer;
pub mod plugin;
pub mod runtime;
pub mod serialization;
pub mod types;
pub mod validation;
pub mod weights;
mod xxh64;

pub use backends::{
    prepare, prepare_unoptimized, Backend, BackendError, BackendOutput, Capabilities, EmitOptions,
    ExecutionPlan, MemoryPlan, OperationLimits, OutputFile, ProfileError, ProfileRule,
    TensorAllocation, TensorLifetime,
};
pub use graph::{
    AttributeValue, ExternalTensorData, Graph, GraphError, Node, NodeId, Operation, StatePair,
    TensorData, Value, ValueId,
};
pub use optimizer::{
    optimize, optimize_with_options, OptimizationOptions, OptimizationReport, OptimizationResult,
    OptimizeError,
};
pub use runtime::{
    DimensionBounds, ExecutorError, ExecutorState, ReferenceExecutor, Region, RegionCounts,
    RegionPort, RegionProgram, RegionSession, RegionStep, RegionType, RuntimeDimension,
    RuntimeGraph, RuntimeSession, RuntimeShapeError, RuntimeTensor, ScanModel, ScanSession,
    TensorValue,
};
pub use serialization::json::JsonError;
pub use types::{
    DType, LinearQuantization, Quantization, QuantizationGranularity, QuantizationScheme,
    QuantizedStorageDType, TensorType, WeightStorageDType,
};
pub use validation::ValidationError;
pub use weights::{
    inspect_package, inspect_package_bytes, FileWeightResolver, WeightEntryInfo,
    WeightPackageBuilder, WeightPackageError, WeightPackageInfo, WeightResolver,
};

#[cfg(test)]
mod numerical_tests {
    use crate::kernels::conv2d_im2col;

    // verifies: REQ-NUM-019
    // libtest-module: numerical_tests
    #[test]
    fn convolution_serial_and_parallel_match_scalar_bits() {
        for (batch, channels, outputs, width) in [(1, 257, 19, 900), (3, 5, 7, 9)] {
            let input_shape = [batch, channels, 1, width];
            let weight_shape = [outputs, channels, 1, 1];
            let output_shape = [batch, outputs, 1, width];
            let mut input = vec![0.0f32; batch * channels * width];
            for (n, image) in input.chunks_mut(channels * width).enumerate() {
                image[..width].fill(16_777_216.);
                image[width..2 * width].fill((n + 1) as f32);
                image[2 * width..3 * width].fill(-16_777_216.);
                image[3 * width] = (1u64 << 60) as f32;
                image[4 * width] = -image[3 * width];
            }
            let mut weights = vec![0.; outputs * channels];
            for (j, row) in weights.chunks_mut(channels).enumerate() {
                row[..5].copy_from_slice(&[1., (j + 1) as f32, 1., 1., 1.]);
            }
            let bias = vec![0.5f32; outputs];
            let mut expected = Vec::new();
            for image in input.chunks_exact(channels * width) {
                for (j, row) in weights.chunks_exact(channels).enumerate() {
                    for pos in 0..width {
                        let mut sum = bias[j] as f64;
                        for c in 0..channels {
                            sum += (image[c * width + pos] * row[c]) as f64;
                        }
                        expected.push((sum as f32).to_bits());
                    }
                }
            }
            for threads in [1, 2] {
                let actual = conv2d_im2col(
                    &input,
                    &input_shape,
                    &weights,
                    &weight_shape,
                    Some(&bias),
                    [1; 2],
                    [0; 4],
                    &output_shape,
                    threads,
                );
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected,
                    "batch {batch}, threads {threads}"
                );
            }
        }
    }
}
