//! G0-IR (Graph Zero – Intermediate Representation) represents framework-independent
//! computational graphs with explicit tensor types, shapes and operation versions.
//!
//! **One IR, many frontends and backends.** A model imported from PyTorch can
//! become a TensorFlow module or standalone Rust source. The shared IR eliminates
//! the need for a dedicated converter for each supported frontend–backend pair.
//!
//! [Source repository](https://github.com/tragisch/g0-ir) ·
//! [User guides](https://github.com/tragisch/g0-ir/tree/main/docs/guides) ·
//! [Examples](https://github.com/tragisch/g0-ir/tree/main/examples) ·
//! [Specifications](https://github.com/tragisch/g0-ir/tree/main/docs/specifications)
//!
//! # Frontends and backends
//!
//! Each frontend produces a common graph that can be used by multiple backends.
//!
//! <div>
//! <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 350" width="100%" role="img" aria-labelledby="g0-ir-diagram-title g0-ir-diagram-desc">
//! <title id="g0-ir-diagram-title">Many frontends, one IR, many backends</title>
//! <desc id="g0-ir-diagram-desc">Rust API, G0-IR JSON, PyTorch and TensorFlow feed a common graph. The graph can feed the Rust reference executor, standalone Rust code generation, PyTorch, TensorFlow, Core AI or nm_lib, subject to backend support.</desc>
//! <defs>
//! <marker id="g0-ir-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7Z" fill="#648bc7"/></marker>
//! </defs>
//! <g font-family="system-ui, sans-serif" font-size="15" fill="currentColor">
//! <g font-weight="600" text-anchor="middle">
//! <text x="104" y="23">Frontends</text>
//! <text x="410" y="23">Intermediate representation</text>
//! <text x="716" y="23">Backends</text>
//! </g>
//! <g fill="none" stroke="#648bc7" stroke-width="1.7" marker-end="url(#g0-ir-arrow)">
//! <path d="M198 76 C245 76 252 137 300 137"/>
//! <path d="M198 142 C245 142 252 158 300 158"/>
//! <path d="M198 208 C245 208 252 192 300 192"/>
//! <path d="M198 274 C245 274 252 213 300 213"/>
//! <path d="M520 126 C574 126 568 60 622 60"/>
//! <path d="M520 145 C574 145 568 108 622 108"/>
//! <path d="M520 165 C574 165 568 156 622 156"/>
//! <path d="M520 185 C574 185 568 204 622 204"/>
//! <path d="M520 205 C574 205 568 252 622 252"/>
//! <path d="M520 224 C574 224 568 300 622 300"/>
//! </g>
//! <g fill="currentColor" fill-opacity="0.045" stroke="currentColor" stroke-opacity="0.35">
//! <rect x="10" y="54" width="188" height="44" rx="8"/>
//! <rect x="10" y="120" width="188" height="44" rx="8"/>
//! <rect x="10" y="186" width="188" height="44" rx="8"/>
//! <rect x="10" y="252" width="188" height="44" rx="8"/>
//! <rect x="622" y="40" width="188" height="40" rx="8"/>
//! <rect x="622" y="88" width="188" height="40" rx="8"/>
//! <rect x="622" y="136" width="188" height="40" rx="8"/>
//! <rect x="622" y="184" width="188" height="40" rx="8"/>
//! <rect x="622" y="232" width="188" height="40" rx="8"/>
//! <rect x="622" y="280" width="188" height="40" rx="8"/>
//! </g>
//! <rect x="300" y="104" width="220" height="142" rx="12" fill="#648bc7" fill-opacity="0.14" stroke="#648bc7" stroke-width="1.7"/>
//! <g text-anchor="middle" dominant-baseline="middle">
//! <text x="104" y="76">Rust API</text>
//! <text x="104" y="142">G0-IR JSON</text>
//! <text x="104" y="208">PyTorch</text>
//! <text x="104" y="274">TensorFlow</text>
//! <text x="410" y="133" font-size="26" font-weight="700">G0-IR</text>
//! <text x="410" y="162">Typed tensor graph</text>
//! <text x="410" y="196">Validate · optimize</text>
//! <text x="410" y="220">Capability checks</text>
//! <text x="716" y="60">Rust reference executor</text>
//! <text x="716" y="108">Standalone Rust</text>
//! <text x="716" y="156">PyTorch</text>
//! <text x="716" y="204">TensorFlow</text>
//! <text x="716" y="252">Core AI</text>
//! <text x="716" y="300">nm_lib</text>
//! </g>
//! </g>
//! </svg>
//! </div>
//!
//! Four entry paths and six targets offer 24 possible combinations, subject to
//! importer coverage and backend [`Capabilities`].
//!
//! ## Example conversion paths
//!
//! | Frontend | Backend | Result |
//! | --- | --- | --- |
//! | PyTorch | TensorFlow | Generated `tf.Module` |
//! | TensorFlow | PyTorch | Generated `torch.nn.Module` |
//! | PyTorch or TensorFlow | Standalone Rust | Rust source using only the standard library |
//! | Rust API or JSON | Reference executor | Direct execution in Rust |
//! | Any compatible frontend | Core AI or nm_lib | Target-specific code or execution |
//!
//! The [cross-framework tests](https://github.com/tragisch/g0-ir/blob/main/docs/specifications/conformance.md#pytorch-and-tensorflow-conversion-tests)
//! validate PyTorch ↔ TensorFlow conversions against the Rust reference executor.
//!
//! Framework integrations are installed as separate
//! [plugins](https://github.com/tragisch/g0-ir/tree/main/plugins).
//! The core also provides a [CLI](cli), [weight packages](weights) and
//! [DOT](emitters::dot) / [VeX](emitters::vex) graph export.
//!
//! # Getting started
//!
//! Add G0-IR to your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! g0-ir = "0.5"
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
//! G0-IR currently supports **static computational graphs only**: directed
//! acyclic graphs with concrete tensor shapes. JSON templates can bind symbolic
//! dimensions at load time. Explicit recurrent [`StatePair`]s support fixed delays.
//! Runtime-dynamic shapes, general loops and conditional execution are unsupported.
//!
//! | Interface | Supported versions |
//! | --- | --- |
//! | JSON layout | Writes v4; reads v1–v4 |
//! | Graph operations (opset) | 1–5 |
//! | Capability profile | 1 |
//! | External plugin protocol | 1 |
//!
//! Patch releases in the 0.5 series preserve the stable Rust interface.
//! A new 0.x minor version may require source changes.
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
/// Low-level DOT, VeX and Rust generation.
pub mod emitters;
/// Graph construction, values, operations and state pairs.
pub mod graph;
pub mod halfprec;
pub mod kernels;
mod layout;
/// Graph rewrites and reports of the transformations applied.
pub mod optimizer;
pub mod plugin;
/// Reference execution with typed inputs and explicit recurrent state.
pub mod runtime;
/// Versioned graph and capability documents.
pub mod serialization;
/// Tensor shapes, element types and quantization metadata.
pub mod types;
/// Structural, type and execution checks for graphs.
pub mod validation;
/// External tensor packages and resolution of stored constants.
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
pub use runtime::{ExecutorError, ExecutorState, ReferenceExecutor, TensorValue};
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
