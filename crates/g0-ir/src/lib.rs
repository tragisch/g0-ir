//! G0-IR: a small intermediate representation for framework-independent
//! computational graphs.
//!
//! # Example
//!
//! ```rust
//! use g0_ir::{DType, Graph, TensorType, ReferenceExecutor};
//!
//! let mut graph = Graph::new("relu");
//! let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
//! let y = graph.relu("y", x)?;
//! graph.set_output(y)?;
//! let result = ReferenceExecutor::new(graph)?.execute_positional(&[&[-1., 2.]])?;
//! assert_eq!(result, [0., 2.]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Compatibility
//!
//! Patch releases in the 0.5 series preserve the stable Rust interface.
//! A new 0.x minor version may require source changes. The JSON writer
//! produces layout version 4 and the reader accepts versions 1 through 4.
//! The graph's opset (1 through 5) determines which operations it may use.
//! An accepted layout does not guarantee backend support. Check
//! [`Capabilities`] before preparing a graph.
//!
//! # Extending G0-IR
//!
//! Frontends write G0-IR JSON (`spec/g0-ir-json.md`) or build a
//! [`Graph`] in process. Backends implement [`Backend`] and describe what they
//! run as [`Capabilities`]; they run inside a custom binary through
//! [`cli::run_with`] or as a separate `g0-ir-<name>` program
//! ([`plugin::serve`]). `docs/specifications/plugin-protocol.md` has the details.
//!
//! # Stability
//!
//! The stable API, covered by the semver rules in `docs/specifications/versioning.md`, is what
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
