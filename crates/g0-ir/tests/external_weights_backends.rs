#[path = "support/external.rs"]
mod external;
use external::{external_graph, temp_directory};
mod support;

use std::fs;
use std::path::Path;
use std::process::Command;

use g0_ir::backends::rust;
use g0_ir::emitters::rust::emit_rust;
use g0_ir::serialization::json;
use g0_ir::{
    BackendError, DType, FileWeightResolver, Graph, ReferenceExecutor, TensorType,
    WeightPackageBuilder, WeightStorageDType,
};

// verifies: REQ-RUST-010
#[test]
fn backends_reject_external_weights_without_a_resolver() {
    let directory = temp_directory("no_resolver");
    let (graph, _, _) = external_graph(&directory, 2);
    assert!(rust::emit(&graph).is_err());
    assert!(emit_rust(&graph).is_err());
    fs::remove_dir_all(directory).unwrap();
}

// verifies: REQ-RUST-008
// verifies: REQ-OPT-011
#[test]
fn rust_backend_inlines_small_external_weights() {
    let directory = temp_directory("small");
    let (mut graph, weights, bias) = external_graph(&directory, 2);
    let resolver = FileWeightResolver::new(&directory);
    let code = rust::emit_with_resolver(&graph, &resolver).unwrap();
    assert!(!code.contains("g0_ir_f32_from_bytes"));
    assert!(code.contains(&format!("{}", weights[1])));

    let run = |g| {
        ReferenceExecutor::new_with_resolver(g, FileWeightResolver::new(&directory))
            .unwrap()
            .execute(&[("input", &[1.0, 2.0])])
            .unwrap()
    };
    let output = graph.reshape("identity", graph.outputs[0], [1, 2]).unwrap();
    graph.outputs[0] = output;
    let optimized = g0_ir::optimize(&graph).unwrap();
    assert!(optimized.nodes.len() < graph.nodes.len());
    let descriptors = |g: &Graph| {
        g.values
            .iter()
            .filter_map(|v| v.data.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(descriptors(&graph), descriptors(&optimized));
    let expected = run(graph);
    assert_eq!(run(optimized), expected);
    let manual = (0..2)
        .map(|column| 1.0 * weights[column] + 2.0 * weights[2 + column] + bias[column])
        .collect::<Vec<_>>();
    assert_eq!(expected, manual);
    fs::remove_dir_all(directory).unwrap();
}

// verifies: REQ-RUST-008
#[test]
fn rust_backend_embeds_large_external_weights_and_matches_the_executor() {
    let directory = temp_directory("large");
    let rows = 4096;
    let (graph, _, _) = external_graph(&directory, rows);
    let resolver = FileWeightResolver::new(&directory);
    let code = rust::emit_with_resolver(&graph, &resolver).unwrap();
    assert!(code.contains("g0_ir_f32_from_bytes"));
    assert!(code.contains("OnceLock"));
    let unoptimized = g0_ir::cli::run_with_loader(
        &[
            "rust",
            "graph.json",
            "--weights",
            directory.to_str().unwrap(),
            "--no-optimize",
        ]
        .map(String::from),
        |_| Ok(json::to_json(&graph)),
    )
    .unwrap();

    let input = (0..rows)
        .map(|index| (index % 5) as f32 * 0.1 - 0.2)
        .collect::<Vec<_>>();
    let expected = ReferenceExecutor::new_with_resolver(graph, resolver)
        .unwrap()
        .execute_positional(&[&input])
        .unwrap();

    for code in [code, unoptimized] {
        let source = directory.join("generated.rs");
        let binary = directory.join("generated");
        fs::write(
            &source,
            format!(
                "{code}\nfn main() {{\n    let input = {input:?};\n    println!(\"{{:?}}\", run_external_linear(&input));\n}}\n"
            ),
        )
        .unwrap();
        let compile = support::rustc()
            .args([
                source.as_os_str(),
                "--edition=2021".as_ref(),
                "-O".as_ref(),
                "-o".as_ref(),
                binary.as_os_str(),
            ])
            .output()
            .unwrap();
        assert!(
            compile.status.success(),
            "generated Rust did not compile: {}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run = Command::new(&binary).output().unwrap();
        assert!(run.status.success());
        let stdout = String::from_utf8(run.stdout).unwrap();
        let actual = stdout
            .trim()
            .trim_matches(['[', ']'])
            .split(',')
            .map(|part| part.trim().parse::<f32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!((actual - expected).abs() < 1e-3, "{actual} vs {expected}");
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

// verifies: REQ-VAL-009
#[test]
fn resolver_errors_and_unsupported_storage_are_reported() {
    let directory = temp_directory("errors");
    let (graph, _, _) = external_graph(&directory, 2);

    let missing = FileWeightResolver::new(directory.join("missing"));
    graph.validate().unwrap();
    let weights = graph
        .values
        .iter()
        .find(|v| v.name.as_deref() == Some("weights"))
        .unwrap()
        .id;
    assert!(matches!(graph.validate_with_resolver(&missing),
        Err(g0_ir::ValidationError::ExternalWeightResolution { value, message }) if value == weights && !message.is_empty()));
    assert!(matches!(rust::emit_with_resolver(&graph, &missing),
        Err(BackendError::Validation(g0_ir::ValidationError::ExternalWeightResolution { value, .. })) if value == weights));

    let mut builder = WeightPackageBuilder::new();
    builder
        .add("half", WeightStorageDType::Float16, 2, vec![0; 4])
        .unwrap();
    let reference = builder
        .write_to(directory.join("half.girw"))
        .unwrap()
        .pop()
        .unwrap();
    let mut half = Graph::new("half_weights");
    let constant = half
        .constant_external(
            "constant",
            TensorType::new(DType::Float16, vec![2]),
            reference,
        )
        .unwrap();
    half.set_output(constant).unwrap();
    assert!(matches!(
        rust::emit_with_resolver(&half, &FileWeightResolver::new(&directory)),
        Err(BackendError::UnsupportedExternalWeights { .. })
    ));
    fs::remove_dir_all(directory).unwrap();
}

// clarifies: REQ-CLI-005
#[test]
fn cli_resolves_external_weights_with_the_weights_option() {
    let directory = temp_directory("cli");
    let (graph, _, _) = external_graph(&directory, 2);
    let json = json::to_json(&graph);
    let directory_argument = directory.to_str().unwrap().to_string();
    let run = |args: &[&str]| {
        let args = args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
        g0_ir::cli::run_with_loader(&args, |_| Ok(json.clone()))
    };

    assert!(run(&["rust", "graph.json"]).is_err());
    let code = run(&["rust", "graph.json", "--weights", &directory_argument]).unwrap();
    assert!(code.contains("pub fn run_external_linear("));
    assert!(run(&["check", "graph.json", "--weights", &directory_argument]).is_err());
    fs::remove_dir_all(directory).unwrap();
}

/// `input[2, 8] x int8 per-channel weights[8, 6]`, then `x uint4 per-block
/// weights[6, 3]` plus an int4 per-tensor bias, all in one package.
fn quantized_graph(directory: &Path) -> Graph {
    use g0_ir::{
        LinearQuantization, QuantizationGranularity, QuantizationScheme, QuantizedStorageDType,
    };

    let first = (0..48)
        .map(|index| ((index * 37 + 11) % 256) as u8)
        .collect::<Vec<_>>();
    let second = (0..9)
        .map(|index| ((index * 53 + 7) % 256) as u8)
        .collect::<Vec<_>>();
    let bias = vec![0x9fu8, 0x05];
    let mut builder = WeightPackageBuilder::new();
    builder
        .add("first", WeightStorageDType::Int8, 48, first)
        .unwrap();
    builder
        .add("second", WeightStorageDType::UInt4, 18, second)
        .unwrap();
    builder
        .add("bias", WeightStorageDType::Int4, 3, bias)
        .unwrap();
    let mut references = builder.write_to(directory.join("quant.girw")).unwrap();
    for reference in &mut references {
        reference.package = "quant.girw".to_string();
    }

    let mut graph = Graph::new("quantized_mlp");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 8]))
        .unwrap();
    let first = graph
        .constant_external(
            "first",
            TensorType::new(DType::Float32, vec![8, 6]).with_quantization_spec(
                LinearQuantization {
                    storage_dtype: QuantizedStorageDType::Int8,
                    scheme: QuantizationScheme::Symmetric,
                    granularity: QuantizationGranularity::PerChannel { axis: 1 },
                    scales: vec![0.01, 0.02, 0.005, 0.0125, 0.03, 0.001],
                    zero_points: None,
                },
            ),
            references[0].clone(),
        )
        .unwrap();
    let second = graph
        .constant_external(
            "second",
            TensorType::new(DType::Float32, vec![6, 3]).with_quantization_spec(
                LinearQuantization {
                    storage_dtype: QuantizedStorageDType::UInt4,
                    scheme: QuantizationScheme::Affine,
                    granularity: QuantizationGranularity::PerBlock {
                        axis: 0,
                        block_size: 4,
                    },
                    scales: vec![0.25, 0.5, 0.125, 1.0, 0.75, 0.0625],
                    zero_points: Some(vec![8, 7, 0, 15, 3, 9]),
                },
            ),
            references[1].clone(),
        )
        .unwrap();
    let bias = graph
        .constant_external(
            "bias",
            TensorType::new(DType::Float32, vec![3]).with_quantization_spec(LinearQuantization {
                storage_dtype: QuantizedStorageDType::Int4,
                scheme: QuantizationScheme::Symmetric,
                granularity: QuantizationGranularity::PerTensor,
                scales: vec![0.5],
                zero_points: None,
            }),
            references[2].clone(),
        )
        .unwrap();
    let hidden = graph.matmul("hidden", input, first).unwrap();
    let hidden = graph.relu("hidden_relu", hidden).unwrap();
    let output = graph.matmul("output", hidden, second).unwrap();
    let output = graph.add("output_bias", output, bias).unwrap();
    graph.set_output(output).unwrap();
    graph
}

// verifies: REQ-QNT-007
// verifies: REQ-RUST-008
#[test]
fn rust_backend_embeds_quantized_weights_packed_and_matches_the_executor() {
    let directory = temp_directory("quantized");
    let graph = quantized_graph(&directory);
    let resolver = FileWeightResolver::new(&directory);
    let input = (0..16)
        .map(|index| ((index * 5 + 2) % 9) as f32 * 0.5 - 2.0)
        .collect::<Vec<_>>();
    let expected = ReferenceExecutor::new_with_resolver(graph.clone(), resolver.clone())
        .unwrap()
        .execute(&[("input", &input)])
        .unwrap();

    let code = rust::emit_with_resolver(&graph, &resolver).unwrap();
    // The weights stay packed: 48 int8 bytes and 9 + 2 nibble bytes, not
    // 4 bytes per element.
    assert_eq!(code.matches("g0_ir_kernels::dequantize_linear(").count(), 3);
    assert!(code.contains("QuantGranularity::PerChannel(1)"));
    assert!(code.contains("QuantGranularity::PerBlock(0, 4)"));
    assert!(!code.contains("g0_ir_f32_from_bytes(b"));

    // The CLI path (`g0-ir rust --weights`) and the unoptimized path agree.
    let json = json::to_json(&graph);
    let directory_argument = directory.to_str().unwrap().to_string();
    let run = |args: &[&str]| {
        let args = args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
        g0_ir::cli::run_with_loader(&args, |_| Ok(json.clone()))
    };
    assert!(matches!(
        rust::emit(&graph),
        Err(BackendError::Validation(_))
    ));
    let cli_code = run(&["rust", "graph.json", "--weights", &directory_argument]).unwrap();
    assert!(cli_code.contains("g0_ir_kernels::dequantize_linear("));
    let unoptimized = run(&[
        "rust",
        "graph.json",
        "--weights",
        &directory_argument,
        "--no-optimize",
    ])
    .unwrap();

    {
        for (label, code) in [("optimized", code), ("unoptimized", unoptimized)] {
            let source = directory.join(format!("{label}.rs"));
            let binary = directory.join(label);
            fs::write(
                &source,
                format!(
                    "{code}\nfn main() {{\n    let input = {input:?};\n    println!(\"{{:?}}\", run_quantized_mlp(&input));\n}}\n"
                ),
            )
            .unwrap();
            let compile = support::rustc()
                .args([
                    source.as_os_str(),
                    "--edition=2021".as_ref(),
                    "-o".as_ref(),
                    binary.as_os_str(),
                ])
                .output()
                .unwrap();
            assert!(
                compile.status.success(),
                "{label}: {}",
                String::from_utf8_lossy(&compile.stderr)
            );
            let output = Command::new(&binary).output().unwrap();
            assert!(output.status.success());
            assert_eq!(
                String::from_utf8(output.stdout).unwrap().trim(),
                format!("{expected:?}"),
                "{label}"
            );
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

// verifies: REQ-RUST-010
#[test]
fn quantized_weights_with_a_wrong_package_size_are_reported() {
    let directory = temp_directory("quantized_size");
    let mut graph = quantized_graph(&directory);
    for value in &mut graph.values {
        if let Some(g0_ir::TensorData::External(reference)) = &mut value.data {
            if reference.storage_dtype == WeightStorageDType::Int4 {
                reference.element_count = 5;
            }
        }
    }
    assert!(rust::emit_with_resolver(&graph, &FileWeightResolver::new(&directory)).is_err());
    fs::remove_dir_all(directory).unwrap();
}
