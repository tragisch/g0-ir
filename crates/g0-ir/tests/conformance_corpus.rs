//! Conformance corpus for runtime backends.
//!
//! G0-IR builds small reference graphs, runs them with its reference
//! executor and writes graph, input and expected output next to a manifest.
//! Every backend plugin runs the corpus against its capability profile with
//! `g0_ir::conformance` (contract: `docs/specifications/conformance.md`, "Conformance
//! corpus"); "supported"/"unsupported" in the manifest is the split for the
//! nm_lib profile (`plugins/nm_lib/tests/plugin_test.rs`). Regenerate with
//! `GIRW_UPDATE_CONFORMANCE=1 cargo test --test conformance_corpus`, then run
//! it again.

mod support;

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use g0_ir::conformance::{self, Corpus, Verdict};
use g0_ir::halfprec::{f32_to_bf16, f32_to_f16, round_bf16, round_f16};
use g0_ir::serialization::json;
use g0_ir::{
    DType, FileWeightResolver, Graph, Operation, ReferenceExecutor, TensorType, TensorValue,
    ValueId, WeightPackageBuilder, WeightStorageDType,
};

const BATCH: usize = 2;

struct Case {
    name: &'static str,
    supported: bool,
    input_shape: Vec<usize>,
    graph: Graph,
    /// 16-bit cases keep their weights in a package next to the graph.
    package: Option<(String, Vec<u8>)>,
    /// Absolute tolerance for nm_lib's output; 16-bit graphs run promoted.
    tolerance: Option<f64>,
    /// Inputs of 16-bit cases sit on the 16-bit grid.
    round_input: Option<fn(f32) -> f32>,
    /// Cases with several or non-float inputs list each one (name, data,
    /// shape); the others take one generated float input.
    typed_inputs: Option<Vec<(&'static str, TensorValue, Vec<usize>)>>,
}

fn weights(count: usize, salt: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (((index * 7 + salt * 3 + 3) % 11) as f32 - 5.0) * 0.1)
        .collect()
}

fn input_data(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (((index * 5) % 11) as f32 - 5.0) / 5.0)
        .collect()
}

fn tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

struct Builder {
    graph: Graph,
    salt: usize,
}

impl Builder {
    fn new(name: &str) -> Self {
        Self {
            graph: Graph::new(name),
            salt: 0,
        }
    }

    fn input(&mut self, shape: &[usize]) -> ValueId {
        self.graph.input("input", tensor(shape)).unwrap()
    }

    fn constant(&mut self, name: &str, shape: &[usize]) -> ValueId {
        self.salt += 1;
        let count = shape.iter().product();
        self.graph
            .constant_f32(name, tensor(shape), weights(count, self.salt))
            .unwrap()
    }

    fn constant_with(&mut self, name: &str, shape: &[usize], data: Vec<f32>) -> ValueId {
        self.graph.constant_f32(name, tensor(shape), data).unwrap()
    }

    /// MatMul + Add, optionally followed by one activation.
    fn dense(&mut self, name: &str, x: ValueId, units: usize, activation: Option<&str>) -> ValueId {
        let features = *self.graph.values[x.0].tensor.shape.last().unwrap();
        let w = self.constant(&format!("{name}.weight"), &[features, units]);
        let b = self.constant(&format!("{name}.bias"), &[units]);
        let linear = self.graph.matmul(format!("{name}.linear"), x, w).unwrap();
        let y = self.graph.add(format!("{name}.biased"), linear, b).unwrap();
        match activation {
            Some("relu") => self.graph.relu(format!("{name}.out"), y).unwrap(),
            Some("tanh") => self.graph.tanh(format!("{name}.out"), y).unwrap(),
            Some("sigmoid") => self.graph.sigmoid(format!("{name}.out"), y).unwrap(),
            Some("softmax") => self.graph.softmax(format!("{name}.out"), y).unwrap(),
            _ => y,
        }
    }

    // Keep the test helper aligned with the convolution attributes in each fixture.
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        name: &str,
        x: ValueId,
        filters: usize,
        kernel: usize,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        groups: usize,
        with_bias: bool,
    ) -> ValueId {
        let channels = self.graph.values[x.0].tensor.shape[1];
        let w = self.constant(
            &format!("{name}.weight"),
            &[filters, channels / groups, kernel, kernel],
        );
        let b = with_bias.then(|| self.constant(&format!("{name}.bias"), &[filters]));
        self.graph
            .conv2d(
                format!("{name}.conv"),
                x,
                w,
                b,
                strides,
                pads,
                dilations,
                groups,
            )
            .unwrap()
    }

    fn finish(mut self, output: ValueId, supported: bool, shape: &[usize]) -> Case {
        self.graph.set_output(output).unwrap();
        Case {
            name: Box::leak(self.graph.name.clone().into_boxed_str()),
            supported,
            input_shape: shape.to_vec(),
            graph: self.graph,
            package: None,
            tolerance: None,
            round_input: None,
            typed_inputs: None,
        }
    }

    /// Like `finish` for a case with typed inputs.
    fn finish_typed(
        mut self,
        output: ValueId,
        inputs: Vec<(&'static str, TensorValue, Vec<usize>)>,
    ) -> Case {
        self.graph.set_output(output).unwrap();
        Case {
            name: Box::leak(self.graph.name.clone().into_boxed_str()),
            supported: true,
            input_shape: inputs[0].2.clone(),
            graph: self.graph,
            package: None,
            tolerance: None,
            round_input: None,
            typed_inputs: Some(inputs),
        }
    }

    fn typed_input(&mut self, name: &str, dtype: DType, shape: &[usize]) -> ValueId {
        self.graph
            .input(name, TensorType::new(dtype, shape.to_vec()))
            .unwrap()
    }
}

/// Cases for the operations behind token embeddings and attention masks
/// (Opset 2 and 3): integer and boolean values, several inputs, rank 5.
fn token_and_mask_cases() -> Vec<Case> {
    let mut cases = Vec::new();

    // Embedding lookup: int64 ids, a negative one counting from the end.
    let mut b = Builder::new("gather_embedding");
    let ids = b.typed_input("ids", DType::Int64, &[BATCH, 3]);
    let table = b.constant("table", &[10, 4]);
    let embedded = b.graph.gather("embed", table, ids, 0).unwrap();
    let bias = b.constant("bias", &[4]);
    let y = b.graph.add("out", embedded, bias).unwrap();
    cases.push(b.finish_typed(
        y,
        vec![(
            "ids",
            TensorValue::I64(vec![3, 0, 9, -1, 4, 4]),
            vec![BATCH, 3],
        )],
    ));

    // A bool padding mask as a second input selects a fill value.
    let mut b = Builder::new("where_padding_mask");
    let x = b.typed_input("x", DType::Float32, &[BATCH, 4]);
    let padding = b.typed_input("padding", DType::Bool, &[BATCH, 4]);
    let fill = b.constant_with("fill", &[], vec![-2.0]);
    let y = b.graph.where_select("masked", padding, fill, x).unwrap();
    cases.push(b.finish_typed(
        y,
        vec![
            ("x", TensorValue::F32(input_data(BATCH * 4)), vec![BATCH, 4]),
            (
                "padding",
                TensorValue::Bool(vec![false, false, true, true, false, true, false, false]),
                vec![BATCH, 4],
            ),
        ],
    ));

    // Equal against a value the input contains, Not, and Cast back to float.
    let mut b = Builder::new("equal_not_cast");
    let x = b.input(&[BATCH, 4]);
    let probe = b.constant_with("probe", &[1], vec![-0.2]);
    let hit = b.graph.compare("hit", Operation::Equal, x, probe).unwrap();
    let miss = b.graph.logical_not("miss", hit).unwrap();
    let keep = b.graph.cast("keep", miss, DType::Float32).unwrap();
    let y = b.graph.mul("out", x, keep).unwrap();
    cases.push(b.finish(y, true, &[BATCH, 4]));

    // Floats truncate toward zero on the way to int64.
    let mut b = Builder::new("cast_float_int64");
    let x = b.input(&[BATCH, 5]);
    let scale = b.constant_with("scale", &[1], vec![3.0]);
    let scaled = b.graph.mul("scaled", x, scale).unwrap();
    let integer = b.graph.cast("integer", scaled, DType::Int64).unwrap();
    let y = b.graph.cast("out", integer, DType::Float32).unwrap();
    cases.push(b.finish(y, true, &[BATCH, 5]));

    // PyTorch's `any` over attention rows: Cast, ReduceMax, Cast, Not, and a
    // Where whose condition broadcasts along the last axis.
    let mut b = Builder::new("any_row_reduce_max");
    let x = b.input(&[BATCH, 3, 4]);
    let probe = b.constant_with("probe", &[1], vec![0.6]);
    let hit = b.graph.compare("hit", Operation::Equal, x, probe).unwrap();
    let hit = b.graph.cast("hit.f32", hit, DType::Float32).unwrap();
    let any = b.graph.reduce_max("any", hit, vec![-1], true).unwrap();
    let any = b.graph.cast("any.bool", any, DType::Bool).unwrap();
    let none = b.graph.logical_not("none", any).unwrap();
    let zeros = b.constant_with("zeros", &[BATCH, 3, 4], vec![0.0; BATCH * 12]);
    let y = b.graph.where_select("out", none, x, zeros).unwrap();
    cases.push(b.finish(y, true, &[BATCH, 3, 4]));

    // Layout operations: Expand, Unsqueeze to rank 5, a rank-5 Transpose,
    // Squeeze, and Slices with a negative step and negative bounds.
    let mut b = Builder::new("expand_slice_squeeze");
    let x = b.input(&[BATCH, 1, 6]);
    let e = b.graph.expand("expand", x, vec![BATCH, 3, 6]).unwrap();
    let u = b.graph.unsqueeze("unsqueeze", e, vec![0, 4]).unwrap();
    let t = b
        .graph
        .transpose("transpose", u, vec![4, 2, 1, 3, 0])
        .unwrap();
    let s = b
        .graph
        .slice(
            "reverse",
            t,
            vec![-1],
            vec![-7],
            Some(vec![3]),
            Some(vec![-2]),
        )
        .unwrap();
    let q = b.graph.squeeze("squeeze", s, vec![0, 4]).unwrap();
    let y = b
        .graph
        .slice("rows", q, vec![1], vec![3], Some(vec![0]), None)
        .unwrap();
    cases.push(b.finish(y, true, &[BATCH, 1, 6]));

    // Position embeddings from Range.
    let mut b = Builder::new("range_positions");
    let x = b.input(&[BATCH, 3, 4]);
    let positions = b
        .graph
        .range("positions", 0.0, 3.0, 1.0, DType::Int64)
        .unwrap();
    let table = b.constant("pos_table", &[3, 4]);
    let pos = b.graph.gather("pos", table, positions, 0).unwrap();
    let y = b.graph.add("out", x, pos).unwrap();
    cases.push(b.finish(y, true, &[BATCH, 3, 4]));

    // Padding from token ids: Equal on int64 against an int64 constant,
    // Unsqueeze, and a masked embedding.
    let mut b = Builder::new("ids_padding_embedding");
    let ids = b.typed_input("ids", DType::Int64, &[BATCH, 4]);
    let pad = b
        .graph
        .constant_i64("pad_id", TensorType::new(DType::Int64, vec![]), vec![0])
        .unwrap();
    let is_pad = b
        .graph
        .compare("is_pad", Operation::Equal, ids, pad)
        .unwrap();
    let is_pad = b.graph.unsqueeze("is_pad.3d", is_pad, vec![2]).unwrap();
    let table = b.constant("table", &[6, 3]);
    let embedded = b.graph.gather("embed", table, ids, 0).unwrap();
    let fill = b.constant_with("fill", &[1], vec![9.0]);
    let y = b.graph.where_select("out", is_pad, fill, embedded).unwrap();
    cases.push(b.finish_typed(
        y,
        vec![(
            "ids",
            TensorValue::I64(vec![1, 5, 0, 0, 2, 3, 4, 0]),
            vec![BATCH, 4],
        )],
    ));

    // A PyTorch-style projection: MatMul of an Expand of a transposed
    // weight. nm_lib folds the Transpose once and multiplies by the weight
    // without expanding it.
    let mut b = Builder::new("expand_matmul_weights");
    let x = b.input(&[BATCH, 3, 4]);
    let w = b.constant("proj.weight", &[5, 4]);
    let wt = b.graph.transpose("proj.weight.t", w, vec![1, 0]).unwrap();
    let e = b
        .graph
        .expand("proj.expand", wt, vec![BATCH, 4, 5])
        .unwrap();
    let r = b
        .graph
        .reshape("proj.reshape", e, vec![BATCH, 4, 5])
        .unwrap();
    let y = b.graph.matmul("proj", x, r).unwrap();
    cases.push(b.finish(y, true, &[BATCH, 3, 4]));

    cases
}

/// One self-attention block over [batch, 3 tokens, 4 features] with two heads:
/// projections, head split by Reshape and Transpose, scaled scores from a
/// MatMul of two activations, Softmax, output projection, residual Add and
/// LayerNorm.
fn attention_case() -> Case {
    const TOKENS: usize = 3;
    const MODEL: usize = 4;
    const HEADS: usize = 2;
    const HEAD: usize = MODEL / HEADS;
    let mut b = Builder::new("attention_block");
    let x = b.input(&[BATCH, TOKENS, MODEL]);
    let heads = |b: &mut Builder, name: &str, perm: Vec<usize>| {
        let w = b.constant(&format!("{name}.weight"), &[MODEL, MODEL]);
        let p = b.graph.matmul(format!("{name}.proj"), x, w).unwrap();
        let split = b
            .graph
            .reshape(format!("{name}.split"), p, vec![BATCH, TOKENS, HEADS, HEAD])
            .unwrap();
        b.graph
            .transpose(format!("{name}.heads"), split, perm)
            .unwrap()
    };
    let q = heads(&mut b, "q", vec![0, 2, 1, 3]);
    let k = heads(&mut b, "k", vec![0, 2, 3, 1]);
    let v = heads(&mut b, "v", vec![0, 2, 1, 3]);
    let scores = b.graph.matmul("scores", q, k).unwrap();
    let scale = b.constant_with("scale", &[1], vec![1.0 / (HEAD as f32).sqrt()]);
    let scaled = b.graph.mul("scaled", scores, scale).unwrap();
    let weights = b.graph.softmax("attention", scaled).unwrap();
    let context = b.graph.matmul("context", weights, v).unwrap();
    let merged = b
        .graph
        .transpose("merge", context, vec![0, 2, 1, 3])
        .unwrap();
    let merged = b
        .graph
        .reshape("concat_heads", merged, vec![BATCH, TOKENS, MODEL])
        .unwrap();
    let w = b.constant("out.weight", &[MODEL, MODEL]);
    let bias = b.constant("out.bias", &[MODEL]);
    let projected = b.graph.matmul("out.proj", merged, w).unwrap();
    let projected = b.graph.add("out.biased", projected, bias).unwrap();
    let residual = b.graph.add("residual", x, projected).unwrap();
    let y = b
        .graph
        .layer_norm("ln", residual, vec![MODEL], 1e-5, None, None)
        .unwrap();
    b.finish(y, true, &[BATCH, TOKENS, MODEL])
}

/// Dense layers in a 16-bit float type with weights stored as a package.
fn half_case(name: &'static str, dtype: DType, activations: [&str; 2], tolerance: f64) -> Case {
    let (storage, round): (WeightStorageDType, fn(f32) -> f32) = if dtype == DType::BFloat16 {
        (WeightStorageDType::BFloat16, round_bf16)
    } else {
        (WeightStorageDType::Float16, round_f16)
    };
    let encode = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| match storage {
                WeightStorageDType::BFloat16 => f32_to_bf16(*value).to_le_bytes(),
                _ => f32_to_f16(*value).to_le_bytes(),
            })
            .collect()
    };
    let layers = [(4usize, 5usize), (5, 3)];
    let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = layers
        .iter()
        .enumerate()
        .flat_map(|(index, (inputs, units))| {
            let salt = index * 2 + 1;
            [
                (
                    format!("l{index}.weight"),
                    vec![*inputs, *units],
                    weights(inputs * units, salt)
                        .into_iter()
                        .map(round)
                        .collect(),
                ),
                (
                    format!("l{index}.bias"),
                    vec![*units],
                    weights(*units, salt + 1).into_iter().map(round).collect(),
                ),
            ]
        })
        .collect();

    let package_name = format!("{name}.girw");
    let mut builder = WeightPackageBuilder::new();
    for (tensor_name, shape, values) in &tensors {
        builder
            .add(
                tensor_name.clone(),
                storage.clone(),
                shape.iter().product(),
                encode(values),
            )
            .unwrap();
    }
    let directory = std::env::temp_dir().join(format!(
        "g0_ir_corpus_{name}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    let mut references = builder.write_to(directory.join(&package_name)).unwrap();
    for reference in &mut references {
        reference.package = package_name.clone();
    }
    let package_bytes = fs::read(directory.join(&package_name)).unwrap();
    fs::remove_dir_all(&directory).unwrap();

    let ty = |shape: &[usize]| TensorType::new(dtype.clone(), shape.to_vec());
    let mut graph = Graph::new(name);
    let mut x = graph.input("input", ty(&[BATCH, 4])).unwrap();
    let mut references = references.into_iter();
    for (index, activation) in activations.iter().enumerate() {
        let (_, weight_shape, _) = &tensors[index * 2];
        let (_, bias_shape, _) = &tensors[index * 2 + 1];
        let w = graph
            .constant_external(
                format!("l{index}.weight"),
                ty(weight_shape),
                references.next().unwrap(),
            )
            .unwrap();
        let b = graph
            .constant_external(
                format!("l{index}.bias"),
                ty(bias_shape),
                references.next().unwrap(),
            )
            .unwrap();
        let linear = graph.matmul(format!("l{index}.linear"), x, w).unwrap();
        let biased = graph.add(format!("l{index}.biased"), linear, b).unwrap();
        x = match *activation {
            "relu" => graph.relu(format!("l{index}.out"), biased).unwrap(),
            "tanh" => graph.tanh(format!("l{index}.out"), biased).unwrap(),
            "softmax" => graph.softmax(format!("l{index}.out"), biased).unwrap(),
            _ => biased,
        };
    }
    graph.set_output(x).unwrap();
    Case {
        name,
        supported: true,
        input_shape: vec![BATCH, 4],
        graph,
        package: Some((package_name, package_bytes)),
        tolerance: Some(tolerance),
        round_input: Some(round),
        typed_inputs: None,
    }
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();

    // ---- supported ------------------------------------------------------
    let mut b = Builder::new("dense_relu_softmax");
    let x = b.input(&[BATCH, 4]);
    let h = b.dense("l0", x, 5, Some("relu"));
    let y = b.dense("l1", h, 3, Some("softmax"));
    cases.push(b.finish(y, true, &[BATCH, 4]));

    let mut b = Builder::new("dense_tanh_sigmoid");
    let x = b.input(&[BATCH, 6]);
    let h = b.dense("l0", x, 4, Some("tanh"));
    let y = b.dense("l1", h, 2, Some("sigmoid"));
    cases.push(b.finish(y, true, &[BATCH, 6]));

    let mut b = Builder::new("dense_linear");
    let x = b.input(&[BATCH, 5]);
    let y = b.dense("l0", x, 3, None);
    cases.push(b.finish(y, true, &[BATCH, 5]));

    let mut b = Builder::new("standalone_activation");
    let x = b.input(&[BATCH, 4]);
    let a = b.graph.relu("pre", x).unwrap();
    let y = b.dense("l0", a, 3, Some("tanh"));
    cases.push(b.finish(y, true, &[BATCH, 4]));

    let mut b = Builder::new("conv_relu_pool_dense");
    let x = b.input(&[BATCH, 1, 6, 6]);
    let c = b.conv("c0", x, 2, 3, [1, 1], [1, 1, 1, 1], [1, 1], 1, true);
    let r = b.graph.relu("c0.out", c).unwrap();
    let p = b
        .graph
        .max_pool2d("p0", r, [2, 2], [2, 2], [0, 0, 0, 0])
        .unwrap();
    let f = b.graph.reshape("flatten", p, vec![BATCH, 18]).unwrap();
    let y = b.dense("l0", f, 3, Some("softmax"));
    cases.push(b.finish(y, true, &[BATCH, 1, 6, 6]));

    let mut b = Builder::new("conv_stride2_no_activation");
    let x = b.input(&[BATCH, 2, 7, 7]);
    let c = b.conv("c0", x, 3, 3, [2, 2], [0, 0, 0, 0], [1, 1], 1, true);
    let f = b.graph.reshape("flatten", c, vec![BATCH, 27]).unwrap();
    let y = b.dense("l0", f, 2, None);
    cases.push(b.finish(y, true, &[BATCH, 2, 7, 7]));

    let mut b = Builder::new("maxpool_padded_overlapping");
    let x = b.input(&[BATCH, 2, 5, 5]);
    let p = b
        .graph
        .max_pool2d("p0", x, [3, 3], [2, 2], [1, 1, 1, 1])
        .unwrap();
    let f = b.graph.reshape("flatten", p, vec![BATCH, 18]).unwrap();
    let y = b.dense("l0", f, 3, Some("sigmoid"));
    cases.push(b.finish(y, true, &[BATCH, 2, 5, 5]));

    let mut b = Builder::new("conv_without_bias");
    let x = b.input(&[BATCH, 1, 5, 5]);
    let c = b.conv("c0", x, 2, 3, [1, 1], [0, 0, 0, 0], [1, 1], 1, false);
    let f = b.graph.reshape("flatten", c, vec![BATCH, 18]).unwrap();
    let y = b.dense("l0", f, 3, None);
    cases.push(b.finish(y, true, &[BATCH, 1, 5, 5]));

    let mut b = Builder::new("reshape_to_rank4");
    let x = b.input(&[BATCH, 9]);
    let r = b.graph.reshape("r", x, vec![BATCH, 1, 3, 3]).unwrap();
    let y = b.graph.relu("out", r).unwrap();
    cases.push(b.finish(y, true, &[BATCH, 9]));

    let mut b = Builder::new("elementwise_sub_mul_div");
    let x = b.input(&[BATCH, 4]);
    let shift = b.constant("shift", &[4]);
    let scale = b.constant("scale", &[1, 4]);
    let divisor = b.constant_with("divisor", &[1], vec![1.5]);
    let d = b.graph.sub("sub", x, shift).unwrap();
    let m = b.graph.mul("mul", d, scale).unwrap();
    let y = b.graph.div("div", m, divisor).unwrap();
    cases.push(b.finish(y, true, &[BATCH, 4]));

    // A pre-activation MLP block with a residual connection.
    let mut b = Builder::new("residual_gelu_layernorm");
    let x = b.input(&[BATCH, 4]);
    let h = b.dense("up", x, 8, None);
    let h = b.graph.gelu("up.gelu", h).unwrap();
    let h = b.dense("down", h, 4, None);
    let r = b.graph.add("residual", x, h).unwrap();
    let gamma = b.constant_with("ln.weight", &[4], vec![1.0, 0.5, -1.0, 2.0]);
    let beta = b.constant("ln.bias", &[4]);
    let y = b
        .graph
        .layer_norm("ln", r, vec![4], 1e-5, Some(gamma), Some(beta))
        .unwrap();
    cases.push(b.finish(y, true, &[BATCH, 4]));

    let mut b = Builder::new("gelu_exact_layernorm_plain");
    let x = b.input(&[BATCH, 6]);
    let h = b.graph.gelu_with_approximation("gelu", x, "none").unwrap();
    let y = b
        .graph
        .layer_norm("ln", h, vec![6], 1e-3, None, None)
        .unwrap();
    cases.push(b.finish(y, true, &[BATCH, 6]));

    cases.push(attention_case());

    cases.push(half_case(
        "dense_relu_softmax_bf16",
        DType::BFloat16,
        ["relu", "softmax"],
        0.05,
    ));
    cases.push(half_case(
        "dense_tanh_linear_f16",
        DType::Float16,
        ["tanh", "none"],
        0.01,
    ));
    cases.extend(token_and_mask_cases());

    // ---- unsupported by nm_lib -------------------------------------------
    let mut b = Builder::new("unsupported_exp");
    let x = b.input(&[BATCH, 4]);
    let y = b.graph.exp("exp", x).unwrap();
    cases.push(b.finish(y, false, &[BATCH, 4]));

    let mut b = Builder::new("unsupported_reduce_mean");
    let x = b.input(&[BATCH, 4]);
    let y = b.graph.reduce_mean("mean", x, vec![1], true).unwrap();
    cases.push(b.finish(y, false, &[BATCH, 4]));

    let mut b = Builder::new("unsupported_concat");
    let x = b.input(&[BATCH, 2]);
    let c = b.constant("k", &[BATCH, 3]);
    let y = b.graph.concat("cat", vec![x, c], 1).unwrap();
    cases.push(b.finish(y, false, &[BATCH, 2]));

    let mut b = Builder::new("unsupported_conv_groups");
    let x = b.input(&[BATCH, 2, 5, 5]);
    let c = b.conv("c0", x, 2, 3, [1, 1], [0, 0, 0, 0], [1, 1], 2, true);
    cases.push(b.finish(c, false, &[BATCH, 2, 5, 5]));

    let mut b = Builder::new("unsupported_conv_dilation");
    let x = b.input(&[BATCH, 1, 7, 7]);
    let c = b.conv("c0", x, 2, 3, [1, 1], [0, 0, 0, 0], [2, 2], 1, true);
    cases.push(b.finish(c, false, &[BATCH, 1, 7, 7]));

    let mut b = Builder::new("unsupported_asymmetric_pads");
    let x = b.input(&[BATCH, 1, 5, 5]);
    let c = b.conv("c0", x, 2, 3, [1, 1], [1, 0, 0, 1], [1, 1], 1, true);
    cases.push(b.finish(c, false, &[BATCH, 1, 5, 5]));

    // nm_lib adds floats only; the profile rule `float_inputs` says so.
    let mut b = Builder::new("unsupported_int64_add");
    let ids = b.typed_input("ids", DType::Int64, &[BATCH, 3]);
    let one = b
        .graph
        .constant_i64("one", TensorType::new(DType::Int64, vec![1]), vec![1])
        .unwrap();
    let y = b.graph.add("next", ids, one).unwrap();
    let mut case = b.finish(y, false, &[BATCH, 3]);
    case.typed_inputs = Some(vec![(
        "ids",
        TensorValue::I64(vec![1, -2, 3, 4, 5, 6]),
        vec![BATCH, 3],
    )]);
    cases.push(case);

    let mut b = Builder::new("unsupported_softmax_axis");
    let x = b.input(&[BATCH, 3]);
    let y = b.graph.softmax_with_axis("sm", x, 0).unwrap();
    cases.push(b.finish(y, false, &[BATCH, 3]));

    let mut b = Builder::new("unsupported_average_pool");
    let x = b.input(&[BATCH, 1, 4, 4]);
    let y = b
        .graph
        .average_pool2d("p", x, [2, 2], [2, 2], [0, 0, 0, 0])
        .unwrap();
    cases.push(b.finish(y, false, &[BATCH, 1, 4, 4]));

    let mut graph = Graph::new("unsupported_float64");
    let x = graph
        .input("input", TensorType::new(DType::Float64, vec![BATCH, 3]))
        .unwrap();
    let y = graph.relu("out", x).unwrap();
    graph.set_output(y).unwrap();
    cases.push(Case {
        name: "unsupported_float64",
        supported: false,
        input_shape: vec![BATCH, 3],
        graph,
        package: None,
        tolerance: None,
        round_input: None,
        typed_inputs: Some(vec![(
            "input",
            TensorValue::F64(vec![0.1234567890123, -1., 2., -3., 4., 5.]),
            vec![BATCH, 3],
        )]),
    });

    for (name, depth) in [("delay_one", 1), ("delay_three", 3)] {
        let mut b = Builder::new(name);
        let x = b.input(&[2]);
        let h = b.typed_input("history", DType::Float32, &[2]);
        let next = b.graph.add("next", x, h).unwrap();
        let pair = b.graph.concat("pair", vec![next, x], 0).unwrap();
        let mask = b.graph.cast("mask", pair, DType::Bool).unwrap();
        b.graph.set_output(mask).unwrap();
        let mut case = b.finish_typed(
            next,
            vec![
                ("input", TensorValue::F32(vec![1., 0.]), vec![2]),
                ("history", TensorValue::F32(vec![0., 0.]), vec![2]),
            ],
        );
        case.graph.add_state_with_depth(h, next, depth).unwrap();
        case.supported = false;
        cases.push(case);
    }

    let mut b = Builder::new("packed_int8");
    let x = b.input(&[2]);
    let mut package = WeightPackageBuilder::new();
    package
        .add("weight", WeightStorageDType::Int8, 2, vec![2, 254])
        .unwrap();
    let file = "packed_int8.girw";
    let dir = std::env::temp_dir().join(format!(
        "g0_ir_packed_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir_all(&dir).unwrap();
    let mut reference = package.write_to(dir.join(file)).unwrap().remove(0);
    reference.package = file.into();
    let w = b
        .graph
        .constant_external(
            "weight",
            tensor(&[2]).with_quantization_spec(g0_ir::LinearQuantization {
                storage_dtype: g0_ir::QuantizedStorageDType::Int8,
                scheme: g0_ir::QuantizationScheme::Symmetric,
                granularity: g0_ir::QuantizationGranularity::PerTensor,
                scales: vec![0.25],
                zero_points: None,
            }),
            reference,
        )
        .unwrap();
    let y = b.graph.mul("result", x, w).unwrap();
    let mut case = b.finish(y, false, &[2]);
    case.package = Some((file.into(), fs::read(dir.join(file)).unwrap()));
    fs::remove_dir_all(dir).unwrap();
    cases.push(case);

    let shape = [BATCH, 1, 2, 3];
    let mut b = Builder::new("padded_normalization");
    let x = b.input(&shape);
    let two = b.constant_with("two", &[1], vec![2.]);
    let one = b.constant_with("one", &[1], vec![1.]);
    let bias = b.constant_with("bias", &[1], vec![0.25]);
    let mean = b.constant_with("mean", &[1], vec![-0.5]);
    let g = &mut b.graph;
    let x = g.add("positive", x, two).unwrap();
    let x = g.sqrt("root", x).unwrap();
    let x = g.neg("negative", x).unwrap();
    let x = g.pad("padded", x, [0, 0, 0, 1, 0, 0, 0, 1], 0.).unwrap();
    let x = g
        .batch_norm2d("norm", x, one, bias, mean, two, 1e-5)
        .unwrap();
    let x = g.silu("activation", x).unwrap();
    let x = g.rms_norm("rms", x, [5], 1e-5, None).unwrap();
    let y = g.reduce_sum("sum", x, [-1], false).unwrap();
    cases.push(b.finish(y, false, &shape));

    // Keep [-0.4, 0.4) and (0.6, 1]. Include the boundaries in the input.
    let mut b = Builder::new("interval_attention");
    let x = b.input(&[BATCH, 5]);
    let [lo, hi, start, end, offset, mask] = [-0.4, 0.4, 0.6, 1., 2., -100.]
        .map(|v| b.constant_with(&format!("value_{v}"), &[1], vec![v]));
    let g = &mut b.graph;
    let a = g
        .compare("lower", Operation::GreaterOrEqual, x, lo)
        .unwrap();
    let b1 = g.compare("upper", Operation::Less, x, hi).unwrap();
    let c = g.compare("start", Operation::Greater, x, start).unwrap();
    let d = g.compare("end", Operation::LessOrEqual, x, end).unwrap();
    let first = g.logical_and("first", a, b1).unwrap();
    let second = g.logical_and("second", c, d).unwrap();
    let keep = g.logical_or("keep", first, second).unwrap();
    let x = g.add("positive", x, offset).unwrap();
    let x = g.log("log", x).unwrap();
    let x = g.erf("score", x).unwrap();
    let x = g.where_select("masked", keep, x, mask).unwrap();
    let y = g.masked_softmax("probabilities", x, -1, -100.).unwrap();
    let mut attention = b.finish_typed(
        y,
        vec![(
            "input",
            TensorValue::F32(vec![-0.4, 0., 0.4, 0.6, 1., -1., -0.5, 0.5, 0.6, 1.1]),
            vec![BATCH, 5],
        )],
    );
    attention.supported = false;
    cases.push(attention);

    let mut b = Builder::new("bounded_trig_extrema");
    let x = b.input(&[BATCH, 4]);
    let exponent = b.constant_with("exponent", &[1], vec![2.]);
    let g = &mut b.graph;
    let sin = g.sin("sin", x).unwrap();
    let cos = g.cos("cos", x).unwrap();
    let magnitude = g.abs("magnitude", sin).unwrap();
    let power = g.pow("power", magnitude, exponent).unwrap();
    let low = g.min("lower", power, cos).unwrap();
    let high = g.max("upper", power, cos).unwrap();
    let range = g.sub("range", high, low).unwrap();
    let scores = g.clip("scores", range, Some(0.2), Some(0.8)).unwrap();
    let min = g.reduce_min("minimum", scores, [-1], false).unwrap();
    let best = g.argmax("best", scores, -1, false).unwrap();
    let mut extrema = b.finish_typed(
        scores,
        vec![("input", TensorValue::F32(input_data(8)), vec![BATCH, 4])],
    );
    extrema.graph.outputs.extend([min, best]);
    extrema.supported = false;
    cases.push(extrema);

    cases
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Manifest dtype, file extension and little-endian bytes of a typed input
/// (bool: one byte per element).
fn typed_bytes(value: &TensorValue) -> (&'static str, &'static str, Vec<u8>) {
    match value {
        TensorValue::F32(values) => ("float32", "f32", f32_bytes(values)),
        TensorValue::F64(values) => (
            "float64",
            "f64",
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
        TensorValue::I64(values) => (
            "int64",
            "i64",
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
        TensorValue::Bool(values) => (
            "bool",
            "bool",
            values.iter().map(|value| u8::from(*value)).collect(),
        ),
        other => panic!("no corpus encoding for {other:?}"),
    }
}

fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conformance")
}

/// Everything the corpus consists of, as (file name, bytes).
fn corpus_files() -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let mut manifest = String::from("{\n  \"batch\": 2,\n  \"tolerance\": 1e-4,\n  \"cases\": [\n");
    let all = cases();
    for (index, case) in all.iter().enumerate() {
        let graph_file = format!("{}.g0-ir.json", case.name);
        files.push((graph_file.clone(), json::to_json(&case.graph).into_bytes()));
        let _ = write!(
            manifest,
            "    {{\"name\": \"{}\", \"support\": \"{}\", \"graph\": \"{graph_file}\"",
            case.name,
            if case.supported {
                "supported"
            } else {
                "unsupported"
            },
        );
        if let Some(inputs) = &case.typed_inputs {
            let executor = ReferenceExecutor::new(case.graph.clone()).unwrap();
            let named: Vec<(&str, TensorValue)> = inputs
                .iter()
                .map(|(name, value, _)| (*name, value.clone()))
                .collect();
            let outputs = executor.execute_typed_outputs(&named).unwrap();
            manifest.push_str(", \"inputs\": [");
            for (index, (name, value, shape)) in inputs.iter().enumerate() {
                let (dtype, extension, bytes) = typed_bytes(value);
                let file = format!("{}.{name}.{extension}", case.name);
                files.push((file.clone(), bytes));
                let _ = write!(
                    manifest,
                    "{}{{\"name\": \"{name}\", \"dtype\": \"{dtype}\", \"shape\": {shape:?}, \"file\": \"{file}\"}}",
                    if index == 0 { "" } else { ", " }
                );
            }
            if let [TensorValue::F32(expected)] = outputs.as_slice() {
                let file = format!("{}.expected.f32", case.name);
                files.push((file.clone(), f32_bytes(expected)));
                let _ = write!(
                    manifest,
                    "], \"expected\": \"{file}\", \"output_values\": {}",
                    expected.len()
                );
            } else {
                let mut names = Vec::new();
                for (index, value) in outputs.iter().enumerate() {
                    let (_, ext, bytes) = typed_bytes(value);
                    let file = format!("{}.{index}.expected.{ext}", case.name);
                    files.push((file.clone(), bytes));
                    names.push(file);
                }
                let _ = write!(manifest, "], \"outputs\": {names:?}");
            }
        } else {
            let count: usize = case.input_shape.iter().product();
            let mut input = input_data(count);
            if let Some(round) = case.round_input {
                input = input.into_iter().map(round).collect();
            }
            let executor = match &case.package {
                Some((package_name, bytes)) => {
                    let directory = std::env::temp_dir().join(format!(
                        "g0_ir_corpus_run_{}_{}_{:?}",
                        case.name,
                        std::process::id(),
                        std::thread::current().id()
                    ));
                    let _ = fs::remove_dir_all(&directory);
                    fs::create_dir_all(&directory).unwrap();
                    fs::write(directory.join(package_name), bytes).unwrap();
                    let executor = ReferenceExecutor::new_with_resolver(
                        case.graph.clone(),
                        FileWeightResolver::new(&directory),
                    )
                    .unwrap();
                    // The executor loads constants lazily per run; finish
                    // before the directory goes away.
                    let expected = executor.execute(&[("input", &input)]).unwrap();
                    fs::remove_dir_all(&directory).unwrap();
                    files.push((package_name.clone(), bytes.clone()));
                    (executor, Some(expected))
                }
                None => (ReferenceExecutor::new(case.graph.clone()).unwrap(), None),
            };
            let expected = match executor.1 {
                Some(expected) => expected,
                None => executor.0.execute(&[("input", &input)]).unwrap(),
            };
            let input_file = format!("{}.input.f32", case.name);
            let expected_file = format!("{}.expected.f32", case.name);
            files.push((input_file.clone(), f32_bytes(&input)));
            files.push((expected_file.clone(), f32_bytes(&expected)));
            let _ = write!(
                manifest,
                ", \"input\": \"{input_file}\", \"expected\": \"{expected_file}\", \"output_values\": {}",
                expected.len()
            );
            if let Some(tolerance) = case.tolerance {
                let _ = write!(manifest, ", \"tolerance\": {tolerance}");
            }
        }
        manifest.push('}');
        manifest.push_str(if index + 1 == all.len() { "\n" } else { ",\n" });
    }
    manifest.push_str("  ]\n}\n");
    files.push(("manifest.json".to_string(), manifest.into_bytes()));
    files
}

/// Expected outputs may differ in the last bits between platforms: the
/// reference executor uses the platform's libm (`tanh`, `exp`, ...), and
/// macOS and glibc round some results differently. Graphs, inputs and weights
/// stay byte-exact.
const EXPECTED_OUTPUT_MAX_ULPS: u32 = 4;

fn assert_close_f32(name: &str, committed: &[u8], generated: &[u8]) {
    assert_eq!(
        committed.len(),
        generated.len(),
        "{name} is out of date (length differs)"
    );
    let values = |bytes: &[u8]| {
        bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>()
    };
    for (index, (old, new)) in values(committed)
        .into_iter()
        .zip(values(generated))
        .enumerate()
    {
        assert!(
            ulps_between(old, new) <= EXPECTED_OUTPUT_MAX_ULPS,
            "{name} is out of date: element {index} is {old}, now {new}"
        );
    }
}

/// Distance in units in the last place; +0.0 and -0.0 are equal.
fn ulps_between(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return if a.is_nan() && b.is_nan() {
            0
        } else {
            u32::MAX
        };
    }
    let ordered = |value: f32| {
        let bits = value.to_bits() as i32;
        if bits < 0 {
            i32::MIN.wrapping_sub(bits)
        } else {
            bits
        }
    };
    ordered(a).abs_diff(ordered(b))
}

#[test]
fn ulp_distance_counts_representable_steps() {
    assert_eq!(ulps_between(1.0, 1.0), 0);
    assert_eq!(ulps_between(0.0, -0.0), 0);
    assert_eq!(ulps_between(1.0, f32::from_bits(1.0f32.to_bits() + 1)), 1);
    assert_eq!(
        ulps_between(-f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        2 * f32::MIN_POSITIVE.to_bits()
    );
    assert_eq!(ulps_between(f32::NAN, 1.0), u32::MAX);
}

// verifies: REQ-CONF-001
#[test]
fn corpus_matches_the_committed_files() {
    let dir = corpus_directory();
    let files = corpus_files();
    if std::env::var_os("GIRW_UPDATE_CONFORMANCE").is_some() {
        fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in &files {
            fs::write(dir.join(name), bytes).unwrap();
        }
        return;
    }
    for (name, bytes) in &files {
        let committed = fs::read(dir.join(name))
            .unwrap_or_else(|_| panic!("missing {name}; regenerate the corpus"));
        if name.ends_with(".expected.f32") {
            assert_close_f32(name, &committed, bytes);
        } else {
            assert_eq!(&committed, bytes, "{name} is out of date");
        }
    }
    let listed: Vec<_> = files.iter().map(|(name, _)| name.clone()).collect();
    for entry in fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(listed.contains(&name), "stale file {name} in the corpus");
    }
}

/// The corpus directory: Cargo's manifest directory, or under Bazel the
/// runfiles root, where the corpus sits at its workspace path.
fn corpus_directory() -> PathBuf {
    let cargo = directory();
    if cargo.is_dir() {
        cargo
    } else {
        PathBuf::from("crates/g0-ir/tests/fixtures/conformance")
    }
}

/// Compare the complete static graph and resource plan with the pre-dynamic
/// baseline, independently of ONNX or any new program execution path.
// verifies: REQ-DYN-001
// verifies: REQ-DYN-002
// verifies: REQ-DYN-003
// verifies: REQ-DYN-004
#[test]
fn static_graph_and_plan_match_dynamic_p0_baseline() {
    use g0_ir::{prepare, prepare_unoptimized, Capabilities};

    let corpus = Corpus::load(corpus_directory()).unwrap();
    let caps = Capabilities::new("static-baseline")
        .with_opset_versions(1..=5)
        .with_operations(Operation::ALL.iter().cloned())
        .with_dtypes(DType::ALL.iter().cloned())
        .with_external_weights(WeightStorageDType::ALL.iter().cloned())
        .with_quantization(true)
        .with_multiple_outputs(true);
    let mut snapshot = String::new();
    for case in corpus.cases() {
        for (mode, plan) in [
            ("unoptimized", prepare_unoptimized(&case.graph, &caps)),
            ("optimized", prepare(&case.graph, &caps)),
        ] {
            let plan = plan.unwrap();
            writeln!(snapshot, "{} {mode}", case.name).unwrap();
            writeln!(snapshot, "{}", json::to_json(plan.graph())).unwrap();
            writeln!(snapshot, "{:?}", plan.execution_order()).unwrap();
            writeln!(snapshot, "{:?}", plan.memory_plan()).unwrap();
            let executor = ReferenceExecutor::new_with_resolver(
                plan.graph().clone(),
                FileWeightResolver::new(corpus.directory()),
            )
            .unwrap();
            let order = executor.topological_order();
            for _ in 0..3 {
                let outputs = executor
                    .execute_typed_outputs(&case.named_inputs())
                    .unwrap();
                let shaped: Vec<_> = executor
                    .output_shapes()
                    .into_iter()
                    .zip(outputs)
                    .map(|(shape, value)| (shape.to_vec(), value))
                    .collect();
                case.compare_typed("static-baseline", &shaped, case.tolerance)
                    .unwrap();
                assert!(std::ptr::eq(order, executor.topological_order()));
                assert_eq!(order, plan.execution_order());
            }
            if !plan.graph().state.is_empty() {
                let inputs: Vec<_> = case
                    .named_inputs()
                    .into_iter()
                    .enumerate()
                    .filter(|(index, _)| {
                        !plan.graph().state.iter().any(|pair| pair.input == *index)
                    })
                    .map(|(_, (_, value))| value)
                    .collect();
                let mut state = executor.initial_state().unwrap();
                for _ in 0..5 {
                    let outputs = executor.execute_step(&mut state, &inputs).unwrap();
                    writeln!(snapshot, "step {outputs:?} {state:?}").unwrap();
                    assert!(std::ptr::eq(order, executor.topological_order()));
                }
            }
        }
    }
    if let Some(path) = std::env::var_os("G0_IR_CAPTURE_STATIC_BASELINE") {
        fs::write(path, snapshot).unwrap();
    } else {
        assert_eq!(snapshot, include_str!("fixtures/static-baseline.txt"));
    }
}

// verifies: REQ-CONF-001
// verifies: REQ-VAL-010
#[test]
fn typed_manifest_must_match_graph_and_payload() {
    let dir = std::env::temp_dir().join(format!("g0_ir_manifest_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for file in ["gather_embedding.g0-ir.json", "gather_embedding.ids.i64"] {
        fs::copy(corpus_directory().join(file), dir.join(file)).unwrap();
    }
    let manifest = r#"{"tolerance":0,"cases":[{"name":"gather_embedding","support":"supported",
        "graph":"gather_embedding.g0-ir.json","inputs":[{"name":"ids","dtype":"int64",
        "shape":[2,3],"file":"gather_embedding.ids.i64"}]}]}"#;
    let load = |text| {
        fs::write(dir.join("manifest.json"), text).unwrap();
        Corpus::load(&dir)
    };
    load(manifest.to_owned()).unwrap();
    assert!(
        matches!(load("{".into()), Err(conformance::ConformanceError::Json { path, .. }) if path.ends_with("manifest.json"))
    );
    assert!(
        matches!(load(manifest.replace("gather_embedding.g0-ir.json", "absent.json")), Err(conformance::ConformanceError::Io { path, .. }) if path.ends_with("absent.json"))
    );
    for (from, to) in [
        ("2,3", "3,2"),
        ("int64", "float64"),
        ("\"ids\"", "\"other\""),
    ] {
        assert!(matches!(
            load(manifest.replace(from, to)),
            Err(conformance::ConformanceError::Corpus { .. })
        ));
    }
    fs::write(dir.join("gather_embedding.ids.i64"), [0; 8]).unwrap();
    assert!(matches!(
        load(manifest.to_owned()),
        Err(conformance::ConformanceError::Corpus { .. })
    ));
    fs::remove_dir_all(dir).unwrap();
}

// verifies: REQ-OPT-009
#[test]
fn optimization_preserves_typed_corpus_outputs() {
    use g0_ir::{optimize_with_options, OptimizationOptions};

    let corpus = Corpus::load(corpus_directory()).unwrap();
    for case in corpus.cases() {
        let execute = |graph: &Graph| {
            let executor = ReferenceExecutor::new_with_resolver(
                graph.clone(),
                FileWeightResolver::new(corpus.directory()),
            )
            .unwrap();
            let outputs = executor
                .execute_typed_outputs(&case.named_inputs())
                .unwrap();
            let types = graph
                .outputs
                .iter()
                .map(|id| graph.tensor(*id).unwrap().clone())
                .collect::<Vec<_>>();
            (types, outputs)
        };
        let original = execute(&case.graph);
        let all = OptimizationOptions::all();
        for options in [OptimizationOptions::none(), all, all.with_fusions()] {
            let result = optimize_with_options(&case.graph, options).unwrap();
            assert_eq!(
                execute(&result.graph),
                original,
                "{} {options:?}",
                case.name
            );
        }
    }
}

/// The reusable corpus reader (`g0_ir::conformance`) sees every case, and
/// the reference executor meets every expected output it wrote.
// verifies: REQ-CONF-001
// verifies: REQ-CONF-006
#[test]
fn conformance_helper_reads_the_corpus_and_the_reference_meets_it() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    assert_eq!(corpus.cases().len(), cases().len());
    let mut compared = 0;
    for case in corpus.cases() {
        let Some(_) = &case.expected else {
            assert!(!case.nm_lib_support, "{} has no expected output", case.name);
            continue;
        };
        let executor = ReferenceExecutor::new_with_resolver(
            case.graph.clone(),
            FileWeightResolver::new(corpus.directory()),
        )
        .unwrap();
        let actual = executor
            .execute_typed_outputs(&case.named_inputs())
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(case.outputs.len(), actual.len());
        for (value, golden) in actual.iter().zip(&case.outputs) {
            if !matches!(value, TensorValue::F32(_)) {
                assert_eq!(value, golden);
            }
        }
        if !case.graph.state.is_empty() {
            let depth = case.graph.state[0].depth;
            let mut state = executor.initial_state().unwrap();
            for step in 0..8 {
                let out = executor
                    .execute_step(&mut state, &[case.inputs[0].1.clone()])
                    .unwrap();
                assert_eq!(out, [TensorValue::Bool(vec![true, false, true, false])]);
                assert_eq!(
                    state.values()[0],
                    TensorValue::F32(vec![((step + 1) / depth) as f32, 0.])
                );
            }
        }
        let actual: Vec<_> = actual.iter().flat_map(TensorValue::to_f32).collect();
        case.compare(&actual)
            .unwrap_or_else(|error| panic!("{error}"));
        compared += 1;
    }
    assert!(
        compared == corpus.cases().len(),
        "only {compared} cases have expected outputs"
    );

    // A wrong output is reported, not accepted.
    let case = corpus.case("dense_linear").unwrap();
    let mut wrong = case.expected.clone().unwrap();
    wrong[0] += 1.0;
    assert!(case.compare(&wrong).is_err());
    assert!(case.compare(&wrong[1..]).is_err());
}

/// The contract of `docs/specifications/conformance.md` for the built-in `rust` backend.
// verifies: REQ-CONF-002
// verifies: REQ-CONF-003
// verifies: REQ-DYN-004
#[test]
fn rust_backend_meets_the_conformance_contract() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let reports = corpus
        .check_backend(&g0_ir::backends::rust::RustBackend)
        .unwrap();
    assert!(reports
        .iter()
        .map(|r| &r.name)
        .eq(corpus.cases().iter().map(|c| &c.name)));
    let rejected = reports
        .iter()
        .filter(|report| report.verdict != Verdict::Accepted)
        .map(|report| {
            assert!(
                matches!(report.verdict, Verdict::RejectedByProfile(_)),
                "{report:?}"
            );
            report.name.as_str()
        })
        .collect::<Vec<_>>();
    // `rust` runs float16 and bfloat16 only through the executor.
    assert_eq!(
        rejected,
        ["dense_relu_softmax_bf16", "dense_tanh_linear_f16"]
    );
    assert_eq!(
        conformance::accepted(&reports).len(),
        corpus.cases().len() - 2
    );
}

// verifies: REQ-CONF-002
#[test]
fn emission_distinguishes_backend_limits_from_invalid_rejections() {
    use g0_ir::{
        Backend, BackendError, BackendOutput, Capabilities, EmitOptions, OptimizeError,
        ValidationError,
    };
    struct Reject(BackendError);
    impl Backend for Reject {
        fn name(&self) -> &str {
            "probe"
        }
        fn description(&self) -> &str {
            "probe"
        }
        fn capabilities(&self) -> Capabilities {
            g0_ir::backends::rust::RustBackend.capabilities()
        }
        fn emit(&self, _: &Graph, _: &EmitOptions) -> Result<BackendOutput, BackendError> {
            Err(self.0.clone())
        }
    }
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let backend = Reject(BackendError::RequiresSingleOutput {
        backend: "probe".into(),
    });
    let profile = corpus.check_profile(&backend.capabilities()).unwrap();
    let reports = corpus.check_backend(&backend).unwrap();
    for (before, after) in profile.iter().zip(reports) {
        if before.verdict == Verdict::Accepted {
            assert_eq!(after.verdict, Verdict::RejectedByBackend(backend.0.clone()));
        } else {
            assert_eq!(before, &after);
        }
    }
    let invalid = ValidationError::UnknownOutput {
        node: g0_ir::NodeId(0),
        value: ValueId(99),
    };
    for error in [
        BackendError::Validation(invalid.clone()),
        BackendError::Optimization(OptimizeError::Validation(invalid)),
    ] {
        assert!(matches!(corpus.check_backend(&Reject(error.clone())),
            Err(conformance::ConformanceError::InvalidRejection { error: actual, .. }) if actual == error));
    }
}

// verifies: REQ-CONF-004
// verifies: REQ-CONF-005
// verifies: REQ-VAL-010
#[test]
fn typed_comparison_detects_numeric_and_structural_mismatches() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let mut case = corpus.case("unsupported_float64").unwrap().clone();
    let mut data = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e9, 0., 1.];
    case.tolerance = 0.125;
    case.outputs = vec![TensorValue::F64(data.clone())];
    let check = |v: &Vec<f64>, tol| {
        case.compare_typed("probe", &[(vec![2, 3], TensorValue::F64(v.clone()))], tol)
    };
    check(&data, 0.).unwrap();
    assert!(check(&data, f64::NAN).is_err());
    data[0] = 0.;
    assert!(check(&data, 0.).is_err());
    data[0] = f64::NAN;
    data[5] = 1.375;
    check(&data, 0.25).unwrap();
    data[5] = 1.4;
    assert!(check(&data, 0.25).is_err());
    data[5] = 1.;
    data[3] += 1.;
    assert!(check(&data, 0.).is_err());
    check(&data, 1e-8).unwrap();
    data[1] = f64::NEG_INFINITY;
    let error = check(&data, 1e-8).unwrap_err();
    assert!(matches!(
        error,
        conformance::ConformanceError::Mismatch { .. }
    ));
    let message = error.to_string();
    assert!(message.contains("probe") && message.contains("output 0[1]"));
    assert!(case
        .compare_typed("probe", &[(vec![6], case.outputs[0].clone())], 0.)
        .is_err());
    assert!(case.compare_typed("probe", &[], 0.).is_err());
    let case = corpus.case("delay_one").unwrap();
    let mut outputs = vec![
        (vec![4], case.outputs[0].clone()),
        (vec![2], case.outputs[1].clone()),
    ];
    case.compare_typed("probe", &outputs, 0.).unwrap();
    outputs.swap(0, 1);
    assert!(case.compare_typed("probe", &outputs, 0.).is_err());
    outputs.swap(0, 1);
    outputs[0].1 = TensorValue::Bool(vec![false; 4]);
    assert!(case.compare_typed("probe", &outputs, 1.).is_err());
    outputs[0].1 = TensorValue::F32(case.outputs[0].to_f32());
    assert!(case.compare_typed("probe", &outputs, 1.).is_err());
    let mut case = corpus.case("unsupported_int64_add").unwrap().clone();
    case.outputs = vec![TensorValue::I64(vec![i64::MAX; 6])];
    assert!(case
        .compare_typed(
            "probe",
            &[(vec![2, 3], TensorValue::I64(vec![i64::MAX - 1; 6]))],
            1.
        )
        .is_err());
}

// verifies: REQ-DYN-002
// verifies: REQ-DYN-004
// verifies: REQ-RUST-011
// verifies: REQ-CONF-003
// verifies: REQ-CONF-004
// verifies: REQ-BLD-002
#[test]
fn generated_rust_runs_every_accepted_case() {
    use g0_ir::{Backend, BackendOutput, EmitOptions};
    use std::process::Command;
    if std::env::var_os("TEST_SRCDIR").is_some() {
        let version = support::rustc().arg("--version").output().unwrap();
        assert!(version.status.success() && version.stdout.starts_with(b"rustc 1.99.1 "));
    }
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let backend = g0_ir::backends::rust::RustBackend;
    let reports = corpus.check_backend(&backend).unwrap();
    let dir = std::env::temp_dir().join(format!("g0_ir_codegen_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for no_optimize in [false, true] {
        let options = EmitOptions::new()
            .with_weights_dir(corpus.directory())
            .with_no_optimize(no_optimize);
        let mut source = String::new();
        let mut main = String::from("fn main(){\n");
        let mut cases = Vec::new();
        for name in conformance::accepted(&reports) {
            let case = corpus.case(name).unwrap();
            let BackendOutput::Text(code) = backend.emit(&case.graph, &options).unwrap() else {
                panic!("{name}")
            };
            writeln!(source, "mod {name} {{\n{code}\n}}").unwrap();
            let inputs = case
                .inputs
                .iter()
                .map(|(_, v)| match v {
                    TensorValue::F32(v) => format!("&{v:?}"),
                    TensorValue::F64(v) => format!("&{v:?}"),
                    TensorValue::I64(v) => format!("&{v:?}"),
                    TensorValue::Bool(v) => format!("&{v:?}"),
                    _ => panic!("{name}"),
                })
                .collect::<Vec<_>>()
                .join(",");
            writeln!(main, "let out={name}::run_{name}({inputs});").unwrap();
            writeln!(main, "for _ in 0..2 {{assert_eq!(format!(\"{{:?}}\", {name}::run_{name}({inputs})), format!(\"{{:?}}\", out));}}").unwrap();
            for i in 0..case.outputs.len() {
                let field = if case.outputs.len() == 1 {
                    String::new()
                } else {
                    format!(".{i}")
                };
                writeln!(main, "println!(\"{{:?}}\",out{field});").unwrap();
            }
            if let Some(pair) = case.graph.state.first() {
                writeln!(main,"let mut state=Default::default(); for i in 1..=8 {{assert_eq!({name}::step_{name}(&mut state,&[1.,0.]),[true,false,true,false]);assert_eq!(state.history,[(i/{}) as f32,0.]);}}",pair.depth).unwrap();
            }
            cases.push(case);
        }
        fs::write(dir.join("cases.rs"), source + &main + "}").unwrap();
        let binary = dir.join("cases");
        let build = support::rustc()
            .args(["--edition=2021", "-Awarnings"])
            .arg(dir.join("cases.rs"))
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let run = Command::new(binary).output().unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let stdout = String::from_utf8(run.stdout).unwrap();
        let mut lines = stdout.lines();
        for case in cases {
            let mut actual = Vec::new();
            for (id, expected) in case.graph.outputs.iter().zip(&case.outputs) {
                let line = lines.next().unwrap();
                let parts = line[1..line.len() - 1]
                    .split(", ")
                    .filter(|s| !s.is_empty());
                macro_rules! read {
                    ($kind:ident) => {
                        TensorValue::$kind(parts.map(|s| s.parse().unwrap()).collect())
                    };
                }
                let value = match expected {
                    TensorValue::F32(_) => read!(F32),
                    TensorValue::F64(_) => read!(F64),
                    TensorValue::I64(_) => read!(I64),
                    TensorValue::Bool(_) => read!(Bool),
                    _ => unreachable!(),
                };
                actual.push((case.graph.values[id.0].tensor.shape.clone(), value));
            }
            case.compare_typed("rust", &actual, 0.).unwrap();
        }
        assert!(lines.next().is_none());
    }
    fs::remove_dir_all(dir).unwrap();
}

// verifies: REQ-CONF-007
#[test]
fn operation_contracts_roundtrip_and_cover_fixture_attributes() {
    let mut versions =
        std::collections::BTreeSet::from(g0_ir::backends::capabilities::KNOWN_OPSET_VERSIONS);
    let mut names = std::collections::BTreeSet::new();
    for op in Operation::ALL {
        assert!(names.insert(op.as_str()));
        assert_eq!(Operation::from_str(op.as_str()).as_ref(), Some(op));
        let (required, optional) = op.attributes();
        assert!(required.iter().all(|key| !optional.contains(key)));
    }
    for case in Corpus::load(corpus_directory()).unwrap().cases() {
        versions.remove(&case.graph.opset_version);
        for node in &case.graph.nodes {
            names.remove(node.operation.as_str());
            let (required, optional) = node.operation.attributes();
            assert!(required
                .iter()
                .all(|key| node.attributes.contains_key(*key)));
            for key in node.attributes.keys() {
                assert!(
                    required.contains(&key.as_str()) || optional.contains(&key.as_str()),
                    "{} {key}",
                    node.operation
                );
            }
        }
    }
    assert!(names.is_empty(), "missing operations: {names:?}");
    assert!(versions.is_empty(), "missing opsets: {versions:?}");
}

// Independent builder examples for every operation using attribute defaults.
fn check_contract(op: Operation, version: u32, required: &str, optional: &str) {
    use g0_ir::{AttributeValue as A, ValidationError as V};
    use Operation::*;
    let mut g = Graph::new("signature");
    let f = |dims: &[usize]| TensorType::new(DType::Float32, dims);
    let x = g.constant_f32("x", f(&[1, 2]), [1., 2.]).unwrap();
    let y = g.constant_f32("y", f(&[1]), [2.]).unwrap();
    let neg = g.constant_f32("neg", f(&[1, 2]), [-1., 2.]).unwrap();
    let column = g.constant_f32("column", f(&[2, 1]), [3., 4.]).unwrap();
    let indices = g
        .constant_i64("indices", TensorType::new(DType::Int64, [2]), [1, 0])
        .unwrap();
    let mask = g
        .constant_bool("mask", TensorType::new(DType::Bool, [2]), [true, false])
        .unwrap();
    let other = g
        .constant_bool("other", TensorType::new(DType::Bool, [2]), [false, true])
        .unwrap();
    let image = g.constant_f32("image", f(&[1, 1, 1, 2]), [1., 2.]).unwrap();
    let kernel = g.constant_f32("kernel", f(&[1, 1, 1, 1]), [2.]).unwrap();
    let xv = g.constant_f32("affine", f(&[2]), [1., 2.]).unwrap();
    #[rustfmt::skip]
    let (result, shape, expected): (_, &[usize], &[f32]) = match op {
        Input => (g.input("o", f(&[1,2])), &[1,2], &[1.,2.]),
        Constant => (g.constant_f32("o", f(&[1,2]), [1.,2.]), &[1,2], &[1.,2.]),
        Add => (g.add("o", x, y), &[1,2], &[3.,4.]),
        MatMul => (g.matmul("o", x, column), &[1,1], &[11.]),
        ReLU => (g.relu("o", neg), &[1,2], &[0.,2.]),
        Sigmoid => (g.sigmoid("o", x), &[1,2], &[0.7310586,0.8807971]),
        Tanh => (g.tanh("o", x), &[1,2], &[0.7615942,0.9640276]),
        Softmax => (g.softmax("o", x), &[1,2], &[0.2689414,0.7310586]),
        Reshape => (g.reshape("o", x, [2]), &[2], &[1.,2.]),
        Transpose => (g.transpose("o", x, [1,0]), &[2,1], &[1.,2.]),
        Sub => (g.sub("o", x, y), &[1,2], &[-1.,0.]),
        Mul => (g.mul("o", x, y), &[1,2], &[2.,4.]),
        Div => (g.div("o", x, y), &[1,2], &[0.5,1.]),
        Neg => (g.neg("o", x), &[1,2], &[-1.,-2.]),
        Exp => (g.exp("o", x), &[1,2], &[2.7182817,7.389056]),
        Sqrt => (g.sqrt("o", x), &[1,2], &[1.,std::f32::consts::SQRT_2]),
        GELU => (g.gelu("o", x), &[1,2], &[0.841192,1.9545977]),
        SiLU => (g.silu("o", x), &[1,2], &[0.7310586,1.7615942]),
        ReduceMean => (g.reduce_mean("o", x, [-1], true), &[1,1], &[1.5]),
        ReduceSum => (g.reduce_sum("o", x, [-1], true), &[1,1], &[3.]),
        ReduceMax => (g.reduce_max("o", x, [-1], true), &[1,1], &[2.]),
        Concat => (g.concat("o", vec![x,neg], 1), &[1,4], &[1.,2.,-1.,2.]),
        Gather => (g.gather("o", x, indices, 1), &[1,2], &[2.,1.]),
        Slice => (g.slice("o", x, [0,1], [1,2], None, None), &[1,1], &[2.]),
        Expand => (g.expand("o", x, [2,2]), &[2,2], &[1.,2.,1.,2.]),
        Squeeze => (g.squeeze("o", x, [0]), &[2], &[1.,2.]),
        Unsqueeze => (g.unsqueeze("o", x, [1]), &[1,1,2], &[1.,2.]),
        Pad => (g.pad("o", x, [0,1,0,0], 0.), &[1,3], &[0.,1.,2.]),
        Where => (g.where_select("o", mask, neg, y), &[1,2], &[-1.,2.]),
        Conv2D => (g.conv2d("o", image, kernel, Some(y), [1,1], [0;4], [1,1], 1), &[1,1,1,2], &[4.,6.]),
        MaxPool2D => (g.max_pool2d("o", image, [1,2], [1,2], [0;4]), &[1,1,1,1], &[2.]),
        AveragePool2D => (g.average_pool2d("o", image, [1,2], [1,2], [0;4]), &[1,1,1,1], &[1.5]),
        BatchNorm2D => (g.batch_norm2d("o", image, y, y, y, y, 1e-5), &[1,1,1,2], &[0.58579,2.]),
        LayerNorm => (g.layer_norm("o", x, [2], 1e-5, Some(xv), Some(xv)), &[1,2], &[0.00002,3.99996]),
        RMSNorm => (g.rms_norm("o", x, [2], 1e-5, Some(xv)), &[1,2], &[0.6324543,2.529817]),
        Equal => (g.compare("o", Equal, x, y), &[1,2], &[0.,1.]),
        Less => (g.compare("o", Less, x, y), &[1,2], &[1.,0.]),
        LessOrEqual => (g.compare("o", LessOrEqual, x, y), &[1,2], &[1.,1.]),
        Greater => (g.compare("o", Greater, y, x), &[1,2], &[1.,0.]),
        GreaterOrEqual => (g.compare("o", GreaterOrEqual, y, x), &[1,2], &[1.,1.]),
        Not => (g.logical_not("o", mask), &[2], &[0.,1.]),
        And => (g.logical_and("o", mask, other), &[2], &[0.,0.]),
        Or => (g.logical_or("o", mask, other), &[2], &[1.,1.]),
        Cast => (g.cast("o", x, DType::Int64), &[1,2], &[1.,2.]),
        Range => (g.range("o", 1., 6., 2., DType::Int64), &[3], &[1.,3.,5.]),
        Erf => (g.erf("o", x), &[1,2], &[0.8427008,0.9953223]),
        Log => (g.log("o", x), &[1,2], &[0.,std::f32::consts::LN_2]),
        MaskedSoftmax => (g.masked_softmax("o", y, -1, 2.), &[1], &[0.]),
        Abs => (g.abs("o", neg), &[1,2], &[1.,2.]),
        Sin => (g.sin("o", x), &[1,2], &[0.841471,0.9092974]),
        Cos => (g.cos("o", x), &[1,2], &[0.5403023,-0.4161468]),
        Pow => (g.pow("o", x, y), &[1,2], &[1.,4.]),
        Min => (g.min("o", x, y), &[1,2], &[1.,2.]),
        Max => (g.max("o", x, y), &[1,2], &[2.,2.]),
        Clip => (g.clip("o", x, None, None), &[1,2], &[1.,2.]),
        ReduceMin => (g.reduce_min("o", x, [-1], true), &[1,1], &[1.]),
        ArgMax => (g.argmax("o", x, -1, true), &[1,1], &[1.]),
        _ => panic!("missing contract for {op}"),
    };
    let out = result.unwrap();
    let dtype = match op {
        Equal | Less | LessOrEqual | Greater | GreaterOrEqual | And | Or | Not => DType::Bool,
        Cast | Range | ArgMax => DType::Int64,
        _ => DType::Float32,
    };
    let tensor = g.tensor(out).unwrap();
    assert_eq!(tensor.shape, shape);
    assert_eq!(tensor.dtype, dtype);
    g.set_output(out).unwrap();
    let n = g.nodes.len() - 1;
    assert_eq!(g.nodes[n].operation, op);
    assert_eq!(g.nodes[n].outputs, [out]);
    assert_eq!(g.opset_version, version);
    assert_eq!(op.minimum_opset_version(), version);
    let (req, opt) = op.attributes();
    assert_eq!(req.join(" "), required);
    assert_eq!(opt.join(" "), optional);
    g.validate().unwrap();
    g.nodes[n]
        .attributes
        .insert("extension".into(), A::Bool(true));
    for name in opt {
        g.nodes[n].attributes.remove(*name);
    }
    let inputs: &[&[f32]] = if op == Input { &[&[1., 2.]] } else { &[] };
    let actual = ReferenceExecutor::new(g.clone())
        .unwrap()
        .execute_positional(inputs)
        .unwrap();
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-5, "{op}: {actual:?} vs {expected:?}");
    }
    for v in version..=5 {
        g.opset_version = v;
        g.validate().unwrap();
    }
    g.opset_version = version - 1;
    assert!(matches!(
        g.validate(),
        Err(V::UnsupportedOpsetVersion { version: 0 } | V::InvalidAttribute { .. })
    ));
    g.opset_version = version;
    if matches!(op, Conv2D | LayerNorm | RMSNorm) {
        let min = if op == Conv2D { 2 } else { 1 };
        let mut shorter = g.clone();
        while shorter.nodes[n].inputs.len() > min {
            shorter.nodes[n].inputs.pop();
            shorter.validate().unwrap();
        }
    }
    for name in req {
        let mut bad = g.clone();
        bad.nodes[n].attributes.remove(*name).unwrap();
        assert!(bad.validate().is_err(), "missing {name}");
    }
    for name in req.iter().chain(opt) {
        let mut bad = g.clone();
        bad.nodes[n]
            .attributes
            .insert((*name).into(), A::String("invalid".into()));
        assert!(bad.validate().is_err(), "malformed {name}");
    }
    // Correct attribute type but an illegal value, independent of output inference.
    let invalid = match op {
        Softmax | MaskedSoftmax | Gather | Concat | ArgMax => Some(("axis", A::Int(2))),
        ReduceMean | ReduceSum | ReduceMax | ReduceMin => Some(("axes", A::Ints(vec![1, -1]))),
        Squeeze => Some(("axes", A::Ints(vec![1]))),
        Unsqueeze => Some(("axes", A::Ints(vec![0, -4]))),
        Slice => Some(("steps", A::Ints(vec![1, 0]))),
        Pad => Some(("pads", A::Ints(vec![0, -1, 0, 0]))),
        Transpose => Some(("perm", A::Ints(vec![0, 0]))),
        Expand | Reshape => Some(("shape", A::Ints(vec![-1]))),
        Conv2D => Some(("groups", A::Int(0))),
        MaxPool2D | AveragePool2D => Some(("kernel", A::Ints(vec![1, 0]))),
        BatchNorm2D | LayerNorm | RMSNorm => Some(("epsilon", A::Float(0.))),
        Range => Some(("delta", A::Int(0))),
        Clip => Some(("min", A::Float(f64::NAN))),
        _ => None,
    };
    if let Some((name, value)) = invalid {
        let mut bad = g.clone();
        bad.nodes[n].attributes.insert(name.into(), value);
        assert!(
            matches!(
                bad.validate(),
                Err(V::InvalidAttribute { .. } | V::InvalidSoftmaxAxis { .. })
            ),
            "{op}: {name}"
        );
    }
    let mut bad = g.clone();
    bad.nodes[n].outputs.push(out);
    assert!(matches!(bad.validate(), Err(V::WrongOutputCount { .. })));
    let (min, max) = match op {
        Conv2D => (2, 3),
        LayerNorm => (1, 3),
        RMSNorm => (1, 2),
        Concat => (1, usize::MAX),
        _ => (g.nodes[n].inputs.len(), g.nodes[n].inputs.len()),
    };
    if min > 0 {
        let mut bad = g.clone();
        bad.nodes[n].inputs.truncate(min - 1);
        assert!(matches!(bad.validate(), Err(V::WrongInputCount { .. })));
    }
    if max != usize::MAX {
        let mut bad = g.clone();
        let extra = *bad.nodes[n].inputs.last().unwrap_or(&x);
        bad.nodes[n].inputs.resize(max + 1, extra);
        assert!(matches!(bad.validate(), Err(V::WrongInputCount { .. })));
    }
    if !matches!(op, Input | Constant) {
        let mut bad = g.clone();
        bad.values[out.0].tensor.shape.push(7);
        assert!(bad.validate().is_err(), "wrong output shape");
        g.values[out.0].tensor.dtype = if dtype == DType::Bool {
            DType::Float32
        } else {
            DType::Bool
        };
        assert!(g.validate().is_err(), "wrong output dtype");
    }
}

// verifies: REQ-OPS-001
#[test]
fn contract_input() {
    check_contract(Operation::Input, 1, "", "");
}

// verifies: REQ-OPS-002
#[test]
fn contract_constant() {
    check_contract(Operation::Constant, 1, "", "");
}

// verifies: REQ-OPS-003
#[test]
fn contract_add() {
    check_contract(Operation::Add, 1, "", "");
}

// verifies: REQ-OPS-004
#[test]
fn contract_matmul() {
    check_contract(Operation::MatMul, 1, "", "");
}

// verifies: REQ-OPS-005
#[test]
fn contract_relu() {
    check_contract(Operation::ReLU, 1, "", "");
}

// verifies: REQ-OPS-006
#[test]
fn contract_sigmoid() {
    check_contract(Operation::Sigmoid, 1, "", "");
}

// verifies: REQ-OPS-007
#[test]
fn contract_tanh() {
    check_contract(Operation::Tanh, 1, "", "");
}

// verifies: REQ-OPS-008
#[test]
fn contract_softmax() {
    check_contract(Operation::Softmax, 1, "", "axis");
}

// verifies: REQ-OPS-009
#[test]
fn contract_reshape() {
    check_contract(Operation::Reshape, 1, "shape", "");
}

// verifies: REQ-OPS-010
#[test]
fn contract_transpose() {
    check_contract(Operation::Transpose, 1, "perm", "");
}

// verifies: REQ-OPS-011
#[test]
fn contract_sub() {
    check_contract(Operation::Sub, 2, "", "");
}

// verifies: REQ-OPS-012
#[test]
fn contract_mul() {
    check_contract(Operation::Mul, 2, "", "");
}

// verifies: REQ-OPS-013
#[test]
fn contract_div() {
    check_contract(Operation::Div, 2, "", "");
}

// verifies: REQ-OPS-014
#[test]
fn contract_neg() {
    check_contract(Operation::Neg, 2, "", "");
}

// verifies: REQ-OPS-015
#[test]
fn contract_exp() {
    check_contract(Operation::Exp, 2, "", "");
}

// verifies: REQ-OPS-016
#[test]
fn contract_sqrt() {
    check_contract(Operation::Sqrt, 2, "", "");
}

// verifies: REQ-OPS-017
#[test]
fn contract_gelu() {
    check_contract(Operation::GELU, 2, "", "approximate");
}

// verifies: REQ-OPS-018
#[test]
fn contract_silu() {
    check_contract(Operation::SiLU, 2, "", "");
}

// verifies: REQ-OPS-019
#[test]
fn contract_reduce_mean() {
    check_contract(Operation::ReduceMean, 2, "axes", "keepdims");
}

// verifies: REQ-OPS-020
#[test]
fn contract_reduce_sum() {
    check_contract(Operation::ReduceSum, 2, "axes", "keepdims");
}

// verifies: REQ-OPS-021
#[test]
fn contract_reduce_max() {
    check_contract(Operation::ReduceMax, 2, "axes", "keepdims");
}

// verifies: REQ-OPS-022
#[test]
fn contract_concat() {
    check_contract(Operation::Concat, 2, "axis", "");
}

// verifies: REQ-OPS-023
#[test]
fn contract_gather() {
    check_contract(Operation::Gather, 2, "axis", "");
}

// verifies: REQ-OPS-024
#[test]
fn contract_slice() {
    check_contract(Operation::Slice, 2, "starts ends", "axes steps");
}

// verifies: REQ-OPS-025
#[test]
fn contract_expand() {
    check_contract(Operation::Expand, 2, "shape", "");
}

// verifies: REQ-OPS-026
#[test]
fn contract_squeeze() {
    check_contract(Operation::Squeeze, 2, "axes", "");
}

// verifies: REQ-OPS-027
#[test]
fn contract_unsqueeze() {
    check_contract(Operation::Unsqueeze, 2, "axes", "");
}

// verifies: REQ-OPS-028
#[test]
fn contract_pad() {
    check_contract(Operation::Pad, 2, "pads", "mode value");
}

// verifies: REQ-OPS-029
#[test]
fn contract_where_select() {
    check_contract(Operation::Where, 2, "", "");
}

// verifies: REQ-OPS-030
#[test]
fn contract_conv2d() {
    check_contract(Operation::Conv2D, 2, "", "strides pads dilations groups");
}

// verifies: REQ-OPS-031
#[test]
fn contract_max_pool2d() {
    check_contract(Operation::MaxPool2D, 2, "kernel", "strides pads");
}

// verifies: REQ-OPS-032
#[test]
fn contract_average_pool2d() {
    check_contract(
        Operation::AveragePool2D,
        2,
        "kernel",
        "strides pads count_include_pad",
    );
}

// verifies: REQ-OPS-033
#[test]
fn contract_batch_norm2d() {
    check_contract(Operation::BatchNorm2D, 2, "", "epsilon");
}

// verifies: REQ-OPS-034
#[test]
fn contract_layer_norm() {
    check_contract(Operation::LayerNorm, 2, "normalized_shape", "epsilon");
}

// verifies: REQ-OPS-035
#[test]
fn contract_rms_norm() {
    check_contract(Operation::RMSNorm, 2, "normalized_shape", "epsilon");
}

// verifies: REQ-OPS-036
#[test]
fn contract_equal() {
    check_contract(Operation::Equal, 3, "", "");
}

// verifies: REQ-OPS-037
#[test]
fn contract_less() {
    check_contract(Operation::Less, 3, "", "");
}

// verifies: REQ-OPS-038
#[test]
fn contract_less_or_equal() {
    check_contract(Operation::LessOrEqual, 3, "", "");
}

// verifies: REQ-OPS-039
#[test]
fn contract_greater() {
    check_contract(Operation::Greater, 3, "", "");
}

// verifies: REQ-OPS-040
#[test]
fn contract_greater_or_equal() {
    check_contract(Operation::GreaterOrEqual, 3, "", "");
}

// verifies: REQ-OPS-041
#[test]
fn contract_logical_not() {
    check_contract(Operation::Not, 3, "", "");
}

// verifies: REQ-OPS-042
#[test]
fn contract_logical_and() {
    check_contract(Operation::And, 3, "", "");
}

// verifies: REQ-OPS-043
#[test]
fn contract_logical_or() {
    check_contract(Operation::Or, 3, "", "");
}

// verifies: REQ-OPS-044
#[test]
fn contract_cast() {
    check_contract(Operation::Cast, 3, "to", "");
}

// verifies: REQ-OPS-045
#[test]
fn contract_range() {
    check_contract(Operation::Range, 3, "start limit delta", "");
}

// verifies: REQ-OPS-046
#[test]
fn contract_erf() {
    check_contract(Operation::Erf, 3, "", "");
}

// verifies: REQ-OPS-047
#[test]
fn contract_log() {
    check_contract(Operation::Log, 3, "", "");
}

// verifies: REQ-OPS-048
#[test]
fn contract_masked_softmax() {
    check_contract(Operation::MaskedSoftmax, 4, "mask_value", "axis");
}

// verifies: REQ-OPS-049
#[test]
fn contract_abs() {
    check_contract(Operation::Abs, 5, "", "");
}

// verifies: REQ-OPS-050
#[test]
fn contract_sin() {
    check_contract(Operation::Sin, 5, "", "");
}

// verifies: REQ-OPS-051
#[test]
fn contract_cos() {
    check_contract(Operation::Cos, 5, "", "");
}

// verifies: REQ-OPS-052
#[test]
fn contract_pow() {
    check_contract(Operation::Pow, 5, "", "");
}

// verifies: REQ-OPS-053
#[test]
fn contract_min() {
    check_contract(Operation::Min, 5, "", "");
}

// verifies: REQ-OPS-054
#[test]
fn contract_max() {
    check_contract(Operation::Max, 5, "", "");
}

// verifies: REQ-OPS-055
#[test]
fn contract_clip() {
    check_contract(Operation::Clip, 5, "", "min max");
}

// verifies: REQ-OPS-056
#[test]
fn contract_reduce_min() {
    check_contract(Operation::ReduceMin, 5, "axes", "keepdims");
}

// verifies: REQ-OPS-057
#[test]
fn contract_argmax() {
    check_contract(Operation::ArgMax, 5, "axis", "keepdims");
}

// verifies: REQ-JSON-010
#[test]
fn older_opsets_keep_their_semantics_in_each_later_version() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let mut compared = 0;
    for case in corpus.cases() {
        let run = |graph: Graph| {
            let inputs = graph
                .step_inputs()
                .iter()
                .map(|&position| case.inputs[position].1.clone())
                .collect::<Vec<_>>();
            let stateful = !graph.state.is_empty();
            let executor = ReferenceExecutor::new_with_resolver(
                graph,
                FileWeightResolver::new(corpus.directory()),
            )
            .unwrap();
            let outputs = executor
                .execute_typed_outputs(&case.named_inputs())
                .unwrap();
            let mut steps = Vec::new();
            if stateful {
                let mut state = executor.initial_state().unwrap();
                for _ in 0..8 {
                    steps.push(executor.execute_step(&mut state, &inputs).unwrap());
                }
            }
            (outputs, steps)
        };
        let expected = run(case.graph.clone());
        for version in case.graph.opset_version + 1..=5 {
            let mut graph = case.graph.clone();
            graph.opset_version = version;
            graph.validate().unwrap();
            let upgraded = json::from_json(&json::to_json(&graph)).unwrap();
            assert_eq!(upgraded, graph);
            assert_eq!(run(upgraded), expected, "{} opset {version}", case.name);
            compared += 1;
        }
    }
    assert!(compared > 0);
}
