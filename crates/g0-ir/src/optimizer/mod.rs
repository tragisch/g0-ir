//! Backend-neutral graph optimization and transformation reporting.
//!
//! [`optimize`] returns a rebuilt graph using conservative passes: unused-node
//! elimination, constant folding, identity removal and data-movement rewrites.
//! Use [`optimize_with_options`] with [`OptimizationOptions`] to select passes
//! and obtain an [`OptimizationReport`]. Optional fusions may introduce newer
//! operations, so check the target's [`crate::Capabilities`] afterwards.
//!
//! # Example
//!
//! ```rust
//! use g0_ir::{DType, Graph, TensorType};
//! use g0_ir::optimizer::{optimize_with_options, OptimizationOptions};
//!
//! let mut graph = Graph::new("identity");
//! let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
//! let y = graph.reshape("y", x, [2])?;
//! graph.set_output(y)?;
//! let result = optimize_with_options(&graph, OptimizationOptions::all())?;
//! assert_eq!(result.report.identities_eliminated, 1);
//! assert!(result.report.nodes_after < result.report.nodes_before);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod rewrites;
use rewrites::{
    expanded_matmul_operands, is_identity_node, masked_softmax_pattern, merged_transpose,
    reshape_source,
};

use std::collections::VecDeque;
use std::fmt;

use crate::graph::{
    element_count, AttributeValue, Graph, GraphError, Node, NodeId, Operation, TensorData, ValueId,
};
use crate::runtime::{evaluate_node, TensorValue};
use crate::types::DType;
use crate::validation::ValidationError;

/// Controls the backend-neutral optimization passes applied to a graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OptimizationOptions {
    /// Removes nodes that cannot contribute to a graph output or input.
    pub dead_code_elimination: bool,
    /// Removes shape operations that do not change the tensor contract and
    /// merges chains of `Transpose` into one.
    pub identity_elimination: bool,
    /// Evaluates supported all-constant FP32 subgraphs at compile time.
    pub constant_folding: bool,
    /// Collapses chains of `Reshape`, `Squeeze`, `Unsqueeze`, `Transpose`, and
    /// `Slice` into at most one `Slice` and one `Transpose` per consumer.
    pub layout_propagation: bool,
    /// Replaces the exported attention-mask pattern around `Softmax` with one
    /// `MaskedSoftmax` (Opset 4). Off by default, because it introduces an
    /// operation that not every backend lowers.
    pub fuse_masked_softmax: bool,
}

impl OptimizationOptions {
    /// Enables all currently available conservative passes.
    pub const fn all() -> Self {
        Self {
            dead_code_elimination: true,
            identity_elimination: true,
            constant_folding: true,
            layout_propagation: true,
            fuse_masked_softmax: false,
        }
    }

    /// Enables the fusions that introduce operations beyond Opset 3.
    pub const fn with_fusions(mut self) -> Self {
        self.fuse_masked_softmax = true;
        self
    }

    /// Disables every pass. This is useful for testing graph rebuilding.
    pub const fn none() -> Self {
        Self {
            dead_code_elimination: false,
            identity_elimination: false,
            constant_folding: false,
            layout_propagation: false,
            fuse_masked_softmax: false,
        }
    }
}

impl Default for OptimizationOptions {
    fn default() -> Self {
        Self::all()
    }
}

/// Counts the transformations performed by an optimization run.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OptimizationReport {
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub removed_nodes: usize,
    pub identities_eliminated: usize,
    pub transposes_merged: usize,
    pub constants_folded: usize,
    pub reshapes_merged: usize,
    pub masked_softmaxes_fused: usize,
    pub layout_rewrites: usize,
}

/// The optimized graph together with an audit-friendly transformation report.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizationResult {
    pub graph: Graph,
    pub report: OptimizationReport,
}

/// Errors raised while validating or rebuilding an optimized graph.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum OptimizeError {
    Validation(ValidationError),
    Graph(GraphError),
    MissingMappedValue { value: ValueId },
}

impl fmt::Display for OptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(error) => write!(f, "cannot optimize invalid graph: {error}"),
            Self::Graph(error) => write!(f, "cannot rebuild optimized graph: {error}"),
            Self::MissingMappedValue { value } => {
                write!(f, "optimized graph has no mapping for value v{}", value.0)
            }
        }
    }
}

impl std::error::Error for OptimizeError {}

impl From<ValidationError> for OptimizeError {
    fn from(value: ValidationError) -> Self {
        Self::Validation(value)
    }
}

impl From<GraphError> for OptimizeError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}

/// Optimizes a graph with all currently available conservative passes.
pub fn optimize(graph: &Graph) -> Result<Graph, OptimizeError> {
    Ok(optimize_with_options(graph, OptimizationOptions::all())?.graph)
}

/// Optimizes a graph and returns both the rebuilt graph and transformation counts.
// links: DES-OPT-001
// satisfies: REQ-OPT-001
// satisfies: REQ-OPT-003
// links: DES-OPT-004
// satisfies: REQ-OPT-009
pub fn optimize_with_options(
    graph: &Graph,
    options: OptimizationOptions,
) -> Result<OptimizationResult, OptimizeError> {
    // Layout rewrites append nodes to the graph; another rebuilding pass
    // removes what they replaced and merges what they exposed.
    const MAX_LAYOUT_ROUNDS: usize = 8;
    let (mut current, mut counts) = run_pass(graph, options)?;
    if options.layout_propagation {
        for _ in 0..MAX_LAYOUT_ROUNDS {
            let rewrites = crate::layout::propagate(&mut current);
            if rewrites == 0 {
                break;
            }
            counts.layout_rewrites += rewrites;
            let (next, next_counts) = run_pass(&current, options)?;
            current = next;
            counts.add(&next_counts);
        }
    }
    let report = OptimizationReport {
        nodes_before: graph.nodes.len(),
        nodes_after: current.nodes.len(),
        removed_nodes: graph.nodes.len().saturating_sub(current.nodes.len()),
        identities_eliminated: counts.identities_eliminated,
        transposes_merged: counts.transposes_merged,
        constants_folded: counts.constants_folded,
        reshapes_merged: counts.reshapes_merged,
        masked_softmaxes_fused: counts.masked_softmaxes_fused,
        layout_rewrites: counts.layout_rewrites,
    };
    Ok(OptimizationResult {
        graph: current,
        report,
    })
}

#[derive(Default)]
struct PassCounts {
    identities_eliminated: usize,
    transposes_merged: usize,
    constants_folded: usize,
    reshapes_merged: usize,
    masked_softmaxes_fused: usize,
    layout_rewrites: usize,
}

impl PassCounts {
    fn add(&mut self, other: &Self) {
        self.identities_eliminated += other.identities_eliminated;
        self.transposes_merged += other.transposes_merged;
        self.constants_folded += other.constants_folded;
        self.reshapes_merged += other.reshapes_merged;
        self.masked_softmaxes_fused += other.masked_softmaxes_fused;
    }
}

/// One rebuilding sweep: dead-code, identity, merge, fusion, and folding rules.
// links: DES-OPT-001
// satisfies: REQ-OPT-001
// satisfies: REQ-OPT-002
// satisfies: REQ-OPT-003
// links: DES-OPT-004
// satisfies: REQ-OPT-010
fn run_pass(
    graph: &Graph,
    options: OptimizationOptions,
) -> Result<(Graph, PassCounts), OptimizeError> {
    graph.validate()?;
    let order = topological_order(graph)?;
    let live_nodes = options
        .dead_code_elimination
        .then(|| find_live_nodes(graph));

    let mut optimized = Graph::new(graph.name.clone());
    optimized.opset_version = graph.opset_version;
    optimized.metadata = graph.metadata.clone();
    optimized.state = graph.state.clone();
    let mut value_map = vec![None; graph.values.len()];
    let mut identities_eliminated = 0;
    let mut transposes_merged = 0;
    let mut constants_folded = 0;
    let mut reshapes_merged = 0;
    let mut masked_softmaxes_fused = 0;

    for node_id in order {
        if live_nodes.as_ref().is_some_and(|live| !live[node_id.0]) {
            continue;
        }

        let node = &graph.nodes[node_id.0];
        let output_id = node.outputs[0];
        let mut mapped_inputs = node
            .inputs
            .iter()
            .copied()
            .map(|value| mapped_value(&value_map, value))
            .collect::<Result<Vec<_>, _>>()?;
        let mut attributes = node.attributes.clone();
        let mut merged = false;

        if options.identity_elimination {
            if let Some((source, perm)) = merged_transpose(&optimized, node, &mapped_inputs) {
                transposes_merged += 1;
                if perm
                    .iter()
                    .enumerate()
                    .all(|(axis, value)| *value == axis as i64)
                {
                    value_map[output_id.0] = Some(source);
                    continue;
                }
                mapped_inputs = vec![source];
                attributes.insert("perm".to_string(), AttributeValue::Ints(perm));
                merged = true;
            }
        }

        if options.identity_elimination && node.operation == Operation::Reshape {
            if let Some(source) = reshape_source(&optimized, mapped_inputs[0]) {
                mapped_inputs = vec![source];
                reshapes_merged += 1;
            }
        }

        if options.identity_elimination && node.operation == Operation::MatMul {
            expanded_matmul_operands(graph, node, &optimized, &mut mapped_inputs);
        }

        if options.fuse_masked_softmax && node.operation == Operation::Where {
            if let Some((scores, axis, mask_value)) =
                masked_softmax_pattern(&optimized, &mapped_inputs)
            {
                let attributes = std::collections::BTreeMap::from([
                    ("axis".to_string(), AttributeValue::Int(axis)),
                    ("mask_value".to_string(), AttributeValue::Float(mask_value)),
                ]);
                let new_value = append_node(
                    &mut optimized,
                    graph,
                    node,
                    Operation::MaskedSoftmax,
                    vec![scores],
                    attributes,
                    None,
                )?;
                value_map[output_id.0] = Some(new_value);
                masked_softmaxes_fused += 1;
                continue;
            }
        }

        if options.identity_elimination && is_identity_node(graph, node) {
            value_map[output_id.0] = Some(mapped_inputs[0]);
            identities_eliminated += 1;
            continue;
        }

        // A merged Transpose reads a non-constant source (a constant one would
        // have folded the inner Transpose), and its node no longer matches
        // the merged attributes, so it is never folded.
        let folded_data = (options.constant_folding && !merged)
            .then(|| fold_constant_node(graph, node, &mapped_inputs, &optimized))
            .flatten();

        let (operation, inputs, attributes, data) = match folded_data {
            Some(data) => {
                constants_folded += 1;
                (
                    Operation::Constant,
                    Vec::new(),
                    Default::default(),
                    Some(data),
                )
            }
            None => (
                node.operation.clone(),
                mapped_inputs,
                attributes,
                source_data(graph, output_id),
            ),
        };

        let new_value = append_node(
            &mut optimized,
            graph,
            node,
            operation,
            inputs,
            attributes,
            data,
        )?;
        value_map[output_id.0] = Some(new_value);
    }

    optimized.inputs = graph
        .inputs
        .iter()
        .copied()
        .map(|value| mapped_value(&value_map, value))
        .collect::<Result<Vec<_>, _>>()?;
    optimized.outputs = graph
        .outputs
        .iter()
        .copied()
        .map(|value| mapped_value(&value_map, value))
        .collect::<Result<Vec<_>, _>>()?;

    if options.dead_code_elimination {
        optimized = eliminate_dead_code(&optimized)?.0;
    }
    optimized.validate()?;

    let counts = PassCounts {
        identities_eliminated,
        transposes_merged,
        constants_folded,
        reshapes_merged,
        masked_softmaxes_fused,
        layout_rewrites: 0,
    };
    Ok((optimized, counts))
}

fn mapped_value(value_map: &[Option<ValueId>], value: ValueId) -> Result<ValueId, OptimizeError> {
    value_map
        .get(value.0)
        .and_then(|value| *value)
        .ok_or(OptimizeError::MissingMappedValue { value })
}

// links: DES-OPT-004
// satisfies: REQ-OPT-011
fn source_data(graph: &Graph, value: ValueId) -> Option<TensorData> {
    graph.values[value.0].data.clone()
}

fn append_node(
    optimized: &mut Graph,
    source: &Graph,
    source_node: &Node,
    operation: Operation,
    inputs: Vec<ValueId>,
    attributes: std::collections::BTreeMap<String, AttributeValue>,
    data: Option<TensorData>,
) -> Result<ValueId, GraphError> {
    let source_output = &source.values[source_node.outputs[0].0];
    let name = source_node
        .name
        .clone()
        .or_else(|| source_output.name.clone())
        .unwrap_or_else(|| format!("value_{}", source_node.outputs[0].0));
    let new_value = optimized.operation(
        name,
        operation,
        inputs,
        source_output.tensor.clone(),
        attributes,
    )?;
    let new_node = NodeId(optimized.nodes.len() - 1);
    optimized.nodes[new_node.0].name = source_node.name.clone();
    optimized.nodes[new_node.0].metadata = source_node.metadata.clone();
    optimized.values[new_value.0].name = source_output.name.clone();
    optimized.values[new_value.0].tensor.name = source_output.tensor.name.clone();
    optimized.values[new_value.0].data = data;
    Ok(new_value)
}

// links: DES-OPT-001
// satisfies: REQ-OPT-002
fn find_live_nodes(graph: &Graph) -> Vec<bool> {
    let mut live_nodes = vec![false; graph.nodes.len()];
    let mut visited_values = vec![false; graph.values.len()];
    let mut pending = graph
        .outputs
        .iter()
        .chain(graph.inputs.iter())
        .copied()
        .collect::<Vec<_>>();

    while let Some(value_id) = pending.pop() {
        if visited_values[value_id.0] {
            continue;
        }
        visited_values[value_id.0] = true;
        let Some(producer) = graph.values[value_id.0].producer else {
            continue;
        };
        if live_nodes[producer.0] {
            continue;
        }
        live_nodes[producer.0] = true;
        pending.extend(graph.nodes[producer.0].inputs.iter().copied());
    }

    live_nodes
}

fn eliminate_dead_code(graph: &Graph) -> Result<(Graph, usize), OptimizeError> {
    let order = topological_order(graph)?;
    let live_nodes = find_live_nodes(graph);
    let mut compacted = Graph::new(graph.name.clone());
    compacted.opset_version = graph.opset_version;
    compacted.metadata = graph.metadata.clone();
    compacted.state = graph.state.clone();
    let mut value_map = vec![None; graph.values.len()];

    for node_id in order {
        if !live_nodes[node_id.0] {
            continue;
        }
        let node = &graph.nodes[node_id.0];
        let inputs = node
            .inputs
            .iter()
            .copied()
            .map(|value| mapped_value(&value_map, value))
            .collect::<Result<Vec<_>, _>>()?;
        let output = node.outputs[0];
        let new_value = append_node(
            &mut compacted,
            graph,
            node,
            node.operation.clone(),
            inputs,
            node.attributes.clone(),
            source_data(graph, output),
        )?;
        value_map[output.0] = Some(new_value);
    }

    compacted.inputs = graph
        .inputs
        .iter()
        .copied()
        .map(|value| mapped_value(&value_map, value))
        .collect::<Result<Vec<_>, _>>()?;
    compacted.outputs = graph
        .outputs
        .iter()
        .copied()
        .map(|value| mapped_value(&value_map, value))
        .collect::<Result<Vec<_>, _>>()?;
    compacted.validate()?;
    let removed_nodes = graph.nodes.len().saturating_sub(compacted.nodes.len());
    Ok((compacted, removed_nodes))
}

// links: DES-OPT-002
// satisfies: REQ-OPT-006
// links: DES-OPT-004
// satisfies: REQ-OPT-012
fn fold_constant_node(
    graph: &Graph,
    node: &Node,
    mapped_inputs: &[ValueId],
    optimized: &Graph,
) -> Option<TensorData> {
    // Source nodes have nothing to fold. Expand and Pad only materialize
    // larger copies of their input, so folding them would grow the graph.
    if matches!(
        node.operation,
        Operation::Input | Operation::Constant | Operation::Expand | Operation::Pad
    ) {
        return None;
    }

    let input_data = mapped_inputs
        .iter()
        .map(|value| match optimized.values[value.0].data.as_ref()? {
            TensorData::Float32(data) => Some(TensorValue::F32(data.clone())),
            TensorData::Float64(data) => Some(TensorValue::F64(data.clone())),
            TensorData::Int64(data) => Some(TensorValue::I64(data.clone())),
            TensorData::Bool(data) => Some(TensorValue::Bool(data.clone())),
            TensorData::External(_) => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let input_refs = input_data.iter().collect::<Vec<_>>();

    let output = &graph.values[node.outputs[0].0].tensor;
    let values = evaluate_node(graph, node, &input_refs).ok()?;
    if values.len() != element_count(&output.shape) {
        return None;
    }
    match values {
        TensorValue::F32(values) if output.dtype == DType::Float32 => values
            .iter()
            .all(|value| value.is_finite())
            .then_some(TensorData::Float32(values)),
        TensorValue::F64(values) if output.dtype == DType::Float64 => values
            .iter()
            .all(|value| value.is_finite())
            .then_some(TensorData::Float64(values)),
        TensorValue::I64(values)
            if output.dtype == DType::Int64
                || output.dtype == DType::Int32
                    && values.iter().all(|value| i32::try_from(*value).is_ok()) =>
        {
            Some(TensorData::Int64(values))
        }
        TensorValue::Bool(values) if output.dtype == DType::Bool => Some(TensorData::Bool(values)),
        _ => None,
    }
}

fn topological_order(graph: &Graph) -> Result<Vec<NodeId>, OptimizeError> {
    let mut dependents = vec![Vec::<NodeId>::new(); graph.nodes.len()];
    let mut incoming = vec![0usize; graph.nodes.len()];
    for node in &graph.nodes {
        for input in &node.inputs {
            let producer = graph.values[input.0]
                .producer
                .ok_or(OptimizeError::MissingMappedValue { value: *input })?;
            dependents[producer.0].push(node.id);
            incoming[node.id.0] += 1;
        }
    }

    let mut ready = incoming
        .iter()
        .enumerate()
        .filter_map(|(index, count)| (*count == 0).then_some(NodeId(index)))
        .collect::<VecDeque<_>>();
    let mut order = Vec::with_capacity(graph.nodes.len());
    while let Some(node) = ready.pop_front() {
        order.push(node);
        for dependent in &dependents[node.0] {
            incoming[dependent.0] -= 1;
            if incoming[dependent.0] == 0 {
                ready.push_back(*dependent);
            }
        }
    }
    if order.len() == graph.nodes.len() {
        Ok(order)
    } else {
        Err(OptimizeError::Validation(ValidationError::Cycle))
    }
}
