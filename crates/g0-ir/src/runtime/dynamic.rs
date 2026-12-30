//! Opt-in fixed-rank runtime shapes and bounded concrete execution plans.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::Arc;

use crate::graph::{broadcast_shape, checked_element_count, convolution_output_dim, slice_length};
use crate::serialization::json::{evaluate_dimension, read_runtime_graph, JsonError};
use crate::{
    AttributeValue, DType, Graph, Node, NodeId, Operation, ReferenceExecutor, TensorData,
    TensorLifetime, TensorValue, WeightResolver,
};

#[cfg(test)]
thread_local! {
    static SHAPE_BINDINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GRAPH_SPECIALIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_shape_events() -> (usize, usize) {
    (
        SHAPE_BINDINGS.with(|count| count.replace(0)),
        GRAPH_SPECIALIZATIONS.with(|count| count.replace(0)),
    )
}

/// A dimension in a fixed-rank runtime model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RuntimeDimension {
    Fixed(usize),
    Expression(String),
    Unknown,
}

/// Inclusive bounds for a declared symbol.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DimensionBounds {
    pub min: usize,
    pub max: Option<usize>,
}

#[derive(Clone, Debug)]
pub(crate) enum ExpressionTarget {
    Attribute {
        node: usize,
        name: String,
        index: usize,
    },
    Constant {
        value: usize,
        index: usize,
    },
}

/// A runtime-only reshape target may copy zero extents and infer one axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReshapeMode {
    CopyZero,
    LiteralZero,
}

/// The immutable topology and symbolic tensor contracts of a loaded model.
#[derive(Clone, Debug)]
pub struct RuntimeGraph {
    pub(crate) graph: Graph,
    pub(crate) shapes: Vec<Vec<RuntimeDimension>>,
    pub(crate) bounds: BTreeMap<String, DimensionBounds>,
    pub(crate) anonymous_sources: BTreeMap<String, (usize, usize)>,
    pub(crate) expressions: Vec<(ExpressionTarget, String)>,
    pub(crate) reshape_modes: BTreeMap<usize, ReshapeMode>,
    pub(crate) order: Vec<NodeId>,
    pub(crate) lifetimes: Vec<TensorLifetime>,
}

/// A concrete tensor with its logical dtype and invocation shape.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub value: TensorValue,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuntimeShapeError(String);

impl fmt::Display for RuntimeShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RuntimeShapeError {}

fn error(message: impl Into<String>) -> RuntimeShapeError {
    RuntimeShapeError(message.into())
}

impl RuntimeGraph {
    // links: DES-DYN-002
    // satisfies: REQ-DYN-005
    pub fn from_json(input: &str) -> Result<Self, JsonError> {
        read_runtime_graph(input)
    }

    /// Load a load-time template, such as a PyTorch export with symbolic
    /// dimensions, as a runtime model. See
    /// [`crate::serialization::json::template_to_runtime`].
    // links: DES-DYN-002
    // satisfies: REQ-DYN-019
    pub fn from_template(input: &str) -> Result<Self, JsonError> {
        read_runtime_graph(&crate::serialization::json::template_to_runtime(input)?)
    }

    pub fn input_shapes(&self) -> impl Iterator<Item = &[RuntimeDimension]> {
        self.graph
            .inputs
            .iter()
            .map(|id| self.shapes[id.0].as_slice())
    }

    pub fn dimensions(&self) -> &BTreeMap<String, DimensionBounds> {
        &self.bounds
    }

    /// The loaded topology. Ranks, dtypes, operations and constant data are
    /// those of the model; runtime extents are placeholders until
    /// [`RuntimeGraph::specialize`] binds them.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    fn label(&self, value: usize) -> String {
        self.graph.values[value]
            .name
            .clone()
            .unwrap_or_else(|| format!("v{value}"))
    }

    fn resolve_dimension(
        &self,
        dim: &RuntimeDimension,
        bindings: &BTreeMap<String, usize>,
        context: &str,
    ) -> Result<Option<usize>, RuntimeShapeError> {
        match dim {
            RuntimeDimension::Fixed(size) => Ok(Some(*size)),
            RuntimeDimension::Unknown => Ok(None),
            RuntimeDimension::Expression(expr) => {
                let result = evaluate_dimension(expr, bindings, context)
                    .map_err(|e| error(e.to_string()))?;
                usize::try_from(result)
                    .map(Some)
                    .map_err(|_| error(format!("{context}: negative dimension `{expr}`")))
            }
        }
    }

    fn check_dimensions(
        &self,
        id: usize,
        actual: &[usize],
        bindings: &BTreeMap<String, usize>,
    ) -> Result<(), RuntimeShapeError> {
        let label = self.label(id);
        if actual.len() != self.shapes[id].len() {
            return Err(error(format!(
                "{label}: expected rank {}, got {}",
                self.shapes[id].len(),
                actual.len()
            )));
        }
        for (axis, (dim, size)) in self.shapes[id].iter().zip(actual).enumerate() {
            let context = format!("tensor {label} dimension {axis}");
            if let Some(expected) = self.resolve_dimension(dim, bindings, &context)? {
                if expected != *size {
                    return Err(error(format!("{context}: expected {expected}, got {size}")));
                }
            }
        }
        check_size(actual, &self.graph.values[id].tensor.dtype, &label)
    }

    /// Bind one invocation and prepare its concrete tensor descriptors.
    /// The loaded topology is retained and the original model is not mutated.
    // links: DES-DYN-002
    // satisfies: REQ-DYN-005
    // satisfies: REQ-DYN-006
    pub fn specialize(&self, input_shapes: &[Vec<usize>]) -> Result<Graph, RuntimeShapeError> {
        #[cfg(test)]
        SHAPE_BINDINGS.with(|count| count.set(count.get() + 1));
        if input_shapes.len() != self.graph.inputs.len() {
            return Err(error(format!(
                "expected {} inputs, got {}",
                self.graph.inputs.len(),
                input_shapes.len()
            )));
        }
        let mut bindings = BTreeMap::new();
        for (id, actual) in self.graph.inputs.iter().zip(input_shapes) {
            let dims = &self.shapes[id.0];
            let name = self.label(id.0);
            if dims.len() != actual.len() {
                return Err(error(format!(
                    "{name}: expected rank {}, got {}",
                    dims.len(),
                    actual.len()
                )));
            }
            for (axis, (dim, size)) in dims.iter().zip(actual).enumerate() {
                if let RuntimeDimension::Expression(symbol) = dim {
                    if let Some(bounds) = self.bounds.get(symbol) {
                        if *size < bounds.min || bounds.max.is_some_and(|max| *size > max) {
                            return Err(error(format!("tensor {name} dimension {axis}: `{symbol}`={size} outside declared bounds")));
                        }
                        if let Some(previous) = bindings.insert(symbol.clone(), *size) {
                            if previous != *size {
                                return Err(error(format!("tensor {name} dimension {axis}: conflicting `{symbol}` binding {size}, expected {previous}")));
                            }
                        }
                    }
                }
            }
        }
        for (symbol, &(value, axis)) in &self.anonymous_sources {
            let position = self
                .graph
                .inputs
                .iter()
                .position(|id| id.0 == value)
                .expect("validated anonymous source");
            let size = input_shapes[position][axis];
            let bounds = &self.bounds[symbol];
            if size < bounds.min || bounds.max.is_some_and(|max| size > max) {
                return Err(error(format!(
                    "tensor {} dimension {axis}: anonymous extent {size} outside declared bounds",
                    self.label(value)
                )));
            }
            bindings.insert(symbol.clone(), size);
        }
        for name in self.bounds.keys() {
            if !bindings.contains_key(name) {
                return Err(error(format!("unbound runtime dimension `{name}`")));
            }
        }
        // Check every incoming shape before creating a concrete plan.
        for (id, shape) in self.graph.inputs.iter().zip(input_shapes) {
            self.check_dimensions(id.0, shape, &bindings)?;
        }
        let mut graph = self.graph.clone();
        #[cfg(test)]
        GRAPH_SPECIALIZATIONS.with(|count| count.set(count.get() + 1));
        for (id, actual) in graph.inputs.iter().zip(input_shapes) {
            graph.values[id.0].tensor.shape.clone_from(actual);
        }
        for (target, expr) in &self.expressions {
            let number = evaluate_dimension(expr, &bindings, "runtime shape expression")
                .map_err(|e| error(e.to_string()))?;
            match target {
                ExpressionTarget::Attribute { node, name, index } => {
                    if let Some(AttributeValue::Ints(values)) =
                        graph.nodes[*node].attributes.get_mut(name)
                    {
                        values[*index] = number;
                    } else {
                        return Err(error(format!(
                            "node {node}: invalid dynamic attribute {name}"
                        )));
                    }
                }
                ExpressionTarget::Constant { value, index } => {
                    if let Some(TensorData::Int64(values)) = &mut graph.values[*value].data {
                        values[*index] = number;
                    } else {
                        return Err(error(format!("value {value}: invalid dynamic constant")));
                    }
                }
            }
        }
        for &node_id in &self.order {
            if let Some(mode) = self.reshape_modes.get(&node_id.0) {
                let node = &graph.nodes[node_id.0];
                let input = node
                    .inputs
                    .first()
                    .ok_or_else(|| error("runtime Reshape has no input"))?;
                let shape = &graph.values[input.0].tensor.shape;
                let Some(AttributeValue::Ints(target)) = node.attributes.get("shape") else {
                    return Err(error("runtime Reshape has no shape target"));
                };
                let target = resolve_reshape(shape, target, *mode)
                    .map_err(|e| error(format!("node {} Reshape: {e}", node_id.0)))?;
                graph.nodes[node_id.0]
                    .attributes
                    .insert("shape".into(), AttributeValue::Ints(target));
            }
            let node = &graph.nodes[node_id.0];
            let out = node.outputs[0].0;
            if node.operation == Operation::Input {
                continue;
            }
            let actual = if node.operation == Operation::Constant {
                self.shapes[out]
                    .iter()
                    .enumerate()
                    .map(|(axis, dim)| {
                        let context = format!("constant {} dimension {axis}", self.label(out));
                        self.resolve_dimension(dim, &bindings, &context)?
                            .ok_or_else(|| error(format!("{context}: unknown constant extent")))
                    })
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                infer_shape(&graph, node).map_err(|e| {
                    error(format!(
                        "node {} ({}): {e}",
                        node.id.0,
                        node.operation.as_str()
                    ))
                })?
            };
            self.check_dimensions(out, &actual, &bindings)?;
            graph.values[out].tensor.shape = actual;
        }
        crate::validation::validate_graph_in_order(&graph, self.order.iter().copied())
            .map_err(|e| error(crate::validation::format_validation_error(&graph, &e)))?;
        Ok(graph)
    }
}

fn resolve_reshape(
    input: &[usize],
    target: &[i64],
    mode: ReshapeMode,
) -> Result<Vec<i64>, RuntimeShapeError> {
    let mut result = Vec::with_capacity(target.len());
    let mut inferred = None;
    for (axis, &extent) in target.iter().enumerate() {
        let value =
            match extent {
                -1 if inferred.is_none() => {
                    inferred = Some(axis);
                    1
                }
                0 if mode == ReshapeMode::CopyZero => *input
                    .get(axis)
                    .ok_or_else(|| error(format!("zero-copy axis {axis} exceeds input rank")))?,
                n if n >= 0 => usize::try_from(n).map_err(|_| error("reshape extent overflow"))?,
                _ => return Err(error(
                    "reshape target permits only one inferred extent and non-negative dimensions",
                )),
            };
        result.push(value);
    }
    let count =
        checked_element_count(input).ok_or_else(|| error("reshape input count overflow"))?;
    let known =
        checked_element_count(&result).ok_or_else(|| error("reshape target count overflow"))?;
    if let Some(axis) = inferred {
        if known == 0 || count % known != 0 {
            return Err(error(
                "reshape inferred extent is ambiguous or not integral",
            ));
        }
        result[axis] = count / known;
    } else if count != known {
        return Err(error("reshape changes element count"));
    }
    result
        .into_iter()
        .map(|n| i64::try_from(n).map_err(|_| error("reshape extent overflow")))
        .collect()
}

fn check_size(shape: &[usize], dtype: &DType, name: &str) -> Result<(), RuntimeShapeError> {
    if shape.iter().any(|&size| size > i64::MAX as usize) {
        return Err(error(format!(
            "tensor {name}: dimension overflows the signed shape range"
        )));
    }
    let width = match dtype {
        DType::Bool | DType::Int8 | DType::UInt8 => 1,
        DType::Float16 | DType::BFloat16 | DType::Float32 => 4,
        _ => 8,
    };
    let bytes = checked_element_count(shape).and_then(|n| n.checked_mul(width));
    if bytes.is_none_or(|n| n > isize::MAX as usize) {
        return Err(error(format!(
            "tensor {name}: shape {shape:?} byte count overflows"
        )));
    }
    Ok(())
}

fn axis(index: i64, rank: usize) -> Result<usize, RuntimeShapeError> {
    let rank = i64::try_from(rank).map_err(|_| error("rank overflow"))?;
    let index = if index < 0 { rank + index } else { index };
    if !(0..rank).contains(&index) {
        return Err(error(format!("axis {index} out of range for rank {rank}")));
    }
    Ok(index as usize)
}

fn infer_shape(graph: &Graph, node: &Node) -> Result<Vec<usize>, RuntimeShapeError> {
    let input = |i: usize| {
        node.inputs
            .get(i)
            .map(|id| graph.values[id.0].tensor.shape.as_slice())
            .ok_or_else(|| error(format!("missing operand {i}")))
    };
    let int = |name: &str, default: i64| match node.attributes.get(name) {
        Some(AttributeValue::Int(value)) => Ok(*value),
        None => Ok(default),
        _ => Err(error(format!("invalid {name} attribute"))),
    };
    let ints = |name: &str| match node.attributes.get(name) {
        Some(AttributeValue::Ints(value)) => Ok(value.as_slice()),
        _ => Err(error(format!("missing or invalid {name} attribute"))),
    };
    let extents = |name: &str| {
        ints(name)?
            .iter()
            .map(|&n| usize::try_from(n).map_err(|_| error(format!("negative {name} extent"))))
            .collect::<Result<Vec<_>, _>>()
    };
    let broadcast = |a: &[usize], b: &[usize]| {
        broadcast_shape(a, b).ok_or_else(|| error(format!("cannot broadcast {a:?} and {b:?}")))
    };
    use Operation::*;
    match node.operation {
        Add | Sub | Mul | Div | Pow | Min | Max | Equal | Less | LessOrEqual | Greater
        | GreaterOrEqual | And | Or => broadcast(input(0)?, input(1)?),
        Where => broadcast(&broadcast(input(0)?, input(1)?)?, input(2)?),
        Neg | Exp | Sqrt | GELU | SiLU | Erf | Log | Abs | Sin | Cos | Clip | ReLU | Sigmoid
        | Tanh | Not | Cast | Softmax | MaskedSoftmax | LayerNorm | RMSNorm | BatchNorm2D => {
            Ok(input(0)?.to_vec())
        }
        MatMul => {
            let (a, b) = (input(0)?, input(1)?);
            if a.len() < 2 || b.len() < 2 || a[a.len() - 1] != b[b.len() - 2] {
                return Err(error(format!("incompatible MatMul shapes {a:?} and {b:?}")));
            }
            let mut shape = broadcast(&a[..a.len() - 2], &b[..b.len() - 2])?;
            shape.extend([a[a.len() - 2], b[b.len() - 1]]);
            Ok(shape)
        }
        Reshape | Expand => extents("shape"),
        Transpose => {
            let shape = input(0)?;
            ints("perm")?
                .iter()
                .map(|&i| axis(i, shape.len()).map(|i| shape[i]))
                .collect()
        }
        Concat => {
            let mut shape = input(0)?.to_vec();
            let dim = axis(int("axis", 0)?, shape.len())?;
            for i in 1..node.inputs.len() {
                let other = input(i)?;
                if other.len() != shape.len()
                    || other
                        .iter()
                        .zip(&shape)
                        .enumerate()
                        .any(|(i, (a, b))| i != dim && a != b)
                {
                    return Err(error("incompatible Concat dimensions"));
                }
                shape[dim] = shape[dim]
                    .checked_add(other[dim])
                    .ok_or_else(|| error("Concat extent overflow"))?;
            }
            Ok(shape)
        }
        Gather => {
            let shape = input(0)?;
            let dim = axis(int("axis", 0)?, shape.len())?;
            let mut result = shape[..dim].to_vec();
            result.extend(input(1)?);
            result.extend(&shape[dim + 1..]);
            Ok(result)
        }
        Conv2D => {
            let (x, weights) = (input(0)?, input(1)?);
            if x.len() != 4 || weights.len() != 4 {
                return Err(error("Conv2D requires rank 4"));
            }
            let vector = |name, default: &[usize]| {
                if node.attributes.contains_key(name) {
                    extents(name)
                } else {
                    Ok(default.to_vec())
                }
            };
            let pads = vector("pads", &[0, 0, 0, 0])?;
            let strides = vector("strides", &[1, 1])?;
            let dilations = vector("dilations", &[1, 1])?;
            if pads.len() != 4
                || strides.len() != 2
                || dilations.len() != 2
                || strides.contains(&0)
                || dilations.contains(&0)
            {
                return Err(error("invalid Conv2D shape attributes"));
            }
            let height = convolution_output_dim(
                x[2],
                weights[2],
                pads[0],
                pads[2],
                strides[0],
                dilations[0],
            )
            .ok_or_else(|| error("invalid Conv2D output height"))?;
            let width = convolution_output_dim(
                x[3],
                weights[3],
                pads[1],
                pads[3],
                strides[1],
                dilations[1],
            )
            .ok_or_else(|| error("invalid Conv2D output width"))?;
            Ok(vec![x[0], weights[0], height, width])
        }
        Squeeze => {
            let shape = input(0)?;
            let dims = ints("axes")?
                .iter()
                .map(|&a| axis(a, shape.len()))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(shape
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (!dims.contains(&i)).then_some(v))
                .collect())
        }
        Unsqueeze => {
            let shape = input(0)?;
            let raw = ints("axes")?;
            let rank = shape
                .len()
                .checked_add(raw.len())
                .ok_or_else(|| error("rank overflow"))?;
            let dims = raw
                .iter()
                .map(|&a| axis(a, rank))
                .collect::<Result<Vec<_>, _>>()?;
            let mut input = shape.iter().copied();
            (0..rank)
                .map(|i| {
                    if dims.contains(&i) {
                        Ok(1)
                    } else {
                        input.next().ok_or_else(|| error("invalid Unsqueeze axes"))
                    }
                })
                .collect()
        }
        Slice => {
            let mut shape = input(0)?.to_vec();
            let (starts, ends) = (ints("starts")?, ints("ends")?);
            let axes: Vec<_> = match node.attributes.get("axes") {
                Some(AttributeValue::Ints(a)) => a.clone(),
                None => (0..starts.len() as i64).collect(),
                _ => return Err(error("invalid Slice axes")),
            };
            let steps: Vec<_> = match node.attributes.get("steps") {
                Some(AttributeValue::Ints(s)) => s.clone(),
                None => vec![1; starts.len()],
                _ => return Err(error("invalid Slice steps")),
            };
            if starts.len() != ends.len()
                || starts.len() != axes.len()
                || starts.len() != steps.len()
                || steps.contains(&0)
            {
                return Err(error("invalid Slice parameters"));
            }
            for ((&start, &end), (&dim, step)) in
                starts.iter().zip(ends).zip(axes.iter().zip(steps))
            {
                let dim = axis(dim, shape.len())?;
                shape[dim] = slice_length(shape[dim], start, end, step);
            }
            Ok(shape)
        }
        ReduceSum | ReduceMean | ReduceMax | ReduceMin | ArgMax => {
            let shape = input(0)?;
            let axes = if node.operation == ArgMax {
                vec![int("axis", 0)?]
            } else {
                ints("axes")?.to_vec()
            };
            let axes = axes
                .into_iter()
                .map(|a| axis(a, shape.len()))
                .collect::<Result<Vec<_>, _>>()?;
            let keep = match node.attributes.get("keepdims") {
                Some(AttributeValue::Bool(b)) => *b,
                None => true,
                _ => return Err(error("invalid keepdims")),
            };
            Ok(shape
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| {
                    if axes.contains(&i) {
                        keep.then_some(1)
                    } else {
                        Some(v)
                    }
                })
                .collect())
        }
        _ => Err(error(format!(
            "operation {} has no runtime shape rule",
            node.operation.as_str()
        ))),
    }
}

/// A runtime session retains up to eight concrete prepared plans, least recently
/// used first. The ordinary static executor does not enter this path.
pub struct RuntimeSession {
    model: RuntimeGraph,
    plans: VecDeque<(Vec<Vec<usize>>, ReferenceExecutor)>,
    resolver: Option<Arc<dyn WeightResolver>>,
    preparations: usize,
}

impl RuntimeSession {
    pub const MAX_CACHED_PLANS: usize = 8;

    pub fn new(model: RuntimeGraph) -> Self {
        Self {
            model,
            plans: VecDeque::new(),
            resolver: None,
            preparations: 0,
        }
    }

    /// Use the existing weight resolver contract for external constants.
    pub fn with_resolver<R: WeightResolver + 'static>(model: RuntimeGraph, resolver: R) -> Self {
        let mut session = Self::new(model);
        session.resolver = Some(Arc::new(resolver));
        session
    }

    pub fn cached_plans(&self) -> usize {
        self.plans.len()
    }

    /// Number of successfully prepared concrete plans, including evicted ones.
    pub fn prepared_plan_count(&self) -> usize {
        self.preparations
    }

    // links: DES-PREP-001
    // satisfies: REQ-PREP-001
    fn prepare(&self, shapes: &[Vec<usize>]) -> Result<ReferenceExecutor, RuntimeShapeError> {
        let graph = self.model.specialize(shapes)?;
        ReferenceExecutor::from_runtime_graph(
            graph,
            &self.model.order,
            &self.model.lifetimes,
            self.resolver.clone(),
        )
        .map_err(|e| error(e.to_string()))
    }

    /// Execute a typed invocation, returning concrete output shapes and payloads.
    // links: DES-DYN-002
    // satisfies: REQ-DYN-006
    // satisfies: REQ-DYN-007
    // links: DES-PREP-001
    // satisfies: REQ-PREP-002
    // satisfies: REQ-PREP-003
    pub fn execute(
        &mut self,
        inputs: &[RuntimeTensor],
    ) -> Result<Vec<RuntimeTensor>, RuntimeShapeError> {
        if inputs.len() != self.model.graph.inputs.len() {
            return Err(error(format!(
                "expected {} inputs, got {}",
                self.model.graph.inputs.len(),
                inputs.len()
            )));
        }
        for (id, input) in self.model.graph.inputs.iter().zip(inputs) {
            let expected = &self.model.graph.values[id.0].tensor.dtype;
            let name = self.model.label(id.0);
            if &input.dtype != expected {
                return Err(error(format!(
                    "tensor {name}: expected {expected}, got {}",
                    input.dtype
                )));
            }
            let correct_storage = match (expected, &input.value) {
                (DType::Float32 | DType::Float16 | DType::BFloat16, TensorValue::F32(_))
                | (DType::Float64, TensorValue::F64(_))
                | (DType::Int64, TensorValue::I64(_))
                | (DType::Bool, TensorValue::Bool(_)) => true,
                (DType::Int32, TensorValue::I64(values)) => {
                    values.iter().all(|v| i32::try_from(*v).is_ok())
                }
                _ => false,
            };
            if !correct_storage {
                return Err(error(format!(
                    "tensor {name}: payload storage does not match {expected}"
                )));
            }
            check_size(&input.shape, expected, &name)?;
            if checked_element_count(&input.shape) != Some(input.value.len()) {
                return Err(error(format!(
                    "tensor {name}: payload does not match shape {:?}",
                    input.shape
                )));
            }
        }
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape.clone()).collect();
        let position = self.plans.iter().position(|(key, _)| key == &shapes);
        let (key, plan) = match position {
            Some(position) => self.plans.remove(position).expect("located plan"),
            None => {
                let executor = self.prepare(&shapes)?;
                self.preparations = self.preparations.saturating_add(1);
                (shapes, executor)
            }
        };
        let data: Vec<_> = inputs.iter().map(|input| input.value.clone()).collect();
        let result = plan
            .execute_typed_outputs_positional(&data)
            .map(|outputs| {
                plan.graph()
                    .outputs
                    .iter()
                    .zip(outputs)
                    .map(|(id, value)| {
                        let tensor = &plan.graph().values[id.0].tensor;
                        RuntimeTensor {
                            dtype: tensor.dtype.clone(),
                            shape: tensor.shape.clone(),
                            value,
                        }
                    })
                    .collect()
            })
            .map_err(|e| error(e.to_string()));
        self.plans.push_back((key, plan));
        if self.plans.len() > Self::MAX_CACHED_PLANS {
            self.plans.pop_front();
        }
        result
    }
}
