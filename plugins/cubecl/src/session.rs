use cubecl::{metal::MetalDevice, prelude::*, server::Handle};
use g0_ir::backends::reject_args;
use g0_ir::weights::{FileWeightResolver, WeightResolver};
use g0_ir::{
    AttributeValue, BackendError, DType, EmitOptions, ExecutionPlan, Graph, Operation,
    RuntimeTensor, TensorData, TensorValue, ValueId,
};

use crate::kernels::{self, BinaryOp};
use crate::runtime::SharedConstants;
use crate::runtime_kernels;
use crate::{error, prepare_graph, resolve_constants, BACKEND};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionStats {
    pub preparations: usize,
    pub logical_buffers: usize,
    pub logical_bytes: usize,
    pub constant_uploads: usize,
    pub constant_upload_bytes: usize,
    pub invocations: usize,
    pub input_uploads: usize,
    pub input_upload_bytes: usize,
    pub dispatches: usize,
    pub output_reads: usize,
    pub output_read_bytes: usize,
}

/// Host-observed intervals for diagnostic benchmark calls.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SessionTiming {
    pub upload_ns: u128,
    pub dispatch_ns: u128,
    pub sync_ns: u128,
    pub read_ns: u128,
}

#[derive(Clone, Copy)]
enum Dispatch {
    MatMul {
        x: ValueId,
        w: ValueId,
        y: ValueId,
        m: usize,
        k: usize,
        n: usize,
        /// Extent of the inner batch axis.
        inner: usize,
        /// Strides of the outer and inner batch axis; zero broadcasts.
        x_batch: [usize; 2],
        w_batch: [usize; 2],
        bias: Option<ValueId>,
        /// K and N come from a constant right operand and cannot change.
        model_kn: bool,
    },
    Binary {
        x: ValueId,
        z: ValueId,
        y: ValueId,
        dims: [usize; 4],
        x_stride: [usize; 4],
        z_stride: [usize; 4],
        op: BinaryOp,
    },
    ReLU {
        x: ValueId,
        y: ValueId,
        /// ONNX `Relu`: NaN stays NaN (`crate::relu`).
        nan: bool,
    },
    Tanh {
        x: ValueId,
        y: ValueId,
    },
    Remap {
        x: ValueId,
        y: ValueId,
        dims: [usize; 4],
        stride: [usize; 4],
    },
    Softmax {
        x: ValueId,
        y: ValueId,
        width: usize,
    },
    LayerNorm {
        x: ValueId,
        scale: Option<ValueId>,
        bias: Option<ValueId>,
        y: ValueId,
        width: usize,
        epsilon: f32,
        /// A constant scale or bias fixes the width in the model.
        model_width: bool,
    },
    Reduce {
        x: ValueId,
        y: ValueId,
        kept: [usize; 4],
        reduced: [usize; 4],
        stride: [usize; 4],
        count: usize,
        mean: bool,
    },
}

fn sequence(values: [usize; 4]) -> SequenceArg<usize> {
    values.into()
}

/// Constants for exact unsigned 32-bit division by `d >= 2`: the multiplier
/// and the final shift of Granlund and Montgomery's method.
/// A power of two has multiplier zero and its logarithm as shift.
/// Values per vector of the runtime LayerNorm: four when every row starts on
/// a four-value boundary, else one. The choice is bounded, not per shape.
fn layer_norm_vector(width: usize) -> usize {
    if width.is_multiple_of(4) {
        4
    } else {
        1
    }
}

fn division(d: usize) -> (usize, usize) {
    if d.is_power_of_two() {
        return (0, d.trailing_zeros() as usize);
    }
    let l = usize::BITS - (d - 1).leading_zeros();
    let multiplier = ((1u64 << 32) * ((1u64 << l) - d as u64)) / d as u64 + 1;
    (multiplier as usize, l as usize - 1)
}

/// Output axes of a runtime-size index kernel, innermost first. Unit axes
/// are dropped and neighbours merged where every operand addresses them
/// contiguously. All but the outermost axis carry division constants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Axes {
    rank: usize,
    dims: [usize; 4],
    magic: [usize; 4],
    shift: [usize; 4],
    strides: [[usize; 4]; 2],
    /// Operands whose offset equals the output index.
    dense: [bool; 2],
}

/// Consecutive outputs per invocation of the runtime-size binary kernel.
fn binary_group(axes: &Axes) -> usize {
    if axes.rank > 0 && axes.dims[0].is_multiple_of(4) {
        4
    } else {
        1
    }
}

impl Axes {
    fn new(dims: [usize; 4], strides: [[usize; 4]; 2]) -> Self {
        let mut axes = Self::default();
        for axis in (0..4).rev() {
            let r = axes.rank;
            if dims[axis] == 1 {
                continue;
            }
            if r > 0
                && (0..2).all(|o| strides[o][axis] == axes.strides[o][r - 1] * axes.dims[r - 1])
            {
                axes.dims[r - 1] *= dims[axis];
            } else {
                axes.dims[r] = dims[axis];
                for (target, source) in axes.strides.iter_mut().zip(&strides) {
                    target[r] = source[axis];
                }
                axes.rank += 1;
            }
        }
        for axis in 0..axes.rank.saturating_sub(1) {
            (axes.magic[axis], axes.shift[axis]) = division(axes.dims[axis]);
        }
        for o in 0..2 {
            let mut expected = 1;
            axes.dense[o] = (0..axes.rank).all(|axis| {
                let dense = axes.strides[o][axis] == expected;
                expected *= axes.dims[axis];
                dense
            });
        }
        axes
    }

    fn args(&self, operand: usize) -> [SequenceArg<usize>; 4] {
        [self.dims, self.magic, self.shift, self.strides[operand]].map(sequence)
    }
}

/// Reduced axes of a runtime-size reduction, outermost first, as loop
/// extents and steps. Unit axes are dropped and contiguous neighbours merged.
fn reduced_loops(reduced: [usize; 4], stride: [usize; 4]) -> (usize, [usize; 4], [usize; 4]) {
    let (mut levels, mut extent, mut step) = (0, [1; 4], [0; 4]);
    for axis in 0..4 {
        if reduced[axis] == 1 {
            continue;
        }
        if levels > 0 && step[levels - 1] == stride[axis] * reduced[axis] {
            extent[levels - 1] *= reduced[axis];
            step[levels - 1] = stride[axis];
        } else {
            extent[levels] = reduced[axis];
            step[levels] = stride[axis];
            levels += 1;
        }
    }
    (levels, extent, step)
}

fn padded(shape: &[usize]) -> [usize; 4] {
    let mut result = [1; 4];
    result[4 - shape.len()..].copy_from_slice(shape);
    result
}

fn dense_strides(dims: [usize; 4]) -> [usize; 4] {
    [dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1]
}

fn broadcast_strides(shape: &[usize]) -> [usize; 4] {
    let dims = padded(shape);
    let mut result = dense_strides(dims);
    for (dim, stride) in dims.into_iter().zip(&mut result) {
        if dim == 1 {
            *stride = 0;
        }
    }
    result
}

fn batch_strides(shape: &[usize]) -> [usize; 2] {
    let [outer, inner, ..] = broadcast_strides(shape);
    [outer, inner]
}

// links: DES-CUBECL-002
// links: DES-CUBECL-006
// links: DES-CUBECL-009
// satisfies: REQ-CUBECL-003
// satisfies: REQ-CUBECL-013
// satisfies: REQ-CUBECL-020
fn schedule(plan: &ExecutionPlan) -> Vec<Dispatch> {
    let graph = plan.graph();
    let shape = |id: ValueId| graph.values[id.0].tensor.shape.as_slice();
    plan.execution_order()
        .iter()
        .filter_map(|id| {
            let node = &graph.nodes[id.0];
            let y = node.outputs[0];
            if matches!(node.operation, Operation::Input | Operation::Constant) {
                return None;
            }
            let x = node.inputs[0];
            let dims = padded(shape(y));
            Some(match node.operation {
                Operation::MatMul => {
                    let w = node.inputs[1];
                    let xd = padded(shape(x));
                    let wd = padded(shape(w));
                    let (m, k, n) = (xd[2], xd[3], wd[3]);
                    Dispatch::MatMul {
                        x,
                        w,
                        y,
                        m,
                        k,
                        n,
                        inner: dims[1],
                        x_batch: batch_strides(shape(x)),
                        w_batch: batch_strides(shape(w)),
                        bias: None,
                        model_kn: graph.values[w.0].data.is_some(),
                    }
                }
                Operation::Add | Operation::Mul | Operation::Div => Dispatch::Binary {
                    x,
                    z: node.inputs[1],
                    y,
                    dims,
                    x_stride: broadcast_strides(shape(x)),
                    z_stride: broadcast_strides(shape(node.inputs[1])),
                    op: match node.operation {
                        Operation::Mul => BinaryOp::Mul,
                        Operation::Div => BinaryOp::Div,
                        _ => BinaryOp::Add,
                    },
                },
                Operation::ReLU => Dispatch::ReLU {
                    x,
                    y,
                    nan: crate::relu::keeps_nan(node),
                },
                Operation::Tanh => Dispatch::Tanh { x, y },
                Operation::Reshape => Dispatch::Remap {
                    x,
                    y,
                    dims,
                    stride: dense_strides(dims),
                },
                Operation::Transpose => {
                    let AttributeValue::Ints(perm) = &node.attributes["perm"] else {
                        unreachable!("validated permutation")
                    };
                    let rank = shape(x).len();
                    let input_stride = dense_strides(padded(shape(x)));
                    let mut stride = [0; 4];
                    for (axis, &source) in perm.iter().enumerate() {
                        stride[4 - rank + axis] = input_stride[4 - rank + source as usize];
                    }
                    Dispatch::Remap { x, y, dims, stride }
                }
                Operation::Softmax => Dispatch::Softmax {
                    x,
                    y,
                    width: dims[3],
                },
                Operation::LayerNorm => {
                    let AttributeValue::Ints(normalized) = &node.attributes["normalized_shape"]
                    else {
                        unreachable!("validated normalized shape")
                    };
                    let epsilon = match node.attributes.get("epsilon") {
                        Some(AttributeValue::Float(value)) => *value as f32,
                        Some(AttributeValue::Int(value)) => *value as f32,
                        None => 1e-5,
                        _ => unreachable!("validated epsilon"),
                    };
                    Dispatch::LayerNorm {
                        x,
                        scale: node.inputs.get(1).copied(),
                        bias: node.inputs.get(2).copied(),
                        y,
                        width: normalized.iter().product::<i64>() as usize,
                        model_width: node.inputs[1..]
                            .iter()
                            .any(|v| graph.values[v.0].data.is_some()),
                        // Metal flushes subnormals; keep constant rows finite.
                        epsilon: if epsilon.is_subnormal() {
                            f32::MIN_POSITIVE
                        } else {
                            epsilon
                        },
                    }
                }
                Operation::ReduceSum | Operation::ReduceMean => {
                    let AttributeValue::Ints(axes) = &node.attributes["axes"] else {
                        unreachable!("validated axes")
                    };
                    let rank = shape(x).len();
                    let input = padded(shape(x));
                    let mut kept = input;
                    let mut reduced = [1; 4];
                    for &axis in axes {
                        let axis =
                            if axis < 0 { rank as i64 + axis } else { axis } as usize + 4 - rank;
                        kept[axis] = 1;
                        reduced[axis] = input[axis];
                    }
                    Dispatch::Reduce {
                        x,
                        y,
                        kept,
                        reduced,
                        stride: dense_strides(input),
                        count: reduced.iter().product(),
                        mean: node.operation == Operation::ReduceMean,
                    }
                }
                _ => unreachable!("prepared operation"),
            })
        })
        .collect()
}

/// Fuse adjacent dispatches only when both intermediates have exactly one
/// consumer, are hidden, and the column bias is already available.
// links: DES-CUBECL-004
// satisfies: REQ-CUBECL-006
fn fuse(plan: &ExecutionPlan, dispatches: &mut Vec<Dispatch>) -> Vec<(ValueId, ValueId, ValueId)> {
    let graph = plan.graph();
    let memory = plan.memory_plan();
    let mut removed = Vec::new();
    let mut i = 0;
    while i + 2 < dispatches.len() {
        if let [Dispatch::MatMul { y: mm, n, .. }, Dispatch::Binary {
            x,
            z,
            y: added,
            op: BinaryOp::Add,
            ..
        }, Dispatch::ReLU {
            x: relu_input,
            y: output,
            nan: false,
        }] = &dispatches[i..i + 3]
        {
            let (mm, n, added, output) = (*mm, *n, *added, *output);
            let bias = if *x == mm {
                Some(*z)
            } else if *z == mm {
                Some(*x)
            } else {
                None
            };
            if let Some(bias) = bias {
                let single = |id: ValueId| {
                    memory.tensors[id.0].lifetime.uses == 1 && !graph.outputs.contains(&id)
                };
                if *relu_input == added
                    && single(mm)
                    && single(added)
                    && graph.values[bias.0].tensor.shape == [n]
                    && memory.tensors[bias.0].lifetime.first < memory.tensors[mm.0].lifetime.first
                    && graph.values[mm.0].tensor.shape == graph.values[output.0].tensor.shape
                {
                    if let Dispatch::MatMul { y, bias: arg, .. } = &mut dispatches[i] {
                        *y = output;
                        *arg = Some(bias);
                    }
                    removed.push((mm, added, output));
                    dispatches.drain(i + 1..i + 3);
                }
            }
        }
        i += 1;
    }
    removed
}

/// Reuse the core lifetimes, shortening eliminated temporaries and moving
/// the fused output's birth and bias read to the MatMul position. Reassign
/// slots because the earlier output can overlap the original input slots.
fn storage(
    plan: &ExecutionPlan,
    removed: &[(ValueId, ValueId, ValueId)],
) -> (Vec<usize>, Vec<Option<usize>>) {
    let memory = plan.memory_plan();
    if removed.is_empty() {
        return (
            memory.slots.clone(),
            memory.tensors.iter().map(|t| t.slot).collect(),
        );
    }
    let mut tensors = memory.tensors.clone();
    let mut eliminated = vec![false; tensors.len()];
    for &(mm, add, output) in removed {
        eliminated[mm.0] = true;
        eliminated[add.0] = true;
        tensors[output.0].lifetime.first = tensors[mm.0].lifetime.first;
    }
    // Keeping original last-use positions is conservative, including the bias.
    let mut order: Vec<_> = (0..tensors.len())
        .filter(|&i| tensors[i].slot.is_some() && !eliminated[i])
        .collect();
    order.sort_by_key(|&i| tensors[i].lifetime.first);
    let mut slots: Vec<usize> = Vec::new();
    let mut last = Vec::new();
    let mut assignment = vec![None; tensors.len()];
    for i in order {
        let t = &tensors[i];
        let slot = (0..slots.len())
            .filter(|&s| last[s] < t.lifetime.first && slots[s] >= t.bytes)
            .min_by_key(|&s| (slots[s], s))
            .unwrap_or_else(|| {
                slots.push(t.bytes);
                last.push(0);
                slots.len() - 1
            });
        last[slot] = t.lifetime.last;
        assignment[i] = Some(slot);
    }
    for &(mm, add, output) in removed {
        // Eliminated handles are never dispatched or read. Alias the final
        // equal-size view so no additional allocation is required.
        assignment[mm.0] = assignment[output.0];
        assignment[add.0] = assignment[output.0];
    }
    (slots, assignment)
}

pub(crate) fn metal_client(index: u16) -> Result<Client, BackendError> {
    let device =
        cubecl::Device::metal(MetalDevice::IntegratedGpu(usize::from(index))).map_err(error)?;
    Ok(device.client())
}

/// A checked concrete plan with resolved constants, before any device allocation.
pub(crate) struct Prepared {
    plan: ExecutionPlan,
    dispatches: Vec<Dispatch>,
    slot_sizes: Vec<usize>,
    assignments: Vec<Option<usize>>,
    constants: Vec<Option<Vec<f32>>>,
    /// Constants that every plan of a runtime session shares.
    /// Shared through the runtime session; `Some(true)` for model constants,
    /// `Some(false)` for constants that optimization derived from them.
    shared: Vec<Option<bool>>,
    /// Buffers owned by this plan, without shared constants.
    buffers: usize,
    bytes: usize,
    runtime_sizes: bool,
}

impl Prepared {
    pub(crate) fn new(
        graph: &Graph,
        options: &EmitOptions,
        skip_graph_optimization: bool,
        weights: Option<&dyn WeightResolver>,
        shared_constants: Option<&SharedConstants>,
        runtime_sizes: bool,
    ) -> Result<Self, BackendError> {
        let plan = prepare_graph(graph, skip_graph_optimization)?;
        let constants = resolve_constants(graph, &plan, weights, &|data, bytes| {
            shared_constants.is_some_and(|shared| shared.knows(data, bytes))
        })?;
        let shared: Vec<_> = plan
            .graph()
            .values
            .iter()
            .map(|value| {
                let data = value.data.as_ref().filter(|_| shared_constants.is_some())?;
                Some(SharedConstants::is_model_constant(graph, data))
            })
            .collect();
        let mut dispatches = schedule(&plan);
        let removed = if options.no_optimize {
            Vec::new()
        } else {
            fuse(&plan, &mut dispatches)
        };
        let (slot_sizes, assignments) = storage(&plan, &removed);
        let mut prepared = Self {
            plan,
            dispatches,
            slot_sizes,
            assignments,
            constants,
            shared,
            buffers: 0,
            bytes: 0,
            runtime_sizes,
        };
        let (mut buffers, mut bytes) = (0, 0usize);
        for size in prepared.owned_sizes() {
            bytes = bytes
                .checked_add(size)
                .ok_or_else(|| error("GPU storage size overflow"))?;
            buffers += 1;
        }
        (prepared.buffers, prepared.bytes) = (buffers, bytes);
        Ok(prepared)
    }

    fn unslotted(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let tensors = self.plan.memory_plan().tensors.iter().enumerate();
        tensors
            .filter(|(_, t)| t.slot.is_none())
            .map(|(i, t)| (i, t.bytes))
    }

    fn owned_sizes(&self) -> impl Iterator<Item = usize> + '_ {
        let unslotted = self.unslotted().filter(|&(i, _)| self.shared[i].is_none());
        self.slot_sizes
            .iter()
            .copied()
            .chain(unslotted.map(|(_, size)| size))
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Upper bound of the shared constants that still need an upload.
    pub(crate) fn new_shared_bytes(&self) -> usize {
        self.unslotted()
            .filter(|&(i, _)| self.shared[i].is_some() && self.constants[i].is_some())
            .map(|(_, size)| size)
            .sum()
    }

    pub(crate) fn check_pages(&self, client: &Client) -> Result<(), BackendError> {
        let max_page = client.properties().memory.max_page_size;
        let mut sizes = self
            .slot_sizes
            .iter()
            .copied()
            .chain(self.unslotted().map(|(_, size)| size));
        if sizes.any(|size| size as u64 > max_page) {
            return Err(error("tensor exceeds maximum GPU allocation"));
        }
        Ok(())
    }

    /// Create the plan's buffers and upload constants that are not shared yet.
    pub(crate) fn allocate(
        self,
        client: Client,
        rows: Option<usize>,
        mut shared_constants: Option<&mut SharedConstants>,
    ) -> Result<CubeClSession, BackendError> {
        let mut stats = SessionStats {
            preparations: 1,
            logical_buffers: self.buffers,
            logical_bytes: self.bytes,
            ..SessionStats::default()
        };
        let slots: Vec<_> = self
            .slot_sizes
            .iter()
            .map(|&size| client.empty(size))
            .collect();
        let tensors = &self.plan.memory_plan().tensors;
        let mut buffers = Vec::with_capacity(tensors.len());
        let mut derived = Vec::new();
        for (i, tensor) in tensors.iter().enumerate() {
            let data = self.plan.graph().values[i].data.as_ref();
            let buffer = if let Some(slot) = self.assignments[i] {
                // All views start at aligned offset zero; restrict the logical size.
                slots[slot]
                    .clone()
                    .offset_end((self.slot_sizes[slot] - tensor.bytes) as u64)
            } else if let (Some(model), Some(shared), Some(data)) =
                (self.shared[i], shared_constants.as_deref_mut(), data)
            {
                if !model {
                    derived.push((data.clone(), tensor.bytes));
                }
                match (shared.acquire(data, tensor.bytes), &self.constants[i]) {
                    (Some(handle), _) => handle,
                    (None, Some(values)) => shared.upload(&client, data, values, model),
                    (None, None) => unreachable!("resolved constant"),
                }
            } else if let Some(values) = &self.constants[i] {
                stats.constant_uploads += 1;
                stats.constant_upload_bytes += tensor.bytes;
                client.create_from_slice(f32::as_bytes(values))
            } else {
                client.empty(tensor.bytes)
            };
            buffers.push(buffer);
        }
        cubecl::future::block_on(client.sync_buffers(&buffers)).map_err(error)?;
        Ok(CubeClSession {
            client,
            plan: self.plan,
            dispatches: self.dispatches,
            buffers,
            stats,
            unusable: false,
            rows,
            runtime_sizes: self.runtime_sizes,
            derived,
            _thread: std::marker::PhantomData,
        })
    }
}

/// One concrete graph and its persistent GPU buffer handles.
// links: DES-CUBECL-003
// satisfies: REQ-CUBECL-005
pub struct CubeClSession {
    client: Client,
    plan: ExecutionPlan,
    dispatches: Vec<Dispatch>,
    buffers: Vec<Handle>,
    stats: SessionStats,
    unusable: bool,
    rows: Option<usize>,
    /// Launch the runtime-size kernels of dynamic sessions.
    runtime_sizes: bool,
    /// Derived constants this plan shares through a runtime session.
    derived: Vec<(TensorData, usize)>,
    // CubeCL selects the current thread's stream. Keep this session on its owning thread.
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl CubeClSession {
    pub fn prepare(graph: &Graph, options: &EmitOptions, index: u16) -> Result<Self, BackendError> {
        Self::prepare_with_rows(graph, options, index, None)
    }

    /// Select a row variant for differential measurements. None uses the measured default.
    #[doc(hidden)]
    pub fn prepare_with_rows(
        graph: &Graph,
        options: &EmitOptions,
        index: u16,
        rows: Option<usize>,
    ) -> Result<Self, BackendError> {
        Self::build(graph, options, index, rows, options.no_optimize, false)
    }

    /// Use the runtime-size kernels of dynamic sessions for a concrete graph,
    /// for differential tests and measurements.
    #[doc(hidden)]
    pub fn prepare_with_runtime_sizes(
        graph: &Graph,
        options: &EmitOptions,
        index: u16,
        rows: Option<usize>,
    ) -> Result<Self, BackendError> {
        Self::build(graph, options, index, rows, options.no_optimize, true)
    }

    /// Execute a previously prepared graph, applying only backend fusion.
    pub fn prepare_prepared(
        graph: &Graph,
        options: &EmitOptions,
        index: u16,
    ) -> Result<Self, BackendError> {
        Self::build(graph, options, index, None, true, false)
    }

    fn build(
        graph: &Graph,
        options: &EmitOptions,
        index: u16,
        rows: Option<usize>,
        skip_graph_optimization: bool,
        runtime_sizes: bool,
    ) -> Result<Self, BackendError> {
        if rows.is_some_and(|r| !matches!(r, 1 | 4 | 8)) {
            return Err(error("MatMul rows must be 1, 4 or 8"));
        }
        reject_args(BACKEND, options)?;
        let resolver = options.weights_dir.as_ref().map(FileWeightResolver::new);
        let prepared = Prepared::new(
            graph,
            options,
            skip_graph_optimization,
            resolver.as_ref().map(|r| r as _),
            None,
            runtime_sizes,
        )?;
        let client = metal_client(index)?;
        prepared.check_pages(&client)?;
        if client
            .properties()
            .memory
            .max_memory()
            .is_some_and(|max| prepared.bytes as u64 > max)
        {
            return Err(error("plan exceeds GPU memory budget"));
        }
        prepared.allocate(client, rows, None)
    }

    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    pub(crate) fn derived_constants(&self) -> &[(TensorData, usize)] {
        &self.derived
    }

    fn matmul_rows(&self, m: usize, k: usize, n: usize) -> usize {
        self.rows.unwrap_or(if m >= 128 && k >= 256 && n >= 128 {
            4
        } else {
            1
        })
    }

    /// Distinct kernels with their compile-time arguments that this schedule
    /// launches. Each one is a separate compiled pipeline.
    #[doc(hidden)]
    pub fn kernel_variants(&self) -> Vec<String> {
        let runtime = self.runtime_sizes;
        let mut variants: Vec<_> = self
            .dispatches
            .iter()
            .map(|dispatch| match *dispatch {
                Dispatch::MatMul {
                    m,
                    k,
                    n,
                    inner,
                    x_batch,
                    w_batch,
                    bias,
                    model_kn,
                    ..
                } => {
                    let rows = self.matmul_rows(m, k, n);
                    let split = x_batch[0] != 0 || w_batch[0] != 0;
                    let fused = bias.is_some();
                    match (runtime, model_kn) {
                        (true, true) => {
                            format!("matmul_model k={k} n={n} split={split} rows={rows} fused={fused}")
                        }
                        (true, false) => format!("matmul split={split} rows={rows} fused={fused}"),
                        (false, _) => format!(
                            "matmul m={m} k={k} n={n} inner={inner} split={split} x={x_batch:?} w={w_batch:?} rows={rows} fused={fused}"
                        ),
                    }
                }
                Dispatch::Binary {
                    dims,
                    x_stride,
                    z_stride,
                    op,
                    ..
                } if !runtime => format!("binary {dims:?} {x_stride:?} {z_stride:?} {op:?}"),
                Dispatch::Binary {
                    dims,
                    x_stride,
                    z_stride,
                    op,
                    ..
                } => {
                    let axes = Axes::new(dims, [x_stride, z_stride]);
                    format!(
                        "binary rank={} dense={:?} group={} {op:?}",
                        axes.rank,
                        axes.dense,
                        binary_group(&axes)
                    )
                }
                Dispatch::ReLU { nan: false, .. } => "relu".into(),
                Dispatch::ReLU { nan: true, .. } => "relu nan".into(),
                Dispatch::Tanh { .. } => "tanh".into(),
                Dispatch::Remap { dims, stride, .. } if !runtime => {
                    format!("remap {dims:?} {stride:?}")
                }
                Dispatch::Remap { dims, stride, .. } => {
                    format!("remap rank={}", Axes::new(dims, [stride; 2]).rank)
                }
                Dispatch::Softmax { width, .. } if !runtime => format!("softmax {width}"),
                Dispatch::Softmax { .. } => "softmax".into(),
                Dispatch::LayerNorm {
                    width,
                    scale,
                    bias,
                    model_width,
                    ..
                } => {
                    let (scaled, biased) = (scale.is_some(), bias.is_some());
                    if runtime && !model_width {
                        let vector = layer_norm_vector(width);
                        format!("layer_norm vector={vector} scaled={scaled} biased={biased}")
                    } else {
                        format!("layer_norm {width} scaled={scaled} biased={biased}")
                    }
                }
                Dispatch::Reduce {
                    kept,
                    reduced,
                    stride,
                    count,
                    mean,
                    ..
                } if !runtime => format!("reduce {kept:?} {reduced:?} {stride:?} {count} {mean}"),
                Dispatch::Reduce {
                    kept,
                    reduced,
                    stride,
                    mean,
                    ..
                } => format!(
                    "reduce rank={} levels={} mean={mean}",
                    Axes::new(kept, [stride; 2]).rank,
                    reduced_loops(reduced, stride).0
                ),
            })
            .collect();
        variants.sort();
        variants.dedup();
        variants
    }
    pub fn stats(&self) -> SessionStats {
        self.stats
    }
    pub fn device_name(&self) -> &str {
        &self.client.properties().identity.name
    }

    /// Includes allocator and auxiliary caches on the owning CubeCL stream.
    pub fn allocator_usage(&self) -> cubecl::MemoryUsage {
        self.client
            .memory_report(cubecl::MemoryScope::CurrentStream)
            .usage()
    }

    pub fn execute(
        &mut self,
        inputs: &[RuntimeTensor],
    ) -> Result<Vec<RuntimeTensor>, BackendError> {
        self.execute_inner(inputs, None)
    }

    #[doc(hidden)]
    pub fn execute_profiled(
        &mut self,
        inputs: &[RuntimeTensor],
    ) -> Result<(Vec<RuntimeTensor>, SessionTiming), BackendError> {
        let mut timing = SessionTiming::default();
        let output = self.execute_inner(inputs, Some(&mut timing))?;
        Ok((output, timing))
    }

    /// Re-dispatch the last uploaded inputs for resident-device diagnostics.
    /// Output readback still takes place, separately timed, for verification.
    #[doc(hidden)]
    pub fn execute_resident_profiled(
        &mut self,
    ) -> Result<(Vec<RuntimeTensor>, SessionTiming), BackendError> {
        if self.unusable || self.stats.invocations == 0 {
            return Err(error(
                "resident diagnostic requires a successful prior invocation",
            ));
        }
        self.unusable = true;
        let mut timing = SessionTiming::default();
        let result = self.execute_validated(&[], Some(&mut timing));
        if result.is_ok() {
            self.unusable = false;
            self.stats.invocations += 1;
        }
        Ok((result?, timing))
    }

    fn execute_inner(
        &mut self,
        inputs: &[RuntimeTensor],
        timing: Option<&mut SessionTiming>,
    ) -> Result<Vec<RuntimeTensor>, BackendError> {
        if self.unusable {
            return Err(error("session is unusable after a device error"));
        }
        let graph = self.plan.graph();
        if inputs.len() != graph.inputs.len() {
            return Err(error("incorrect input count"));
        }
        for (&id, input) in graph.inputs.iter().zip(inputs) {
            let tensor = &graph.values[id.0].tensor;
            if input.dtype != DType::Float32
                || input.shape != tensor.shape
                || !matches!(&input.value, TensorValue::F32(data) if data.len() == self.plan.memory_plan().tensors[id.0].bytes / 4)
            {
                return Err(error(format!(
                    "input {} does not match prepared FP32 tensor {:?}",
                    id.0, tensor.shape
                )));
            }
        }
        // Input validation precedes any write. A submitted device failure
        // invalidates this session; the caller can prepare a fresh one.
        self.unusable = true;
        let result = self.execute_validated(inputs, timing);
        if result.is_ok() {
            self.unusable = false;
            self.stats.invocations += 1;
        }
        result
    }

    fn execute_validated(
        &mut self,
        inputs: &[RuntimeTensor],
        mut timing: Option<&mut SessionTiming>,
    ) -> Result<Vec<RuntimeTensor>, BackendError> {
        let mut start = timing.as_ref().map(|_| std::time::Instant::now());
        let graph = self.plan.graph();
        for (&id, input) in graph.inputs.iter().zip(inputs) {
            let data = input.value.as_f32().expect("validated FP32");
            let bytes = f32::as_bytes(data);
            self.client.write(
                &self.buffers[id.0],
                cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec()),
            );
            self.stats.input_uploads += 1;
            self.stats.input_upload_bytes += bytes.len();
        }
        if let (Some(timing), Some(t)) = (timing.as_deref_mut(), start) {
            timing.upload_ns = t.elapsed().as_nanos();
            start = Some(std::time::Instant::now());
        }
        let count = |id: ValueId| self.plan.memory_plan().tensors[id.0].bytes / 4;
        // Every view has its exact logical length. Shape validation, rank and
        // dispatch limits guarantee every kernel index is within that view.
        let arg = |id: ValueId| unsafe {
            BufferArg::from_raw_parts(self.buffers[id.0].clone(), count(id))
        };
        let grid = |id| CubeCount::Static(count(id).div_ceil(64) as u32, 1, 1);
        let block = CubeDim::new_1d(64);
        for dispatch in &self.dispatches {
            unsafe {
                match *dispatch {
                    Dispatch::MatMul {
                        x,
                        w,
                        y,
                        m,
                        k,
                        n,
                        inner,
                        x_batch,
                        w_batch,
                        bias,
                        model_kn,
                    } => {
                        let rows = self.matmul_rows(m, k, n);
                        let threads = count(y) / (m * n) * m.div_ceil(rows) * n;
                        let cubes = CubeCount::Static(threads.div_ceil(64) as u32, 1, 1);
                        let split = x_batch[0] != 0 || w_batch[0] != 0;
                        let [x_outer, x_inner] = x_batch;
                        let [w_outer, w_inner] = w_batch;
                        let (bias_arg, fused) = (arg(bias.unwrap_or(w)), bias.is_some());
                        if !self.runtime_sizes {
                            kernels::matmul::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                arg(x),
                                arg(w),
                                bias_arg,
                                arg(y),
                                m,
                                k,
                                n,
                                inner,
                                split,
                                x_batch,
                                w_batch,
                                rows,
                                fused,
                            )
                        } else if model_kn {
                            runtime_kernels::matmul_model::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                arg(x),
                                arg(w),
                                bias_arg,
                                arg(y),
                                m,
                                k,
                                n,
                                inner,
                                x_outer,
                                x_inner,
                                w_outer,
                                w_inner,
                                split,
                                rows,
                                fused,
                            )
                        } else {
                            runtime_kernels::matmul::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                arg(x),
                                arg(w),
                                bias_arg,
                                arg(y),
                                m,
                                k,
                                n,
                                inner,
                                x_outer,
                                x_inner,
                                w_outer,
                                w_inner,
                                split,
                                rows,
                                fused,
                            )
                        }
                    }
                    Dispatch::Binary {
                        x,
                        z,
                        y,
                        dims,
                        x_stride,
                        z_stride,
                        op,
                    } if !self.runtime_sizes => kernels::binary::launch_unchecked(
                        &self.client,
                        grid(y),
                        block,
                        arg(x),
                        arg(z),
                        arg(y),
                        dims,
                        x_stride,
                        z_stride,
                        op,
                    ),
                    Dispatch::Binary {
                        x,
                        z,
                        y,
                        dims,
                        x_stride,
                        z_stride,
                        op,
                    } => {
                        let axes = Axes::new(dims, [x_stride, z_stride]);
                        let group = binary_group(&axes);
                        let [dims, magic, shift, x_stride] = axes.args(0);
                        let [.., z_stride] = axes.args(1);
                        runtime_kernels::binary::launch_unchecked(
                            &self.client,
                            CubeCount::Static((count(y) / group).div_ceil(64) as u32, 1, 1),
                            block,
                            arg(x),
                            arg(z),
                            arg(y),
                            dims,
                            magic,
                            shift,
                            x_stride,
                            z_stride,
                            axes.rank,
                            (axes.dense[0], axes.dense[1]),
                            group,
                            op,
                        )
                    }
                    Dispatch::ReLU { x, y, nan: false } => kernels::relu::launch_unchecked(
                        &self.client,
                        grid(y),
                        block,
                        arg(x),
                        arg(y),
                    ),
                    Dispatch::ReLU { x, y, nan: true } => kernels::relu_nan::launch_unchecked(
                        &self.client,
                        grid(y),
                        block,
                        arg(x),
                        arg(y),
                    ),
                    Dispatch::Tanh { x, y } => kernels::tanh::launch_unchecked(
                        &self.client,
                        grid(y),
                        block,
                        arg(x),
                        arg(y),
                    ),
                    Dispatch::Remap { x, y, dims, stride } if !self.runtime_sizes => {
                        kernels::remap::launch_unchecked(
                            &self.client,
                            grid(y),
                            block,
                            arg(x),
                            arg(y),
                            dims,
                            stride,
                        )
                    }
                    Dispatch::Remap { x, y, dims, stride } => {
                        let axes = Axes::new(dims, [stride; 2]);
                        let [dims, magic, shift, stride] = axes.args(0);
                        runtime_kernels::remap::launch_unchecked(
                            &self.client,
                            grid(y),
                            block,
                            arg(x),
                            arg(y),
                            dims,
                            magic,
                            shift,
                            stride,
                            axes.rank,
                        )
                    }
                    Dispatch::Softmax { x, y, width } => {
                        let cubes = CubeCount::Static((count(y) / width).div_ceil(64) as u32, 1, 1);
                        if self.runtime_sizes {
                            runtime_kernels::softmax::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                arg(x),
                                arg(y),
                                width,
                            )
                        } else {
                            kernels::softmax::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                arg(x),
                                arg(y),
                                width,
                            )
                        }
                    }
                    Dispatch::LayerNorm {
                        x,
                        scale,
                        bias,
                        y,
                        width,
                        epsilon,
                        model_width,
                    } => {
                        let cubes = CubeCount::Static((count(y) / width).div_ceil(64) as u32, 1, 1);
                        let (scale_arg, bias_arg) =
                            (arg(scale.unwrap_or(x)), arg(bias.unwrap_or(x)));
                        // A width fixed by the model keeps the compile-time kernel.
                        let vector = layer_norm_vector(width);
                        if self.runtime_sizes && !model_width && vector > 1 {
                            // Rows start on vector boundaries; each view holds
                            // whole vectors.
                            let varg = |id: ValueId| {
                                BufferArg::from_raw_parts(
                                    self.buffers[id.0].clone(),
                                    count(id) / vector,
                                )
                            };
                            runtime_kernels::layer_norm_vector::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                varg(x),
                                varg(scale.unwrap_or(x)),
                                varg(bias.unwrap_or(x)),
                                varg(y),
                                epsilon,
                                width / vector,
                                scale.is_some(),
                                bias.is_some(),
                            )
                        } else if self.runtime_sizes && !model_width {
                            runtime_kernels::layer_norm::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                arg(x),
                                scale_arg,
                                bias_arg,
                                arg(y),
                                epsilon,
                                width,
                                scale.is_some(),
                                bias.is_some(),
                            )
                        } else {
                            kernels::layer_norm::launch_unchecked(
                                &self.client,
                                cubes,
                                block,
                                arg(x),
                                scale_arg,
                                bias_arg,
                                arg(y),
                                epsilon,
                                width,
                                scale.is_some(),
                                bias.is_some(),
                            )
                        }
                    }
                    Dispatch::Reduce {
                        x,
                        y,
                        kept,
                        reduced,
                        stride,
                        count,
                        mean,
                    } if !self.runtime_sizes => kernels::reduce::launch_unchecked(
                        &self.client,
                        grid(y),
                        block,
                        arg(x),
                        arg(y),
                        kept,
                        reduced,
                        stride,
                        count,
                        mean,
                    ),
                    Dispatch::Reduce {
                        x,
                        y,
                        kept,
                        reduced,
                        stride,
                        count,
                        mean,
                    } => {
                        let axes = Axes::new(kept, [stride; 2]);
                        let [dims, magic, shift, stride_arg] = axes.args(0);
                        let (levels, extent, step) = reduced_loops(reduced, stride);
                        runtime_kernels::reduce::launch_unchecked(
                            &self.client,
                            grid(y),
                            block,
                            arg(x),
                            arg(y),
                            dims,
                            magic,
                            shift,
                            stride_arg,
                            sequence(extent),
                            sequence(step),
                            count,
                            axes.rank,
                            levels,
                            mean,
                        )
                    }
                }
            }
            self.stats.dispatches += 1;
        }
        if let (Some(timing), Some(t)) = (timing.as_deref_mut(), start) {
            timing.dispatch_ns = t.elapsed().as_nanos();
            start = Some(std::time::Instant::now());
        }
        cubecl::future::block_on(self.client.sync_buffers(&self.buffers)).map_err(error)?;
        if let (Some(timing), Some(t)) = (timing.as_deref_mut(), start) {
            timing.sync_ns = t.elapsed().as_nanos();
            start = Some(std::time::Instant::now());
        }
        let mut outputs = Vec::with_capacity(graph.outputs.len());
        for &id in &graph.outputs {
            let bytes = self
                .client
                .read_one(self.buffers[id.0].clone())
                .map_err(error)?;
            if bytes.len() != self.plan.memory_plan().tensors[id.0].bytes {
                return Err(error("unexpected output byte length"));
            }
            self.stats.output_reads += 1;
            self.stats.output_read_bytes += bytes.len();
            outputs.push(RuntimeTensor {
                dtype: DType::Float32,
                shape: graph.values[id.0].tensor.shape.clone(),
                value: TensorValue::F32(f32::from_bytes(&bytes).to_vec()),
            });
        }
        if let (Some(timing), Some(t)) = (timing, start) {
            timing.read_ns = t.elapsed().as_nanos();
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The device computes in 32-bit unsigned arithmetic.
    fn divide(n: u32, d: usize) -> u32 {
        let (multiplier, shift) = division(d);
        if multiplier == 0 {
            return n >> shift;
        }
        let t = ((u64::from(n) * multiplier as u64) >> 32) as u32;
        (t + ((n - t) >> 1)) >> shift
    }

    #[test]
    fn division_constants_are_exact_for_all_32_bit_dividends() {
        let divisors = (2..5000).chain([
            65_535,
            65_536,
            65_537,
            1 << 20,
            3 << 29,
            1 << 31,
            u32::MAX as usize,
        ]);
        for d in divisors {
            let samples = (0..2000u32).chain([d as u32 - 1, d as u32, u32::MAX - 1, u32::MAX]);
            let multiples = (1..64u32).flat_map(|k| {
                let n = (d as u64 * u64::from(k)).min(u64::from(u32::MAX)) as u32;
                [n.saturating_sub(1), n, n.saturating_add(1)]
            });
            for n in samples.chain(multiples) {
                assert_eq!(divide(n, d), n / d as u32, "{n} / {d}");
            }
        }
    }

    #[test]
    fn axes_drop_units_and_merge_contiguous_neighbours() {
        let dense = |d: [usize; 4]| dense_strides(d);
        let equal = Axes::new([2, 3, 4, 5], [dense([2, 3, 4, 5]); 2]);
        assert_eq!((equal.rank, equal.dims[0]), (1, 120));
        let broadcast = Axes::new([8, 4, 512, 256], [dense([8, 4, 512, 256]), [0, 256, 0, 1]]);
        assert_eq!(broadcast.rank, 4);
        // Axes 2 and 3 of the input are read contiguously and merge.
        let transpose = Axes::new([1, 5, 4, 3], [[0, 1, 15, 5]; 2]);
        assert_eq!((transpose.rank, transpose.dims), (2, [12, 5, 0, 0]));
        assert_eq!(transpose.strides[0], [5, 1, 0, 0]);
        assert_eq!(
            reduced_loops([1, 3, 4, 1], [60, 20, 5, 1]),
            (1, [12, 1, 1, 1], [5, 0, 0, 0])
        );
        assert_eq!(reduced_loops([2, 1, 4, 1], [60, 20, 5, 1]).0, 2);
    }
}
