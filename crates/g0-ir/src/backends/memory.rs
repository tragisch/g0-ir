//! Static payload sizes in the reference executor's representation.
//! Positions refer to ExecutionPlan::execution_order, not node IDs.
use super::{BackendError, DType, Graph, NodeId, Operation, ValueId};
use std::collections::BTreeSet;

/// Inclusive interval in execution order during which a value is live.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorLifetime {
    pub first: usize,
    /// Inclusive. The position after the last operation denotes a graph output.
    pub last: usize,
    pub uses: usize,
}

// links: DES-MEM-001
// satisfies: REQ-MEM-001
// links: DES-DYN-001
// satisfies: REQ-DYN-003
pub(crate) fn lifetimes(
    graph: &Graph,
    order: impl IntoIterator<Item = NodeId>,
) -> Vec<TensorLifetime> {
    let mut result = vec![
        TensorLifetime {
            first: 0,
            last: 0,
            uses: 0
        };
        graph.values.len()
    ];
    for (pos, id) in order.into_iter().enumerate() {
        let node = &graph.nodes[id.0];
        for &ValueId(i) in &node.outputs {
            result[i].first = pos;
            result[i].last = pos;
        }
        for &ValueId(i) in &node.inputs {
            result[i].last = pos;
            result[i].uses += 1;
        }
    }
    for &ValueId(i) in &graph.outputs {
        result[i].last = graph.nodes.len();
    }
    result
}

/// Size, alignment and optional temporary storage slot for one graph value.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TensorAllocation {
    pub lifetime: TensorLifetime,
    pub bytes: usize,
    pub alignment: usize,
    /// None for borrowed inputs and persistent constants.
    pub slot: Option<usize>,
}

/// Payload budgets exclude allocator overhead, kernel scratch and output copies.
/// State is counted separately from the input view and the next output.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryPlan {
    /// Indexed by ValueId.
    pub tensors: Vec<TensorAllocation>,
    /// Capacity in bytes of each independently aligned temporary slot.
    pub slots: Vec<usize>,
    pub temporary_bytes: usize,
    pub constant_bytes: usize,
    pub state_bytes: usize,
}

fn overflow() -> BackendError {
    BackendError::Other {
        backend: "memory planner".into(),
        message: "tensor storage size overflow".into(),
    }
}

// links: DES-MEM-002
// satisfies: REQ-MEM-006
fn width(dtype: &DType) -> usize {
    match dtype {
        DType::Bool | DType::UInt8 | DType::Int8 => 1,
        DType::Float16 | DType::BFloat16 | DType::Float32 => 4,
        DType::Int32 | DType::Int64 | DType::Float64 => 8,
    }
}

// links: DES-MEM-002
// satisfies: REQ-MEM-007
pub(crate) fn bytes(tensor: &crate::TensorType) -> Result<usize, BackendError> {
    crate::graph::checked_element_count(&tensor.shape)
        .and_then(|count| count.checked_mul(width(&tensor.dtype)))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(overflow)
}

pub(super) fn check_sizes(graph: &Graph) -> Result<(), BackendError> {
    for v in &graph.values {
        bytes(&v.tensor)?;
    }
    Ok(())
}

impl MemoryPlan {
    // links: DES-MEM-001
    // links: DES-MEM-002
    // satisfies: REQ-MEM-001
    // satisfies: REQ-MEM-002
    // satisfies: REQ-MEM-003
    // satisfies: REQ-MEM-004
    // satisfies: REQ-MEM-005
    // satisfies: REQ-MEM-008
    // satisfies: REQ-MEM-009
    // satisfies: REQ-MEM-010
    // satisfies: REQ-MEM-011
    pub(super) fn new(graph: &Graph, order: &[NodeId]) -> Result<Self, BackendError> {
        let tensors = lifetimes(graph, order.iter().copied())
            .into_iter()
            .zip(&graph.values)
            .map(|(lifetime, value)| {
                Ok(TensorAllocation {
                    lifetime,
                    bytes: bytes(&value.tensor)?,
                    alignment: width(&value.tensor.dtype),
                    slot: None,
                })
            })
            .collect::<Result<Vec<_>, BackendError>>()?;
        let mut plan = Self {
            tensors,
            slots: vec![],
            temporary_bytes: 0,
            constant_bytes: 0,
            state_bytes: 0,
        };
        for pair in &graph.state {
            let size = plan.tensors[graph.inputs[pair.input].0].bytes;
            plan.state_bytes = plan
                .state_bytes
                .checked_add(size.checked_mul(pair.depth).ok_or_else(overflow)?)
                .ok_or_else(overflow)?;
        }
        // Release only after the final reader has finished. The ordered free
        // list selects the smallest compatible capacity, then lowest slot ID.
        let mut releases = vec![Vec::new(); order.len() + 1];
        let mut free = BTreeSet::<(&str, usize, usize)>::new();
        for (pos, id) in order.iter().enumerate() {
            if pos > 0 {
                free.extend(releases[pos - 1].drain(..));
            }
            let node = &graph.nodes[id.0];
            for &ValueId(i) in &node.outputs {
                let tensor = &mut plan.tensors[i];
                let size = tensor.bytes;
                match node.operation {
                    Operation::Input => continue,
                    Operation::Constant => {
                        plan.constant_bytes =
                            plan.constant_bytes.checked_add(size).ok_or_else(overflow)?;
                        continue;
                    }
                    _ => {}
                }
                let ty = graph.values[i].tensor.dtype.as_str();
                let slot = if let Some(&key) = free
                    .range((ty, size, 0)..=(ty, usize::MAX, usize::MAX))
                    .next()
                {
                    free.remove(&key);
                    key.2
                } else {
                    plan.temporary_bytes = plan
                        .temporary_bytes
                        .checked_add(size)
                        .ok_or_else(overflow)?;
                    plan.slots.push(size);
                    plan.slots.len() - 1
                };
                tensor.slot = Some(slot);
                releases[tensor.lifetime.last].push((ty, plan.slots[slot], slot));
            }
        }
        Ok(plan)
    }
}
