//! Layout propagation for chains of data-movement operations.
//!
//! `Reshape`, `Squeeze`, `Unsqueeze`, `Transpose`, and `Slice` only move
//! elements. Any chain of them from a source tensor can be written as
//! `Reshape` to the finest set of axes ("atoms"), `Slice` on atoms,
//! `Reshape` that drops unit atoms, one `Transpose`, and a final `Reshape`.
//! Exporters produce long chains of these (PyTorch's `view`/`permute` around
//! attention); canonicalizing them leaves one `Transpose` and at most one
//! `Slice` per consumer instead of one copy per hop.
//!
//! A chain is rewritten only when that lowers the number of copied elements
//! (`Transpose` and `Slice` outputs), so the pass reaches a fixed point.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::graph::{element_count, AttributeValue, Graph, NodeId, Operation, ValueId};

/// Rewrites view chains in place and returns the number of rewritten
/// consumers. Replaced nodes stay in the graph until dead-code elimination.
// links: DES-OPT-003
// satisfies: REQ-OPT-007
pub(crate) fn propagate(graph: &mut Graph) -> usize {
    collapse_view_chains(graph) + move_across_row_ops(graph)
}

fn is_view_op(operation: &Operation) -> bool {
    matches!(
        operation,
        Operation::Reshape
            | Operation::Squeeze
            | Operation::Unsqueeze
            | Operation::Transpose
            | Operation::Slice
    )
}

/// Elements copied by `node`. Reshape-like operations alias their input.
fn copy_cost(graph: &Graph, node: &crate::graph::Node) -> usize {
    match node.operation {
        Operation::Transpose | Operation::Slice => {
            element_count(&graph.values[node.outputs[0].0].tensor.shape)
        }
        _ => 0,
    }
}

#[derive(Clone)]
struct Atom {
    full: usize,
    start: usize,
    len: usize,
}

/// Axes of the current tensor as ordered groups of source atoms.
#[derive(Clone)]
struct ViewState {
    atoms: Vec<Atom>,
    /// Atom ids in source (row-major) order.
    order: Vec<usize>,
    /// Atom ids per current axis, most significant first. Unit axes are empty.
    axes: Vec<Vec<usize>>,
}

impl ViewState {
    fn new(shape: &[usize]) -> Option<Self> {
        let mut state = Self {
            atoms: Vec::new(),
            order: Vec::new(),
            axes: Vec::new(),
        };
        for &dimension in shape {
            if dimension == 0 {
                return None;
            }
            if dimension == 1 {
                state.axes.push(Vec::new());
                continue;
            }
            let id = state.atoms.len();
            state.atoms.push(Atom {
                full: dimension,
                start: 0,
                len: dimension,
            });
            state.order.push(id);
            state.axes.push(vec![id]);
        }
        Some(state)
    }

    fn axis_len(&self, axis: usize) -> usize {
        self.axes[axis]
            .iter()
            .map(|id| self.atoms[*id].len)
            .product()
    }

    fn reshape(&mut self, shape: &[usize]) -> Option<()> {
        let mut pending: VecDeque<usize> = self.axes.iter().flatten().copied().collect();
        let mut axes = Vec::with_capacity(shape.len());
        for &dimension in shape {
            let mut group = Vec::new();
            let mut remaining = dimension;
            while remaining > 1 {
                let id = pending.pop_front()?;
                let len = self.atoms[id].len;
                if len <= remaining {
                    if remaining % len != 0 {
                        return None;
                    }
                    remaining /= len;
                    group.push(id);
                } else {
                    // Split the atom into `remaining` and the rest.
                    if len % remaining != 0 || self.atoms[id].len != self.atoms[id].full {
                        return None;
                    }
                    let rest = len / remaining;
                    self.atoms[id] = Atom {
                        full: remaining,
                        start: 0,
                        len: remaining,
                    };
                    let new_id = self.atoms.len();
                    self.atoms.push(Atom {
                        full: rest,
                        start: 0,
                        len: rest,
                    });
                    let position = self.order.iter().position(|other| *other == id)?;
                    self.order.insert(position + 1, new_id);
                    pending.push_front(new_id);
                    group.push(id);
                    remaining = 1;
                }
            }
            axes.push(group);
        }
        pending.is_empty().then_some(())?;
        self.axes = axes;
        Some(())
    }

    fn transpose(&mut self, perm: &[usize]) {
        self.axes = perm.iter().map(|axis| self.axes[*axis].clone()).collect();
    }

    fn slice(&mut self, starts: &[i64], ends: &[i64], axes: &[i64], steps: &[i64]) -> Option<()> {
        let rank = self.axes.len() as i64;
        for (((start, end), axis), step) in starts.iter().zip(ends).zip(axes).zip(steps) {
            let axis = if *axis < 0 { axis + rank } else { *axis };
            let axis = usize::try_from(axis)
                .ok()
                .filter(|axis| *axis < self.axes.len())?;
            let size = self.axis_len(axis) as i64;
            let clamp = |index: i64| (if index < 0 { index + size } else { index }).clamp(0, size);
            let (start, end) = (clamp(*start), clamp(*end));
            if *step != 1 || end <= start {
                return None;
            }
            if start == 0 && end == size {
                continue;
            }
            let [id] = self.axes[axis][..] else {
                return None;
            };
            let atom = &mut self.atoms[id];
            atom.start += start as usize;
            atom.len = (end - start) as usize;
        }
        Some(())
    }

    /// Whether the last source axis is one whole atom that is also the whole
    /// last axis of the result.
    fn keeps_last_axis(&self, source_shape: &[usize]) -> bool {
        let (Some(&last), Some(&size)) = (self.order.last(), source_shape.last()) else {
            return false;
        };
        let atom = &self.atoms[last];
        atom.full == size
            && atom.len == size
            && size > 1
            && self.axes.last().is_some_and(|axis| axis[..] == [last])
            && self.axes.len() >= 2
    }

    fn apply(&mut self, graph: &Graph, node: &crate::graph::Node) -> Option<()> {
        let output_shape = &graph.values[node.outputs[0].0].tensor.shape;
        match node.operation {
            Operation::Reshape | Operation::Squeeze | Operation::Unsqueeze => {
                self.reshape(output_shape)
            }
            Operation::Transpose => {
                let perm = ints(node, "perm")?
                    .iter()
                    .map(|axis| usize::try_from(*axis).ok())
                    .collect::<Option<Vec<_>>>()?;
                (perm.len() == self.axes.len()).then(|| self.transpose(&perm))
            }
            Operation::Slice => {
                let starts = ints(node, "starts")?;
                let ends = ints(node, "ends")?;
                let axes = ints(node, "axes").unwrap_or_else(|| (0..starts.len() as i64).collect());
                let steps = ints(node, "steps").unwrap_or_else(|| vec![1; starts.len()]);
                self.slice(&starts, &ends, &axes, &steps)
            }
            _ => None,
        }
    }
}

fn ints(node: &crate::graph::Node, name: &str) -> Option<Vec<i64>> {
    match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Some(values.clone()),
        _ => None,
    }
}

/// `Reshape` -> `Slice` -> `Reshape` -> `Transpose` -> `Reshape`, each step
/// present only when it changes something.
struct Canonical {
    pre_shape: Vec<usize>,
    /// `(axis in pre_shape, start, end)`.
    slices: Vec<(usize, usize, usize)>,
    sliced_shape: Vec<usize>,
    kept_shape: Vec<usize>,
    perm: Vec<usize>,
    result_shape: Vec<usize>,
}

impl Canonical {
    fn from_state(state: &ViewState) -> Option<Self> {
        let pre_shape = state.order.iter().map(|id| state.atoms[*id].full).collect();
        let slices = state
            .order
            .iter()
            .enumerate()
            .filter(|(_, id)| state.atoms[**id].len != state.atoms[**id].full)
            .map(|(axis, id)| {
                let atom = &state.atoms[*id];
                (axis, atom.start, atom.start + atom.len)
            })
            .collect();
        let sliced_shape = state.order.iter().map(|id| state.atoms[*id].len).collect();
        let kept = |ids: Vec<usize>| {
            ids.into_iter()
                .filter(|id| state.atoms[*id].len > 1)
                .collect::<Vec<_>>()
        };
        let source = kept(state.order.clone());
        let target = kept(state.axes.iter().flatten().copied().collect());
        if source.len() != target.len() {
            return None;
        }
        let perm = target
            .iter()
            .map(|id| source.iter().position(|other| other == id))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            pre_shape,
            slices,
            sliced_shape,
            kept_shape: source.iter().map(|id| state.atoms[*id].len).collect(),
            perm,
            result_shape: (0..state.axes.len())
                .map(|axis| state.axis_len(axis))
                .collect(),
        })
    }

    /// The same rearrangement of rows for a tensor whose last axis has `size`.
    fn with_last_dimension(&self, size: usize) -> Self {
        let mut canonical = Self {
            pre_shape: self.pre_shape.clone(),
            slices: self.slices.clone(),
            sliced_shape: self.sliced_shape.clone(),
            kept_shape: self.kept_shape.clone(),
            perm: self.perm.clone(),
            result_shape: self.result_shape.clone(),
        };
        for shape in [
            &mut canonical.pre_shape,
            &mut canonical.sliced_shape,
            &mut canonical.kept_shape,
            &mut canonical.result_shape,
        ] {
            *shape.last_mut().expect("rows-only chains have a last axis") = size;
        }
        canonical
    }

    fn transposes(&self) -> bool {
        self.perm
            .iter()
            .enumerate()
            .any(|(axis, value)| axis != *value)
    }

    fn cost(&self) -> usize {
        let elements = element_count(&self.kept_shape);
        let slice = if self.slices.is_empty() { 0 } else { elements };
        slice + if self.transposes() { elements } else { 0 }
    }

    fn node_count(&self, source_shape: &[usize]) -> usize {
        usize::from(self.pre_shape != source_shape)
            + usize::from(!self.slices.is_empty())
            + usize::from(self.kept_shape != self.sliced_shape)
            + usize::from(self.transposes())
            + usize::from(self.result_shape != self.final_shape())
    }

    /// The shape before the trailing reshape.
    fn final_shape(&self) -> Vec<usize> {
        self.perm
            .iter()
            .map(|axis| self.kept_shape[*axis])
            .collect()
    }
}

/// One consumer chain: its terminal value, source, and canonical form.
struct Plan {
    terminal: ValueId,
    source: ValueId,
    chain: Vec<NodeId>,
    canonical: Canonical,
    /// The chain only rearranges leading axes: the last axis stays the last
    /// axis, whole. Such a chain commutes with row-wise operations.
    rows_only: bool,
}

fn plan_terminal(graph: &Graph, terminal: ValueId) -> Option<Plan> {
    let mut chain = Vec::new();
    let mut value = terminal;
    while let Some(producer) = graph.values[value.0].producer {
        let node = &graph.nodes[producer.0];
        if !is_view_op(&node.operation) {
            break;
        }
        chain.push(producer);
        value = node.inputs[0];
    }
    chain.reverse();
    // A hop that does not factor into atoms becomes the new source.
    let (mut source, mut start) = (value, 0);
    let state = loop {
        let mut state = ViewState::new(&graph.values[source.0].tensor.shape)?;
        let failed = chain[start..]
            .iter()
            .position(|node| state.apply(graph, &graph.nodes[node.0]).is_none());
        match failed {
            None => break state,
            Some(offset) => {
                let node = &graph.nodes[chain[start + offset].0];
                source = node.outputs[0];
                start += offset + 1;
            }
        }
    };
    let canonical = Canonical::from_state(&state)?;
    let rows_only = state.keeps_last_axis(&graph.values[source.0].tensor.shape);
    (canonical.result_shape == graph.values[terminal.0].tensor.shape).then_some(Plan {
        terminal,
        source,
        chain: chain[start..].to_vec(),
        canonical,
        rows_only,
    })
}

fn collapse_view_chains(graph: &mut Graph) -> usize {
    let mut users = vec![0usize; graph.values.len()];
    let mut view_users = vec![0usize; graph.values.len()];
    for node in &graph.nodes {
        for input in &node.inputs {
            users[input.0] += 1;
            if is_view_op(&node.operation) {
                view_users[input.0] += 1;
            }
        }
    }
    for output in &graph.outputs {
        users[output.0] += 1;
    }

    // Terminals: view results that something other than a view reads.
    let mut plans: BTreeMap<ValueId, Vec<Plan>> = BTreeMap::new();
    for node in &graph.nodes {
        let output = node.outputs[0];
        let is_live_view = is_view_op(&node.operation) && users[output.0] > view_users[output.0];
        if !is_live_view {
            continue;
        }
        if let Some(plan) = plan_terminal(graph, output) {
            plans.entry(plan.source).or_default().push(plan);
        }
    }

    let mut accepted = Vec::new();
    for (_, group) in plans {
        let old_nodes = group
            .iter()
            .flat_map(|plan| plan.chain.iter().copied())
            .collect::<BTreeSet<_>>();
        let old_cost = old_nodes
            .iter()
            .map(|node| copy_cost(graph, &graph.nodes[node.0]))
            .sum::<usize>();
        let new_cost = group
            .iter()
            .map(|plan| plan.canonical.cost())
            .sum::<usize>();
        let new_nodes = group
            .iter()
            .map(|plan| {
                plan.canonical
                    .node_count(&graph.values[plan.source.0].tensor.shape)
            })
            .sum::<usize>();
        if new_cost < old_cost || new_cost == old_cost && new_nodes < old_nodes.len() {
            accepted.extend(group);
        }
    }

    let rewritten = accepted.len();
    let mut replacements = BTreeMap::new();
    let mut shared_reshapes = BTreeMap::new();
    for plan in accepted {
        if let Some(value) = emit_canonical(graph, &plan, &mut shared_reshapes) {
            replacements.insert(plan.terminal, value);
        }
    }
    for node in &mut graph.nodes {
        for input in &mut node.inputs {
            if let Some(new) = replacements.get(input) {
                *input = *new;
            }
        }
    }
    for output in &mut graph.outputs {
        if let Some(new) = replacements.get(output) {
            *output = *new;
        }
    }
    rewritten.min(replacements.len())
}

/// `shared_reshapes` lets consumers of one source share its first reshape,
/// which would otherwise be copied once per consumer.
fn emit_canonical(
    graph: &mut Graph,
    plan: &Plan,
    shared_reshapes: &mut BTreeMap<(ValueId, Vec<usize>), ValueId>,
) -> Option<ValueId> {
    let base = value_label(graph, plan.terminal);
    emit_canonical_from(graph, plan.source, &plan.canonical, &base, shared_reshapes)
}

fn value_label(graph: &Graph, value: ValueId) -> String {
    graph.values[value.0]
        .name
        .clone()
        .unwrap_or_else(|| format!("value_{}", value.0))
}

fn emit_canonical_from(
    graph: &mut Graph,
    source: ValueId,
    canonical: &Canonical,
    base: &str,
    shared_reshapes: &mut BTreeMap<(ValueId, Vec<usize>), ValueId>,
) -> Option<ValueId> {
    let source_type = graph.values[source.0].tensor.clone();
    let mut current = source;
    let mut shape = source_type.shape.clone();
    let mut step = 0;

    let mut emit = |graph: &mut Graph,
                    operation: Operation,
                    attributes: BTreeMap<String, AttributeValue>,
                    output_shape: Vec<usize>,
                    current: &mut ValueId,
                    shape: &mut Vec<usize>|
     -> Option<()> {
        let mut tensor = source_type.clone();
        tensor.shape = output_shape.clone();
        step += 1;
        let name = format!("{base}_layout{step}");
        *current = graph
            .operation(name, operation, [*current], tensor, attributes)
            .ok()?;
        *shape = output_shape;
        Some(())
    };
    let reshape = |shape: &[usize]| {
        BTreeMap::from([(
            "shape".to_string(),
            AttributeValue::Ints(shape.iter().map(|dimension| *dimension as i64).collect()),
        )])
    };

    if canonical.pre_shape != shape {
        let key = (source, canonical.pre_shape.clone());
        if let Some(shared) = shared_reshapes.get(&key) {
            current = *shared;
            shape = canonical.pre_shape.clone();
        } else {
            emit(
                graph,
                Operation::Reshape,
                reshape(&canonical.pre_shape),
                canonical.pre_shape.clone(),
                &mut current,
                &mut shape,
            )?;
            shared_reshapes.insert(key, current);
        }
    }
    if !canonical.slices.is_empty() {
        let ints = |select: fn(&(usize, usize, usize)) -> usize| {
            AttributeValue::Ints(canonical.slices.iter().map(|s| select(s) as i64).collect())
        };
        let attributes = BTreeMap::from([
            ("axes".to_string(), ints(|s| s.0)),
            ("starts".to_string(), ints(|s| s.1)),
            ("ends".to_string(), ints(|s| s.2)),
            (
                "steps".to_string(),
                AttributeValue::Ints(vec![1; canonical.slices.len()]),
            ),
        ]);
        emit(
            graph,
            Operation::Slice,
            attributes,
            canonical.sliced_shape.clone(),
            &mut current,
            &mut shape,
        )?;
    }
    if canonical.kept_shape != shape {
        emit(
            graph,
            Operation::Reshape,
            reshape(&canonical.kept_shape),
            canonical.kept_shape.clone(),
            &mut current,
            &mut shape,
        )?;
    }
    if canonical.transposes() {
        let attributes = BTreeMap::from([(
            "perm".to_string(),
            AttributeValue::Ints(canonical.perm.iter().map(|axis| *axis as i64).collect()),
        )]);
        emit(
            graph,
            Operation::Transpose,
            attributes,
            canonical.final_shape(),
            &mut current,
            &mut shape,
        )?;
    }
    if canonical.result_shape != shape {
        emit(
            graph,
            Operation::Reshape,
            reshape(&canonical.result_shape),
            canonical.result_shape.clone(),
            &mut current,
            &mut shape,
        )?;
    }
    Some(current)
}

/// Whether `value` is a constant or only rearranged constants.
fn constant_like(graph: &Graph, mut value: ValueId) -> bool {
    while let Some(producer) = graph.values[value.0].producer {
        let node = &graph.nodes[producer.0];
        match node.operation {
            Operation::Constant => return true,
            Operation::Expand => value = node.inputs[0],
            ref operation if is_view_op(operation) => value = node.inputs[0],
            _ => return false,
        }
    }
    false
}

/// The input index of a row-wise operation: it maps each row (a vector along
/// the last axis) to a row of the output independently of all other rows,
/// and every other input is a constant that does not depend on the row.
fn row_wise_data_input(graph: &Graph, node: &crate::graph::Node) -> Option<usize> {
    let is_constant = |value: ValueId| constant_like(graph, value);
    let shape = |value: ValueId| &graph.values[value.0].tensor.shape;
    let output_shape = shape(node.outputs[0]);
    let last = *output_shape.last()?;
    // A constant that varies along the last axis at most.
    let per_column = |value: ValueId| {
        let elements = shape(value).iter().product::<usize>();
        is_constant(value) && shape(value).len() <= 1 && (elements == 1 || elements == last)
    };
    match node.operation {
        Operation::MatMul => {
            let (data, weights) = (node.inputs[0], node.inputs[1]);
            (shape(data).len() >= 2 && shape(weights).len() == 2 && is_constant(weights))
                .then_some(0)
        }
        Operation::Add | Operation::Mul => (0..2).find(|index| {
            let (data, other) = (node.inputs[*index], node.inputs[1 - *index]);
            !is_constant(data) && per_column(other) && shape(data) == output_shape
        }),
        Operation::Sub | Operation::Div => {
            let (data, other) = (node.inputs[0], node.inputs[1]);
            (!is_constant(data) && per_column(other) && shape(data) == output_shape).then_some(0)
        }
        Operation::ReLU
        | Operation::GELU
        | Operation::SiLU
        | Operation::Sigmoid
        | Operation::Tanh
        | Operation::Neg
        | Operation::Exp
        | Operation::Sqrt
        | Operation::Erf
        | Operation::Log
        | Operation::Abs
        | Operation::Sin
        | Operation::Cos
        | Operation::Clip => Some(0),
        Operation::LayerNorm | Operation::RMSNorm => {
            let normalized = matches!(
                node.attributes.get("normalized_shape"),
                Some(AttributeValue::Ints(dims)) if dims[..] == [last as i64]
            );
            (normalized && node.inputs[1..].iter().all(|input| is_constant(*input))).then_some(0)
        }
        _ => None,
    }
    .filter(|_| output_shape.len() >= 2)
}

/// Re-creates `node` on `data` with `rows` leading dimensions.
fn emit_row_op(
    graph: &mut Graph,
    node: NodeId,
    data: ValueId,
    rows: &[usize],
    step: usize,
) -> Option<ValueId> {
    let node = graph.nodes[node.0].clone();
    let index = row_wise_data_input(graph, &node)?;
    let mut inputs = node.inputs.clone();
    inputs[index] = data;
    let mut tensor = graph.values[node.outputs[0].0].tensor.clone();
    let last = *tensor.shape.last()?;
    tensor.shape = rows.iter().copied().chain([last]).collect();
    let name = format!("{}_moved{step}", value_label(graph, node.outputs[0]));
    graph
        .operation(name, node.operation, inputs, tensor, node.attributes)
        .ok()
}

/// A run of single-use row-wise operations around a layout change.
struct RowChain {
    nodes: Vec<NodeId>,
    /// The value the first operation reads.
    input: ValueId,
    /// The value the last operation produces.
    output: ValueId,
}

/// Moves layout chains across row-wise operations (`MatMul` with constant
/// weights, bias and scale, activations, normalization) toward a neighboring
/// layout chain, where `collapse_view_chains` merges the two. This removes
/// the transposes PyTorch's `[seq, batch, ...]` convention leaves between
/// attention and the surrounding layers.
fn move_across_row_ops(graph: &mut Graph) -> usize {
    let mut users = vec![0usize; graph.values.len()];
    let mut view_users = vec![0usize; graph.values.len()];
    let mut consumer = vec![None; graph.values.len()];
    for node in &graph.nodes {
        for input in &node.inputs {
            users[input.0] += 1;
            consumer[input.0] = Some(node.id);
            if is_view_op(&node.operation) {
                view_users[input.0] += 1;
            }
        }
    }
    for output in &graph.outputs {
        users[output.0] += 1;
    }

    let mut groups: BTreeMap<ValueId, Vec<Plan>> = BTreeMap::new();
    for node in &graph.nodes {
        let output = node.outputs[0];
        if is_view_op(&node.operation) && users[output.0] > view_users[output.0] {
            if let Some(plan) = plan_terminal(graph, output) {
                groups.entry(plan.source).or_default().push(plan);
            }
        }
    }
    let costly = |plans: &[Plan]| plans.iter().all(|plan| plan.canonical.cost() > 0);

    enum Move {
        /// The layout chain `plan` moves after `chain`.
        Sink(usize, RowChain),
        /// The layout chain `plan` moves before `chain`.
        Hoist(usize, RowChain),
    }
    let all_plans: Vec<&Plan> = groups.values().flatten().collect();
    let mut moves = Vec::new();
    for (index, plan) in all_plans.iter().enumerate() {
        if !plan.rows_only {
            continue;
        }
        // Sink: `plan` ends in a value read by one row-wise chain whose result
        // only feeds layout chains that do work of their own.
        let mut nodes = Vec::new();
        let mut value = plan.terminal;
        while users[value.0] == 1 && !graph.outputs.contains(&value) {
            let Some(next) = consumer[value.0] else { break };
            let next_node = &graph.nodes[next.0];
            let Some(data) = row_wise_data_input(graph, next_node) else {
                break;
            };
            if next_node.inputs[data] != value {
                break;
            }
            nodes.push(next);
            value = next_node.outputs[0];
        }
        if !nodes.is_empty() {
            let all_view_users = users[value.0] > 0 && users[value.0] == view_users[value.0];
            if all_view_users && groups.get(&value).is_some_and(|plans| costly(plans)) {
                moves.push(Move::Sink(
                    index,
                    RowChain {
                        nodes,
                        input: plan.terminal,
                        output: value,
                    },
                ));
                continue;
            }
        }

        // Hoist: `plan` reads a row-wise chain whose own input is the result
        // of a layout chain that does work.
        if groups.get(&plan.source).map(Vec::len) != Some(1)
            || users[plan.source.0] != view_users[plan.source.0]
        {
            continue;
        }
        let mut nodes = Vec::new();
        let mut value = plan.source;
        let mut first_input = None;
        while let Some(producer) = graph.values[value.0].producer {
            let node = &graph.nodes[producer.0];
            let Some(data) = row_wise_data_input(graph, node) else {
                break;
            };
            if value != plan.source && users[value.0] != 1 {
                break;
            }
            nodes.push(producer);
            first_input = Some(node.inputs[data]);
            value = node.inputs[data];
            if users[value.0] != 1 {
                break;
            }
        }
        nodes.reverse();
        let Some(input) = first_input else { continue };
        let fed_by_layout = graph.values[input.0]
            .producer
            .is_some_and(|producer| is_view_op(&graph.nodes[producer.0].operation));
        let input_costs =
            plan_terminal(graph, input).is_some_and(|input_plan| input_plan.canonical.cost() > 0);
        if fed_by_layout && input_costs {
            moves.push(Move::Hoist(
                index,
                RowChain {
                    nodes,
                    input,
                    output: plan.source,
                },
            ));
        }
    }

    let mut touched = BTreeSet::new();
    let mut replacements = BTreeMap::new();
    let mut applied = 0;
    let mut shared = BTreeMap::new();
    for movement in moves {
        let (index, chain, sink) = match movement {
            Move::Sink(index, chain) => (index, chain, true),
            Move::Hoist(index, chain) => (index, chain, false),
        };
        let plan = all_plans[index];
        let mut claimed = vec![plan.terminal, plan.source, chain.input, chain.output];
        claimed.extend(
            chain
                .nodes
                .iter()
                .map(|node| graph.nodes[node.0].outputs[0]),
        );
        if claimed.iter().any(|value| touched.contains(value)) {
            continue;
        }
        let base = value_label(graph, chain.output);
        let result = if sink {
            let source_shape = graph.values[plan.source.0].tensor.shape.clone();
            let rows = source_shape[..source_shape.len() - 1].to_vec();
            let mut current = plan.source;
            for (step, node) in chain.nodes.iter().enumerate() {
                let Some(next) = emit_row_op(graph, *node, current, &rows, step) else {
                    continue;
                };
                current = next;
            }
            let last = *graph.values[chain.output.0].tensor.shape.last().unwrap();
            let canonical = plan.canonical.with_last_dimension(last);
            emit_canonical_from(graph, current, &canonical, &base, &mut shared)
        } else {
            let last = *graph.values[chain.input.0].tensor.shape.last().unwrap();
            let canonical = plan.canonical.with_last_dimension(last);
            let Some(mut current) =
                emit_canonical_from(graph, chain.input, &canonical, &base, &mut shared)
            else {
                continue;
            };
            let shape = graph.values[current.0].tensor.shape.clone();
            let rows = shape[..shape.len() - 1].to_vec();
            for (step, node) in chain.nodes.iter().enumerate() {
                let Some(next) = emit_row_op(graph, *node, current, &rows, step) else {
                    continue;
                };
                current = next;
            }
            Some(current)
        };
        let Some(result) = result else { continue };
        let replaced = if sink { chain.output } else { plan.terminal };
        replacements.insert(replaced, result);
        touched.extend(claimed);
        applied += 1;
    }
    for node in &mut graph.nodes {
        for input in &mut node.inputs {
            if let Some(new) = replacements.get(input) {
                *input = *new;
            }
        }
    }
    for output in &mut graph.outputs {
        if let Some(new) = replacements.get(output) {
            *output = *new;
        }
    }
    applied
}
