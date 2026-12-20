use super::TensorValue;

/// The recurrent state of a stateful graph between steps, per
/// [`crate::graph::StatePair`] in the order of `graph.state`: the tensor the
/// next step reads as the pair's state input ([`Self::values`]), and for a
/// pair of depth `k > 1` the `k - 1` later outputs still waiting to be read
/// ([`Self::pending`]). Together they are the pair's last `k` outputs, a
/// delay line kept as a ring buffer. Create it with
/// [`super::ReferenceExecutor::initial_state`] and advance it with
/// [`super::ReferenceExecutor::execute_step`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutorState {
    pub(super) values: Vec<TensorValue>,
    pub(super) delays: Vec<DelayLine>,
}

/// The `depth - 1` outputs of one state pair that are not yet due, as a
/// ring buffer: `slots[next]` is the oldest and becomes due next.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DelayLine {
    pub(super) slots: Vec<TensorValue>,
    pub(super) next: usize,
}

impl DelayLine {
    /// Stores the newest output and returns the one that is now due: the
    /// output itself for depth 1.
    pub(super) fn push(&mut self, output: TensorValue) -> TensorValue {
        if self.slots.is_empty() {
            return output;
        }
        let due = std::mem::replace(&mut self.slots[self.next], output);
        self.next = (self.next + 1) % self.slots.len();
        due
    }
}

impl ExecutorState {
    /// The state tensors the next step reads, in the order of `graph.state`.
    pub fn values(&self) -> &[TensorValue] {
        &self.values
    }

    /// The outputs of state pair `pair` that later steps read, oldest
    /// first: `depth - 1` tensors (none for depth 1), or `None` if there is
    /// no such pair. The first one becomes [`Self::values`]`[pair]` after
    /// the next step.
    // links: DES-STA-002
    // satisfies: REQ-STA-007
    pub fn pending(&self, pair: usize) -> Option<Vec<&TensorValue>> {
        self.delays.get(pair).map(|line| {
            line.slots[line.next..]
                .iter()
                .chain(&line.slots[..line.next])
                .collect()
        })
    }

    /// Replaces the tensor of state pair `pair` and returns the old one, or
    /// `None` if there is no such pair. The new tensor is checked against the
    /// graph on the next step.
    // links: DES-STA-002
    // satisfies: REQ-STA-008
    pub fn set(&mut self, pair: usize, value: TensorValue) -> Option<TensorValue> {
        self.values
            .get_mut(pair)
            .map(|slot| std::mem::replace(slot, value))
    }
}
