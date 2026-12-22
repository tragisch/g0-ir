use super::evaluation::round_to;
use super::plan::validate_reference_profile;
use super::state::DelayLine;
use super::*;

impl ReferenceExecutor {
    /// Constructs an executor for graphs with inline constants.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError`] if validation fails or the reference
    /// execution profile cannot run the graph. External weights require
    /// [`Self::new_with_resolver`].
    pub fn new(graph: Graph) -> Result<Self, ExecutorError> {
        let order = crate::validation::validate_graph_and_order(&graph)?;
        validate_reference_profile(&graph, false)?;
        Ok(Self::from_validated_graph(graph, order, None))
    }

    /// Constructs an executor that may resolve external FP32 constants.
    ///
    /// The resolver is owned through an [`Arc`] so the same resolver can be
    /// shared by multiple executors without coupling the executor to a file
    /// system implementation.
    pub fn new_with_resolver<R>(graph: Graph, resolver: R) -> Result<Self, ExecutorError>
    where
        R: WeightResolver + 'static,
    {
        Self::new_with_shared_resolver(graph, Arc::new(resolver))
    }

    /// Constructs an executor from an already shared weight resolver.
    pub fn new_with_shared_resolver(
        graph: Graph,
        resolver: Arc<dyn WeightResolver>,
    ) -> Result<Self, ExecutorError> {
        let order = crate::validation::validate_graph_and_order(&graph)?;
        validate_reference_profile(&graph, true)?;
        Ok(Self::from_validated_graph(graph, order, Some(resolver)))
    }

    // links: DES-EXE-002
    // satisfies: REQ-EXE-005
    // satisfies: REQ-EXE-008
    // links: DES-DYN-001
    // satisfies: REQ-DYN-002
    fn from_validated_graph(
        graph: Graph,
        topological_order: Vec<NodeId>,
        resolver: Option<Arc<dyn WeightResolver>>,
    ) -> Self {
        let lifetimes =
            crate::backends::memory::lifetimes(&graph, topological_order.iter().copied());
        Self {
            lifetimes,
            graph,
            topological_order,
            resolver,
        }
    }

    /// Runtime models have already validated the concrete graph and retain
    /// a topology and value-lifetime schedule independent of its dimensions.
    pub(super) fn from_runtime_graph(
        graph: Graph,
        order: &[NodeId],
        lifetimes: &[crate::TensorLifetime],
        resolver: Option<Arc<dyn WeightResolver>>,
    ) -> Result<Self, ExecutorError> {
        validate_reference_profile(&graph, resolver.is_some())?;
        Ok(Self {
            graph,
            topological_order: order.to_vec(),
            lifetimes: lifetimes.to_vec(),
            resolver,
        })
    }

    /// Returns the validated graph owned by this executor.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns the cached topological node order used for every execution.
    pub fn topological_order(&self) -> &[NodeId] {
        &self.topological_order
    }

    /// Returns the shape of the first graph output.
    pub fn output_shape(&self) -> &[usize] {
        &self.graph.values[self.graph.outputs[0].0].tensor.shape
    }

    /// Returns the shapes of all graph outputs in order.
    // links: DES-EXE-002
    // satisfies: REQ-EXE-004
    pub fn output_shapes(&self) -> Vec<&[usize]> {
        self.graph
            .outputs
            .iter()
            .map(|output| self.graph.values[output.0].tensor.shape.as_slice())
            .collect()
    }

    /// Executes the graph with `f32` inputs matched by their G0-IR names.
    ///
    /// Convenience form of [`Self::execute_typed`]: integer and boolean
    /// inputs are converted from `f32` (integral values, zero or non-zero),
    /// and the single output is converted to `f32`.
    pub fn execute(&self, inputs: &[(&str, &[f32])]) -> Result<Vec<f32>, ExecutorError> {
        self.expect_single_output()?;
        self.execute_outputs(inputs)
            .map(|mut outputs| outputs.pop().expect("single output checked"))
    }

    /// Executes a graph with one or more outputs and `f32` inputs matched by their G0-IR names.
    // links: DES-EXE-001
    // satisfies: REQ-EXE-001
    pub fn execute_outputs(
        &self,
        inputs: &[(&str, &[f32])],
    ) -> Result<Vec<Vec<f32>>, ExecutorError> {
        self.expect_input_count(inputs.len())?;
        let mut typed = Vec::with_capacity(inputs.len());
        for (name, data) in inputs {
            let value_id = self.input_by_name(name)?;
            typed.push((value_id, self.convert_f32_input(value_id, data)?));
        }
        self.execute_bound(typed)
            .map(|outputs| outputs.into_iter().map(|output| output.to_f32()).collect())
    }

    /// Executes the graph with `f32` inputs in the order of `graph.inputs`.
    ///
    /// Converts like [`Self::execute`].
    ///
    /// # Errors
    ///
    /// Fails if the graph has multiple outputs, the input count or buffer
    /// sizes do not match, or an operation fails during execution.
    pub fn execute_positional(&self, inputs: &[&[f32]]) -> Result<Vec<f32>, ExecutorError> {
        self.expect_single_output()?;
        self.execute_outputs_positional(inputs)
            .map(|mut outputs| outputs.pop().expect("single output checked"))
    }

    /// Executes a graph with one or more outputs and `f32` inputs in the order of `graph.inputs`.
    // links: DES-EXE-001
    // satisfies: REQ-EXE-001
    pub fn execute_outputs_positional(
        &self,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>, ExecutorError> {
        self.expect_input_count(inputs.len())?;
        let typed = self
            .graph
            .inputs
            .iter()
            .zip(inputs)
            .map(|(value_id, data)| Ok((*value_id, self.convert_f32_input(*value_id, data)?)))
            .collect::<Result<Vec<_>, ExecutorError>>()?;
        self.execute_bound(typed)
            .map(|outputs| outputs.into_iter().map(|output| output.to_f32()).collect())
    }

    /// Executes the graph with typed inputs matched by their G0-IR names.
    ///
    /// `float32` inputs take [`TensorValue::F32`], `int32`/`int64` inputs take
    /// [`TensorValue::I64`], and `bool` inputs take [`TensorValue::Bool`].
    pub fn execute_typed(
        &self,
        inputs: &[(&str, TensorValue)],
    ) -> Result<TensorValue, ExecutorError> {
        self.expect_single_output()?;
        self.execute_typed_outputs(inputs)
            .map(|mut outputs| outputs.pop().expect("single output checked"))
    }

    /// Executes a graph with one or more outputs and typed inputs matched by their G0-IR names.
    pub fn execute_typed_outputs(
        &self,
        inputs: &[(&str, TensorValue)],
    ) -> Result<Vec<TensorValue>, ExecutorError> {
        self.expect_input_count(inputs.len())?;
        let mut typed = Vec::with_capacity(inputs.len());
        for (name, data) in inputs {
            typed.push((self.input_by_name(name)?, data.clone()));
        }
        self.execute_bound(typed)
    }

    /// Executes the graph with typed inputs in the order of `graph.inputs`.
    pub fn execute_typed_positional(
        &self,
        inputs: &[TensorValue],
    ) -> Result<TensorValue, ExecutorError> {
        self.expect_single_output()?;
        self.execute_typed_outputs_positional(inputs)
            .map(|mut outputs| outputs.pop().expect("single output checked"))
    }

    /// Executes a graph with one or more outputs and typed inputs in the order of `graph.inputs`.
    pub fn execute_typed_outputs_positional(
        &self,
        inputs: &[TensorValue],
    ) -> Result<Vec<TensorValue>, ExecutorError> {
        self.expect_input_count(inputs.len())?;
        let typed = self
            .graph
            .inputs
            .iter()
            .copied()
            .zip(inputs.iter().cloned())
            .collect::<Vec<_>>();
        self.execute_bound(typed)
    }

    /// Returns the initial recurrent state of the graph: `depth` zero tensors
    /// per [`crate::graph::StatePair`] (`0.0`, `0` or `false`).
    // links: DES-STA-002
    // satisfies: REQ-STA-002
    // satisfies: REQ-STA-007
    pub fn initial_state(&self) -> Result<ExecutorState, ExecutorError> {
        let values = self
            .graph
            .state
            .iter()
            .map(|pair| {
                let value_id = self.graph.inputs[pair.input];
                let tensor = &self.graph.values[value_id.0].tensor;
                let count = element_count(&tensor.shape);
                match tensor.dtype {
                    DType::Float32 | DType::Float16 | DType::BFloat16 => {
                        Ok(TensorValue::F32(vec![0.0; count]))
                    }
                    DType::Float64 => Ok(TensorValue::F64(vec![0.0; count])),
                    DType::Int32 | DType::Int64 => Ok(TensorValue::I64(vec![0; count])),
                    DType::Bool => Ok(TensorValue::Bool(vec![false; count])),
                    ref dtype => Err(ExecutorError::UnsupportedDType {
                        value: value_id,
                        dtype: dtype.clone(),
                    }),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let delays = self
            .graph
            .state
            .iter()
            .zip(&values)
            .map(|(pair, zero)| DelayLine {
                slots: vec![zero.clone(); pair.depth.saturating_sub(1)],
                next: 0,
            })
            .collect();
        Ok(ExecutorState { values, delays })
    }

    /// Runs one step of a stateful graph.
    ///
    /// `inputs` are the graph inputs that are not state inputs, in the order
    /// of `graph.inputs`; `state` supplies the state inputs and receives the
    /// state outputs. A pair of depth `k` reads the output of `k` steps ago
    /// (see [`crate::graph::StatePair`]). Returns the outputs that are not
    /// state outputs, in the order of `graph.outputs`. On error, `state` is
    /// left unchanged. For a graph without state this is
    /// [`Self::execute_typed_outputs_positional`].
    // links: DES-STA-002
    // satisfies: REQ-STA-002
    // satisfies: REQ-STA-005
    // satisfies: REQ-STA-007
    // satisfies: REQ-STA-008
    pub fn execute_step(
        &self,
        state: &mut ExecutorState,
        inputs: &[TensorValue],
    ) -> Result<Vec<TensorValue>, ExecutorError> {
        let pairs = &self.graph.state;
        let fits = state.values.len() == pairs.len()
            && state.delays.len() == pairs.len()
            && pairs
                .iter()
                .zip(&state.delays)
                .all(|(pair, line)| line.slots.len() + 1 == pair.depth);
        if !fits {
            return Err(ExecutorError::StateMismatch {
                expected: pairs.iter().map(|pair| pair.depth).sum(),
                actual: state.values.len()
                    + state
                        .delays
                        .iter()
                        .map(|line| line.slots.len())
                        .sum::<usize>(),
            });
        }
        let expected = self.graph.inputs.len() - pairs.len();
        if inputs.len() != expected {
            return Err(ExecutorError::InputCountMismatch {
                expected,
                actual: inputs.len(),
            });
        }
        let mut step_inputs = inputs.iter();
        let bindings = self
            .graph
            .inputs
            .iter()
            .enumerate()
            .map(|(position, value_id)| {
                let data = match pairs.iter().position(|pair| pair.input == position) {
                    Some(pair) => state.values[pair].clone(),
                    None => step_inputs.next().expect("counted above").clone(),
                };
                (*value_id, data)
            })
            .collect();
        let outputs = self.execute_bound(bindings)?;
        let mut results = Vec::with_capacity(outputs.len() - pairs.len());
        for (position, output) in outputs.into_iter().enumerate() {
            match pairs.iter().position(|pair| pair.output == position) {
                Some(pair) => state.values[pair] = state.delays[pair].push(output),
                None => results.push(output),
            }
        }
        Ok(results)
    }

    // links: DES-EXE-002
    // satisfies: REQ-EXE-004
    fn expect_single_output(&self) -> Result<(), ExecutorError> {
        if self.graph.outputs.len() != 1 {
            return Err(ExecutorError::RequiresSingleOutput);
        }
        Ok(())
    }

    pub(super) fn expect_input_count(&self, actual: usize) -> Result<(), ExecutorError> {
        if actual != self.graph.inputs.len() {
            return Err(ExecutorError::InputCountMismatch {
                expected: self.graph.inputs.len(),
                actual,
            });
        }
        Ok(())
    }

    // links: DES-EXE-001
    // satisfies: REQ-EXE-001
    // satisfies: REQ-EXE-003
    fn input_by_name(&self, name: &str) -> Result<ValueId, ExecutorError> {
        self.graph
            .inputs
            .iter()
            .copied()
            .find(|value_id| self.graph.values[value_id.0].name.as_deref() == Some(name))
            .ok_or_else(|| ExecutorError::UnknownInput {
                name: name.to_string(),
            })
    }

    // links: DES-EXE-001
    // satisfies: REQ-EXE-002
    // satisfies: REQ-EXE-003
    fn convert_f32_input(
        &self,
        value_id: ValueId,
        data: &[f32],
    ) -> Result<TensorValue, ExecutorError> {
        let dtype = &self.graph.values[value_id.0].tensor.dtype;
        match dtype {
            DType::Int32 | DType::Int64 => data
                .iter()
                .map(|value| (value.is_finite() && value.fract() == 0.0).then_some(*value as i64))
                .collect::<Option<Vec<_>>>()
                .map(TensorValue::I64)
                .ok_or_else(|| ExecutorError::InputDTypeMismatch {
                    value: value_id,
                    expected: dtype.clone(),
                }),
            DType::Bool => Ok(TensorValue::Bool(
                data.iter().map(|value| *value != 0.0).collect(),
            )),
            DType::Float64 => Ok(TensorValue::F64(
                data.iter().map(|value| f64::from(*value)).collect(),
            )),
            _ => Ok(TensorValue::F32(round_to(dtype, data.to_vec()))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RuntimeGraph, TensorType};

    // verifies: REQ-DYN-002
    // libtest-module: runtime::executor::tests
    #[test]
    fn static_invocations_reuse_schedule_without_dynamic_shape_events() {
        let mut graph = Graph::new("accumulator");
        let x = graph
            .input("x", TensorType::new(DType::Float32, [2]))
            .unwrap();
        let h = graph
            .input("h", TensorType::new(DType::Float32, [2]))
            .unwrap();
        let next = graph.add("next", x, h).unwrap();
        graph.set_output(next).unwrap();
        graph.add_state(h, next).unwrap();

        // Positive control: runtime specialization records both events.
        let wire = format!(
            r#"{{"runtime_version":1,"dimensions":{{}},"graph":{}}}"#,
            crate::serialization::json::to_json(&graph)
        );
        let runtime = RuntimeGraph::from_json(&wire).unwrap();
        runtime.specialize(&[vec![2], vec![2]]).unwrap();
        assert_eq!(super::super::dynamic::take_shape_events(), (1, 1));

        // A separate prepared Scan really dispatches a region.
        let mut cell = Graph::new("scan_probe");
        let h = cell
            .input("h", TensorType::new(DType::Float32, [2]))
            .unwrap();
        let x = cell
            .input("x", TensorType::new(DType::Float32, [2]))
            .unwrap();
        let next = cell.add("next", h, x).unwrap();
        let sample = cell.relu("sample", next).unwrap();
        cell.set_output(next).unwrap();
        cell.set_output(sample).unwrap();
        let model = crate::ScanModel::new(
            cell,
            ["h0".into(), "x".into()],
            ["h1".into(), "y".into()],
            crate::RuntimeDimension::Unknown,
        )
        .unwrap();
        let scan = crate::ScanSession::new(model).unwrap();
        scan.execute(
            &[
                crate::RuntimeTensor {
                    dtype: DType::Float32,
                    shape: vec![2],
                    value: TensorValue::F32(vec![0., 0.]),
                },
                crate::RuntimeTensor {
                    dtype: DType::Float32,
                    shape: vec![1, 2],
                    value: TensorValue::F32(vec![1., 2.]),
                },
            ],
            1,
        )
        .unwrap();
        assert_eq!(super::super::scan::take_region_dispatches(), 1);
        assert_eq!(super::super::dynamic::take_shape_events(), (0, 0));

        let executor = ReferenceExecutor::new(graph).unwrap();
        let order = executor.topological_order.as_ptr();
        let lifetimes = executor.lifetimes.as_ptr();
        let input = TensorValue::F32(vec![1.0, 2.0]);
        let mut state = executor.initial_state().unwrap();
        for _ in 0..5 {
            executor
                .execute_typed_outputs_positional(&[input.clone(), input.clone()])
                .unwrap();
            executor
                .execute_step(&mut state, std::slice::from_ref(&input))
                .unwrap();
            assert_eq!(executor.topological_order.as_ptr(), order);
            assert_eq!(executor.lifetimes.as_ptr(), lifetimes);
        }
        assert_eq!(super::super::dynamic::take_shape_events(), (0, 0));
        assert_eq!(super::super::scan::take_region_dispatches(), 0);
    }
}
