use super::*;

impl Graph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            opset_version: 1,
            values: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            metadata: BTreeMap::new(),
            state: Vec::new(),
        }
    }

    /// Declares that graph output `output` is the next value of graph input
    /// `input` (see [`StatePair`]) and returns the pair's index. Both values
    /// must already be a graph input and a graph output.
    pub fn add_state(&mut self, input: ValueId, output: ValueId) -> Result<usize, GraphError> {
        self.add_state_with_depth(input, output, 1)
    }

    /// Like [`Self::add_state`], with input `input` of step `t` reading output
    /// `output` of step `t - depth` (zeros for the first `depth` steps).
    /// `depth` must be at least `1`.
    // links: DES-STA-001
    // satisfies: REQ-STA-001
    pub fn add_state_with_depth(
        &mut self,
        input: ValueId,
        output: ValueId,
        depth: usize,
    ) -> Result<usize, GraphError> {
        if depth == 0 {
            return Err(GraphError::Validation(ValidationError::InvalidState {
                pair: self.state.len(),
                reason: "depth must be at least 1".to_string(),
            }));
        }
        let input = self
            .inputs
            .iter()
            .position(|value| *value == input)
            .ok_or(GraphError::UnknownValue(input))?;
        let output = self
            .outputs
            .iter()
            .position(|value| *value == output)
            .ok_or(GraphError::UnknownValue(output))?;
        self.state
            .push(StatePair::new(input, output).with_depth(depth));
        Ok(self.state.len() - 1)
    }

    /// Positions in `inputs` that are not state inputs, in order: the inputs
    /// a caller passes to one step.
    pub fn step_inputs(&self) -> Vec<usize> {
        (0..self.inputs.len())
            .filter(|index| !self.state.iter().any(|pair| pair.input == *index))
            .collect()
    }

    /// Positions in `outputs` that are not state outputs, in order: the
    /// outputs one step returns.
    pub fn step_outputs(&self) -> Vec<usize> {
        (0..self.outputs.len())
            .filter(|index| !self.state.iter().any(|pair| pair.output == *index))
            .collect()
    }

    // links: DES-GRA-001
    // satisfies: REQ-GRA-002
    // links: DES-OPS-001
    // satisfies: REQ-OPS-001
    pub fn input(
        &mut self,
        name: impl Into<String>,
        tensor: TensorType,
    ) -> Result<ValueId, GraphError> {
        let name = name.into();
        let value = self.operation(
            &name,
            Operation::Input,
            [],
            tensor.named(&name),
            BTreeMap::new(),
        )?;
        self.inputs.push(value);
        Ok(value)
    }

    // links: DES-OPS-001
    // satisfies: REQ-OPS-002
    pub fn constant(
        &mut self,
        name: impl Into<String>,
        tensor: TensorType,
    ) -> Result<ValueId, GraphError> {
        let name = name.into();
        self.operation(
            &name,
            Operation::Constant,
            [],
            tensor.named(&name),
            BTreeMap::new(),
        )
    }

    // links: DES-TYP-001
    // satisfies: REQ-TYP-003
    pub fn constant_f32(
        &mut self,
        name: impl Into<String>,
        tensor: TensorType,
        data: impl Into<Vec<f32>>,
    ) -> Result<ValueId, GraphError> {
        let data = data.into();
        let expected = checked_element_count(&tensor.shape).ok_or_else(|| {
            GraphError::InvalidOperationShape {
                operation: Operation::Constant,
                reason: "tensor element count overflow".into(),
            }
        })?;
        if data.len() != expected {
            return Err(GraphError::InvalidConstantData {
                expected,
                actual: data.len(),
            });
        }

        let value = self.constant(name, tensor)?;
        self.values[value.0].data = Some(TensorData::Float32(data));
        Ok(value)
    }

    /// Adds a `float64` constant with inline data.
    pub fn constant_f64(
        &mut self,
        name: impl Into<String>,
        tensor: TensorType,
        data: impl Into<Vec<f64>>,
    ) -> Result<ValueId, GraphError> {
        let data = data.into();
        let expected = checked_element_count(&tensor.shape).ok_or_else(|| {
            GraphError::InvalidOperationShape {
                operation: Operation::Constant,
                reason: "tensor element count overflow".into(),
            }
        })?;
        if data.len() != expected {
            return Err(GraphError::InvalidConstantData {
                expected,
                actual: data.len(),
            });
        }
        let value = self.constant(name, tensor)?;
        self.values[value.0].data = Some(TensorData::Float64(data));
        Ok(value)
    }

    /// Adds an `int64` or `int32` constant with inline integer data.
    pub fn constant_i64(
        &mut self,
        name: impl Into<String>,
        tensor: TensorType,
        data: impl Into<Vec<i64>>,
    ) -> Result<ValueId, GraphError> {
        let data = data.into();
        let expected = checked_element_count(&tensor.shape).ok_or_else(|| {
            GraphError::InvalidOperationShape {
                operation: Operation::Constant,
                reason: "tensor element count overflow".into(),
            }
        })?;
        if data.len() != expected {
            return Err(GraphError::InvalidConstantData {
                expected,
                actual: data.len(),
            });
        }
        let value = self.constant(name, tensor)?;
        self.values[value.0].data = Some(TensorData::Int64(data));
        Ok(value)
    }

    /// Adds a `bool` constant with inline data.
    pub fn constant_bool(
        &mut self,
        name: impl Into<String>,
        tensor: TensorType,
        data: impl Into<Vec<bool>>,
    ) -> Result<ValueId, GraphError> {
        let data = data.into();
        let expected = checked_element_count(&tensor.shape).ok_or_else(|| {
            GraphError::InvalidOperationShape {
                operation: Operation::Constant,
                reason: "tensor element count overflow".into(),
            }
        })?;
        if data.len() != expected {
            return Err(GraphError::InvalidConstantData {
                expected,
                actual: data.len(),
            });
        }
        let value = self.constant(name, tensor)?;
        self.values[value.0].data = Some(TensorData::Bool(data));
        Ok(value)
    }

    pub fn constant_external(
        &mut self,
        name: impl Into<String>,
        tensor: TensorType,
        data: ExternalTensorData,
    ) -> Result<ValueId, GraphError> {
        let value = self.constant(name, tensor)?;
        self.values[value.0].data = Some(TensorData::External(data));
        Ok(value)
    }

    // links: DES-GRA-001
    // satisfies: REQ-GRA-001
    // satisfies: REQ-GRA-003
    pub fn operation(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        inputs: impl IntoIterator<Item = ValueId>,
        output: TensorType,
        attributes: BTreeMap<String, AttributeValue>,
    ) -> Result<ValueId, GraphError> {
        let inputs: Vec<ValueId> = inputs.into_iter().collect();
        for input in &inputs {
            self.tensor(*input)?;
        }

        self.opset_version = self.opset_version.max(operation.minimum_opset_version());
        let node_id = NodeId(self.nodes.len());
        let value_id = ValueId(self.values.len());
        let name = name.into();
        let mut output = output;
        output.name = Some(name.clone());
        self.values.push(Value {
            id: value_id,
            name: Some(name.clone()),
            tensor: output,
            producer: Some(node_id),
            data: None,
        });
        self.nodes.push(Node {
            id: node_id,
            name: Some(name),
            operation,
            inputs,
            outputs: vec![value_id],
            attributes,
            metadata: BTreeMap::new(),
        });
        Ok(value_id)
    }

    // links: DES-GRA-001
    // satisfies: REQ-GRA-002
    pub fn set_output(&mut self, value: ValueId) -> Result<(), GraphError> {
        self.tensor(value)?;
        if !self.outputs.contains(&value) {
            self.outputs.push(value);
        }
        Ok(())
    }

    pub fn tensor(&self, value: ValueId) -> Result<&TensorType, GraphError> {
        self.values
            .get(value.0)
            .map(|value| &value.tensor)
            .ok_or(GraphError::UnknownValue(value))
    }

    /// Check graph structure, tensor shapes and operation contracts.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError`] for inconsistent graph data. Use
    /// [`Self::validate_with_resolver`] to check external weight contents.
    pub fn validate(&self) -> Result<(), ValidationError> {
        validate_graph(self)
    }

    pub fn validate_with_resolver<R: WeightResolver>(
        &self,
        resolver: &R,
    ) -> Result<(), ValidationError> {
        crate::validation::validate_graph_with_resolver(self, resolver)
    }

    pub fn validate_executable_f32(&self) -> Result<(), ValidationError> {
        crate::validation::validate_executable_f32_graph(self)
    }
}
