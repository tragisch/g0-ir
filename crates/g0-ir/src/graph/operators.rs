use super::shape::{normalize_axes, normalize_axis, reduced_shape};
use super::*;

impl Graph {
    // links: DES-OPS-002
    // satisfies: REQ-OPS-003
    pub fn add(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.binary_elementwise(name, Operation::Add, left, right)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-011
    pub fn sub(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.binary_elementwise(name, Operation::Sub, left, right)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-012
    pub fn mul(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.binary_elementwise(name, Operation::Mul, left, right)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-013
    pub fn div(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.binary_elementwise(name, Operation::Div, left, right)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-014
    pub fn neg(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Neg, input)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-015
    pub fn exp(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Exp, input)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-016
    pub fn sqrt(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Sqrt, input)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-017
    pub fn gelu(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::GELU, input)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-018
    pub fn silu(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::SiLU, input)
    }

    fn binary_elementwise(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        let left_tensor = self.tensor(left)?.clone();
        let right_tensor = self.tensor(right)?.clone();
        let shape = broadcast_shape(&left_tensor.shape, &right_tensor.shape).ok_or_else(|| {
            GraphError::InvalidBroadcast {
                left: left_tensor.shape.clone(),
                right: right_tensor.shape.clone(),
            }
        })?;
        if left_tensor.dtype != right_tensor.dtype {
            return Err(GraphError::InvalidOperationShape {
                operation,
                reason: "binary inputs must have the same dtype".to_string(),
            });
        }

        let mut output = left_tensor;
        output.shape = shape;
        self.operation(name, operation, [left, right], output, BTreeMap::new())
    }

    fn unary_elementwise(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        input: ValueId,
    ) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        self.operation(name, operation, [input], output, BTreeMap::new())
    }

    // links: DES-OPS-003
    // satisfies: REQ-OPS-004
    // satisfies: REQ-OPS-058
    // links: DES-VAL-003
    // satisfies: REQ-VAL-007
    pub fn matmul(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        let left_tensor = self.tensor(left)?.clone();
        let right_tensor = self.tensor(right)?.clone();
        if left_tensor.shape.len() < 2
            || right_tensor.shape.len() < 2
            || left_tensor.shape[left_tensor.shape.len() - 1]
                != right_tensor.shape[right_tensor.shape.len() - 2]
            || broadcast_shape(
                &left_tensor.shape[..left_tensor.shape.len() - 2],
                &right_tensor.shape[..right_tensor.shape.len() - 2],
            )
            .is_none()
        {
            return Err(GraphError::InvalidMatMulShape {
                left: left_tensor.shape,
                right: right_tensor.shape,
            });
        }
        if left_tensor.dtype != right_tensor.dtype {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::MatMul,
                reason: "inputs must have the same dtype".to_string(),
            });
        }
        if left_tensor.shape.len() > 2 || right_tensor.shape.len() > 2 {
            self.opset_version = self.opset_version.max(2);
        }

        let left_rank = left_tensor.shape.len();
        let right_rank = right_tensor.shape.len();
        let mut output = left_tensor.clone();
        let mut shape = broadcast_shape(
            &left_tensor.shape[..left_rank - 2],
            &right_tensor.shape[..right_rank - 2],
        )
        .expect("checked batched MatMul broadcast");
        shape.extend([
            left_tensor.shape[left_rank - 2],
            right_tensor.shape[right_rank - 1],
        ]);
        output.shape = shape;
        self.operation(
            name,
            Operation::MatMul,
            [left, right],
            output,
            BTreeMap::new(),
        )
    }

    // links: DES-OPS-006
    // satisfies: REQ-OPS-019
    pub fn reduce_mean(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axes: impl Into<Vec<i64>>,
        keepdims: bool,
    ) -> Result<ValueId, GraphError> {
        self.reduce(name, Operation::ReduceMean, input, axes.into(), keepdims)
    }

    // links: DES-OPS-006
    // satisfies: REQ-OPS-020
    pub fn reduce_sum(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axes: impl Into<Vec<i64>>,
        keepdims: bool,
    ) -> Result<ValueId, GraphError> {
        self.reduce(name, Operation::ReduceSum, input, axes.into(), keepdims)
    }

    // links: DES-OPS-006
    // satisfies: REQ-OPS-021
    pub fn reduce_max(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axes: impl Into<Vec<i64>>,
        keepdims: bool,
    ) -> Result<ValueId, GraphError> {
        self.reduce(name, Operation::ReduceMax, input, axes.into(), keepdims)
    }

    fn reduce(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        input: ValueId,
        axes: Vec<i64>,
        keepdims: bool,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let normalized_axes = normalize_axes(&axes, input_tensor.shape.len()).ok_or_else(|| {
            GraphError::InvalidAttribute {
                operation: operation.clone(),
                name: "axes".to_string(),
            }
        })?;
        let shape = reduced_shape(&input_tensor.shape, &normalized_axes, keepdims);
        let attributes = BTreeMap::from([
            ("axes".to_string(), AttributeValue::Ints(axes)),
            ("keepdims".to_string(), AttributeValue::Bool(keepdims)),
        ]);
        let mut output = input_tensor;
        output.shape = shape;
        self.operation(name, operation, [input], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-022
    pub fn concat(
        &mut self,
        name: impl Into<String>,
        inputs: impl Into<Vec<ValueId>>,
        axis: i64,
    ) -> Result<ValueId, GraphError> {
        let inputs = inputs.into();
        let first = *inputs.first().ok_or_else(|| GraphError::InvalidAttribute {
            operation: Operation::Concat,
            name: "inputs".to_string(),
        })?;
        let first_tensor = self.tensor(first)?.clone();
        let axis = normalize_axis(axis, first_tensor.shape.len()).ok_or_else(|| {
            GraphError::InvalidAttribute {
                operation: Operation::Concat,
                name: "axis".to_string(),
            }
        })?;
        let mut shape = first_tensor.shape.clone();
        for input in inputs.iter().skip(1) {
            let tensor = self.tensor(*input)?;
            if tensor.dtype != first_tensor.dtype
                || tensor.shape.len() != shape.len()
                || tensor
                    .shape
                    .iter()
                    .enumerate()
                    .any(|(index, dim)| index != axis && *dim != shape[index])
            {
                return Err(GraphError::InvalidOperationShape {
                    operation: Operation::Concat,
                    reason:
                        "inputs must have matching rank, dtype, and non-concatenated dimensions"
                            .to_string(),
                });
            }
            shape[axis] = shape[axis].checked_add(tensor.shape[axis]).ok_or_else(|| {
                GraphError::InvalidOperationShape {
                    operation: Operation::Concat,
                    reason: "concatenation dimension overflow".into(),
                }
            })?;
        }
        let mut attributes = BTreeMap::new();
        attributes.insert("axis".to_string(), AttributeValue::Int(axis as i64));
        let mut output = first_tensor;
        output.shape = shape;
        self.operation(name, Operation::Concat, inputs, output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-023
    pub fn gather(
        &mut self,
        name: impl Into<String>,
        data: ValueId,
        indices: ValueId,
        axis: i64,
    ) -> Result<ValueId, GraphError> {
        let data_tensor = self.tensor(data)?.clone();
        let indices_tensor = self.tensor(indices)?.clone();
        if !matches!(
            indices_tensor.dtype,
            crate::types::DType::Int32 | crate::types::DType::Int64
        ) {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::Gather,
                reason: "indices must use int32 or int64".to_string(),
            });
        }
        let axis = normalize_axis(axis, data_tensor.shape.len()).ok_or_else(|| {
            GraphError::InvalidAttribute {
                operation: Operation::Gather,
                name: "axis".to_string(),
            }
        })?;
        let mut shape = data_tensor.shape[..axis].to_vec();
        shape.extend(&indices_tensor.shape);
        shape.extend(&data_tensor.shape[axis + 1..]);
        let mut attributes = BTreeMap::new();
        attributes.insert("axis".to_string(), AttributeValue::Int(axis as i64));
        let mut output = data_tensor;
        output.shape = shape;
        self.operation(name, Operation::Gather, [data, indices], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-025
    pub fn expand(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        shape: impl Into<Vec<usize>>,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let shape = shape.into();
        if broadcast_shape(&input_tensor.shape, &shape) != Some(shape.clone()) {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::Expand,
                reason: "target shape must be a broadcast shape of the input".to_string(),
            });
        }
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "shape".to_string(),
            AttributeValue::Ints(shape.iter().map(|dim| *dim as i64).collect()),
        );
        let mut output = input_tensor;
        output.shape = shape;
        self.operation(name, Operation::Expand, [input], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-024
    pub fn slice(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        starts: impl Into<Vec<i64>>,
        ends: impl Into<Vec<i64>>,
        axes: Option<Vec<i64>>,
        steps: Option<Vec<i64>>,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let starts = starts.into();
        let ends = ends.into();
        let axes = axes.unwrap_or_else(|| (0..starts.len()).map(|axis| axis as i64).collect());
        let steps = steps.unwrap_or_else(|| vec![1; starts.len()]);
        if starts.is_empty()
            || starts.len() != ends.len()
            || starts.len() != axes.len()
            || starts.len() != steps.len()
        {
            return Err(GraphError::InvalidAttribute {
                operation: Operation::Slice,
                name: "starts/ends/axes/steps".to_string(),
            });
        }
        let mut shape = input_tensor.shape.clone();
        let mut normalized_axes = Vec::with_capacity(axes.len());
        for ((start, end), (axis, step)) in starts.iter().zip(&ends).zip(axes.iter().zip(&steps)) {
            let axis =
                normalize_axis(*axis, shape.len()).ok_or_else(|| GraphError::InvalidAttribute {
                    operation: Operation::Slice,
                    name: "axes".to_string(),
                })?;
            if *step == 0 || normalized_axes.contains(&axis) {
                return Err(GraphError::InvalidAttribute {
                    operation: Operation::Slice,
                    name: "steps/axes".to_string(),
                });
            }
            shape[axis] = slice_length(shape[axis], *start, *end, *step);
            normalized_axes.push(axis);
        }
        let mut attributes = BTreeMap::new();
        attributes.insert("starts".to_string(), AttributeValue::Ints(starts));
        attributes.insert("ends".to_string(), AttributeValue::Ints(ends));
        attributes.insert("axes".to_string(), AttributeValue::Ints(axes));
        attributes.insert("steps".to_string(), AttributeValue::Ints(steps));
        let mut output = input_tensor;
        output.shape = shape;
        self.operation(name, Operation::Slice, [input], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-026
    pub fn squeeze(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axes: impl Into<Vec<i64>>,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let axes = axes.into();
        let normalized_axes = normalize_axes(&axes, input_tensor.shape.len()).ok_or_else(|| {
            GraphError::InvalidAttribute {
                operation: Operation::Squeeze,
                name: "axes".to_string(),
            }
        })?;
        if normalized_axes
            .iter()
            .any(|axis| input_tensor.shape[*axis] != 1)
        {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::Squeeze,
                reason: "squeezed dimensions must have size one".to_string(),
            });
        }
        let shape = input_tensor
            .shape
            .iter()
            .enumerate()
            .filter_map(|(index, dim)| (!normalized_axes.contains(&index)).then_some(*dim))
            .collect();
        let mut attributes = BTreeMap::new();
        attributes.insert("axes".to_string(), AttributeValue::Ints(axes));
        let mut output = input_tensor;
        output.shape = shape;
        self.operation(name, Operation::Squeeze, [input], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-027
    pub fn unsqueeze(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axes: impl Into<Vec<i64>>,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let axes = axes.into();
        let output_rank = input_tensor.shape.len() + axes.len();
        let normalized_axes =
            normalize_axes(&axes, output_rank).ok_or_else(|| GraphError::InvalidAttribute {
                operation: Operation::Unsqueeze,
                name: "axes".to_string(),
            })?;
        let mut shape = Vec::with_capacity(output_rank);
        let mut input_index = 0;
        for output_index in 0..output_rank {
            if normalized_axes.contains(&output_index) {
                shape.push(1);
            } else {
                shape.push(input_tensor.shape[input_index]);
                input_index += 1;
            }
        }
        let mut attributes = BTreeMap::new();
        attributes.insert("axes".to_string(), AttributeValue::Ints(axes));
        let mut output = input_tensor;
        output.shape = shape;
        self.operation(name, Operation::Unsqueeze, [input], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-028
    pub fn pad(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        pads: impl Into<Vec<usize>>,
        value: f64,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let pads = pads.into();
        if pads.len() != input_tensor.shape.len() * 2
            || !value.is_finite()
            || pads.iter().any(|&pad| i64::try_from(pad).is_err())
        {
            return Err(GraphError::InvalidAttribute {
                operation: Operation::Pad,
                name: "pads/value".to_string(),
            });
        }
        let shape = input_tensor
            .shape
            .iter()
            .enumerate()
            .map(|(index, dim)| {
                dim.checked_add(pads[index])?
                    .checked_add(pads[index + input_tensor.shape.len()])
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| GraphError::InvalidOperationShape {
                operation: Operation::Pad,
                reason: "padded dimension overflow".into(),
            })?;
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "pads".to_string(),
            AttributeValue::Ints(pads.iter().map(|pad| *pad as i64).collect()),
        );
        attributes.insert(
            "mode".to_string(),
            AttributeValue::String("constant".to_string()),
        );
        attributes.insert("value".to_string(), AttributeValue::Float(value));
        let mut output = input_tensor;
        output.shape = shape;
        self.operation(name, Operation::Pad, [input], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-029
    pub fn where_select(
        &mut self,
        name: impl Into<String>,
        condition: ValueId,
        on_true: ValueId,
        on_false: ValueId,
    ) -> Result<ValueId, GraphError> {
        let condition_tensor = self.tensor(condition)?.clone();
        let true_tensor = self.tensor(on_true)?.clone();
        let false_tensor = self.tensor(on_false)?.clone();
        if condition_tensor.dtype != crate::types::DType::Bool
            || true_tensor.dtype != false_tensor.dtype
        {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::Where,
                reason: "condition must be bool and selected values must have the same dtype"
                    .to_string(),
            });
        }
        let shape = broadcast_shape(&condition_tensor.shape, &true_tensor.shape)
            .and_then(|shape| broadcast_shape(&shape, &false_tensor.shape))
            .ok_or_else(|| GraphError::InvalidOperationShape {
                operation: Operation::Where,
                reason: "condition and selected values must be broadcast-compatible".to_string(),
            })?;
        let mut output = true_tensor;
        output.shape = shape;
        self.operation(
            name,
            Operation::Where,
            [condition, on_true, on_false],
            output,
            BTreeMap::new(),
        )
    }

    // The operation contract exposes these operands and attributes individually.
    #[allow(clippy::too_many_arguments)]
    // links: DES-OPS-007
    // satisfies: REQ-OPS-030
    pub fn conv2d(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        weights: ValueId,
        bias: Option<ValueId>,
        strides: [usize; 2],
        pads: [usize; 4],
        dilations: [usize; 2],
        groups: usize,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let weights_tensor = self.tensor(weights)?.clone();
        if input_tensor.shape.len() != 4
            || weights_tensor.shape.len() != 4
            || strides.contains(&0)
            || dilations.contains(&0)
            || groups == 0
            || input_tensor.shape[1] % groups != 0
            || weights_tensor.shape[1] != input_tensor.shape[1] / groups
        {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::Conv2D,
                reason: "expected NCHW input, OIHW weights, valid strides/dilations, and groups"
                    .to_string(),
            });
        }
        if input_tensor.dtype != weights_tensor.dtype {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::Conv2D,
                reason: "input and weights must have the same dtype".to_string(),
            });
        }
        if let Some(bias) = bias {
            let bias_tensor = self.tensor(bias)?.clone();
            if bias_tensor.dtype != input_tensor.dtype
                || bias_tensor.shape != vec![weights_tensor.shape[0]]
            {
                return Err(GraphError::InvalidOperationShape {
                    operation: Operation::Conv2D,
                    reason: "bias must have shape [out_channels] and match the input dtype"
                        .to_string(),
                });
            }
        }
        let height = convolution_output_dim(
            input_tensor.shape[2],
            weights_tensor.shape[2],
            pads[0],
            pads[2],
            strides[0],
            dilations[0],
        )
        .ok_or_else(|| GraphError::InvalidOperationShape {
            operation: Operation::Conv2D,
            reason: "height produces no valid output dimension".to_string(),
        })?;
        let width = convolution_output_dim(
            input_tensor.shape[3],
            weights_tensor.shape[3],
            pads[1],
            pads[3],
            strides[1],
            dilations[1],
        )
        .ok_or_else(|| GraphError::InvalidOperationShape {
            operation: Operation::Conv2D,
            reason: "width produces no valid output dimension".to_string(),
        })?;
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "strides".to_string(),
            AttributeValue::Ints(strides.iter().map(|value| *value as i64).collect()),
        );
        attributes.insert(
            "pads".to_string(),
            AttributeValue::Ints(pads.iter().map(|value| *value as i64).collect()),
        );
        attributes.insert(
            "dilations".to_string(),
            AttributeValue::Ints(dilations.iter().map(|value| *value as i64).collect()),
        );
        attributes.insert("groups".to_string(), AttributeValue::Int(groups as i64));
        let mut output = input_tensor;
        output.shape = vec![output.shape[0], weights_tensor.shape[0], height, width];
        let mut inputs = vec![input, weights];
        if let Some(bias) = bias {
            inputs.push(bias);
        }
        self.operation(name, Operation::Conv2D, inputs, output, attributes)
    }

    // links: DES-OPS-007
    // satisfies: REQ-OPS-031
    pub fn max_pool2d(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    ) -> Result<ValueId, GraphError> {
        self.pool2d(name, Operation::MaxPool2D, input, kernel, strides, pads)
    }

    // links: DES-OPS-007
    // satisfies: REQ-OPS-032
    pub fn average_pool2d(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    ) -> Result<ValueId, GraphError> {
        self.pool2d(name, Operation::AveragePool2D, input, kernel, strides, pads)
    }

    fn pool2d(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        input: ValueId,
        kernel: [usize; 2],
        strides: [usize; 2],
        pads: [usize; 4],
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        if input_tensor.shape.len() != 4 || kernel.contains(&0) || strides.contains(&0) {
            return Err(GraphError::InvalidOperationShape {
                operation,
                reason: "expected NCHW input and non-zero kernel/strides".to_string(),
            });
        }
        let height = convolution_output_dim(
            input_tensor.shape[2],
            kernel[0],
            pads[0],
            pads[2],
            strides[0],
            1,
        )
        .ok_or_else(|| GraphError::InvalidOperationShape {
            operation: operation.clone(),
            reason: "height produces no valid output dimension".to_string(),
        })?;
        let width = convolution_output_dim(
            input_tensor.shape[3],
            kernel[1],
            pads[1],
            pads[3],
            strides[1],
            1,
        )
        .ok_or_else(|| GraphError::InvalidOperationShape {
            operation: operation.clone(),
            reason: "width produces no valid output dimension".to_string(),
        })?;
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "kernel".to_string(),
            AttributeValue::Ints(kernel.iter().map(|value| *value as i64).collect()),
        );
        attributes.insert(
            "strides".to_string(),
            AttributeValue::Ints(strides.iter().map(|value| *value as i64).collect()),
        );
        attributes.insert(
            "pads".to_string(),
            AttributeValue::Ints(pads.iter().map(|value| *value as i64).collect()),
        );
        let mut output = input_tensor;
        output.shape = vec![output.shape[0], output.shape[1], height, width];
        self.operation(name, operation, [input], output, attributes)
    }

    // The operation contract exposes these operands and attributes individually.
    #[allow(clippy::too_many_arguments)]
    // links: DES-OPS-008
    // satisfies: REQ-OPS-033
    pub fn batch_norm2d(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        scale: ValueId,
        bias: ValueId,
        mean: ValueId,
        variance: ValueId,
        epsilon: f64,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        if input_tensor.shape.len() != 4 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::BatchNorm2D,
                reason: "expected NCHW input and positive finite epsilon".to_string(),
            });
        }
        let parameter_shape = vec![input_tensor.shape[1]];
        for parameter in [scale, bias, mean, variance] {
            let tensor = self.tensor(parameter)?;
            if tensor.dtype != input_tensor.dtype || tensor.shape != parameter_shape {
                return Err(GraphError::InvalidOperationShape {
                    operation: Operation::BatchNorm2D,
                    reason: "parameters must have shape [channels] and match input dtype"
                        .to_string(),
                });
            }
        }
        let mut attributes = BTreeMap::new();
        attributes.insert("epsilon".to_string(), AttributeValue::Float(epsilon));
        self.operation(
            name,
            Operation::BatchNorm2D,
            [input, scale, bias, mean, variance],
            input_tensor,
            attributes,
        )
    }

    // links: DES-OPS-008
    // satisfies: REQ-OPS-034
    pub fn layer_norm(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        normalized_shape: impl Into<Vec<usize>>,
        epsilon: f64,
        scale: Option<ValueId>,
        bias: Option<ValueId>,
    ) -> Result<ValueId, GraphError> {
        self.norm(
            name,
            Operation::LayerNorm,
            input,
            normalized_shape.into(),
            epsilon,
            [scale, bias],
        )
    }

    // links: DES-OPS-008
    // satisfies: REQ-OPS-035
    pub fn rms_norm(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        normalized_shape: impl Into<Vec<usize>>,
        epsilon: f64,
        scale: Option<ValueId>,
    ) -> Result<ValueId, GraphError> {
        self.norm(
            name,
            Operation::RMSNorm,
            input,
            normalized_shape.into(),
            epsilon,
            [scale, None],
        )
    }

    fn norm(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        input: ValueId,
        normalized_shape: Vec<usize>,
        epsilon: f64,
        [scale, bias]: [Option<ValueId>; 2],
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        if normalized_shape.is_empty()
            || !epsilon.is_finite()
            || epsilon <= 0.0
            || input_tensor.shape.len() < normalized_shape.len()
            || input_tensor.shape[input_tensor.shape.len() - normalized_shape.len()..]
                != normalized_shape
        {
            return Err(GraphError::InvalidOperationShape {
                operation: operation.clone(),
                reason: "normalized_shape must match the input trailing dimensions".to_string(),
            });
        }
        if bias.is_some() && scale.is_none() {
            return Err(GraphError::InvalidOperationShape {
                operation: operation.clone(),
                reason: "bias requires scale".to_string(),
            });
        }
        for parameter in scale.iter().chain(bias.iter()).copied() {
            let tensor = self.tensor(parameter)?;
            if tensor.dtype != input_tensor.dtype || tensor.shape != normalized_shape {
                return Err(GraphError::InvalidOperationShape {
                    operation: operation.clone(),
                    reason: "scale and bias must match normalized_shape and input dtype"
                        .to_string(),
                });
            }
        }
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "normalized_shape".to_string(),
            AttributeValue::Ints(normalized_shape.iter().map(|dim| *dim as i64).collect()),
        );
        attributes.insert("epsilon".to_string(), AttributeValue::Float(epsilon));
        let mut inputs = vec![input];
        if let Some(scale) = scale {
            inputs.push(scale);
        }
        if let Some(bias) = bias {
            inputs.push(bias);
        }
        self.operation(name, operation, inputs, input_tensor, attributes)
    }

    /// Elementwise comparison (`Equal`, `Less`, `LessOrEqual`, `Greater`, or
    /// `GreaterOrEqual`) with broadcasting; the result is `bool`.
    // links: DES-OPS-009
    // satisfies: REQ-OPS-036
    // satisfies: REQ-OPS-037
    // satisfies: REQ-OPS-038
    // satisfies: REQ-OPS-039
    // satisfies: REQ-OPS-040
    pub fn compare(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        if !operation.is_comparison() {
            return Err(GraphError::InvalidOperationShape {
                operation,
                reason: "not a comparison operation".to_string(),
            });
        }
        self.boolean_binary(name, operation, left, right)
    }

    // links: DES-OPS-009
    // satisfies: REQ-OPS-042
    pub fn logical_and(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.boolean_binary(name, Operation::And, left, right)
    }

    // links: DES-OPS-009
    // satisfies: REQ-OPS-043
    pub fn logical_or(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.boolean_binary(name, Operation::Or, left, right)
    }

    // links: DES-OPS-009
    // satisfies: REQ-OPS-041
    pub fn logical_not(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
    ) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        if output.dtype != crate::types::DType::Bool {
            return Err(GraphError::InvalidOperationShape {
                operation: Operation::Not,
                reason: "input must be bool".to_string(),
            });
        }
        self.operation(name, Operation::Not, [input], output, BTreeMap::new())
    }

    fn boolean_binary(
        &mut self,
        name: impl Into<String>,
        operation: Operation,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        let left_tensor = self.tensor(left)?.clone();
        let right_tensor = self.tensor(right)?.clone();
        let shape = broadcast_shape(&left_tensor.shape, &right_tensor.shape).ok_or_else(|| {
            GraphError::InvalidBroadcast {
                left: left_tensor.shape.clone(),
                right: right_tensor.shape.clone(),
            }
        })?;
        let logical = matches!(operation, Operation::And | Operation::Or);
        if left_tensor.dtype != right_tensor.dtype
            || logical && left_tensor.dtype != crate::types::DType::Bool
        {
            return Err(GraphError::InvalidOperationShape {
                operation,
                reason: "inputs must share a dtype (bool for And/Or)".to_string(),
            });
        }
        let output = TensorType::new(crate::types::DType::Bool, shape);
        self.operation(name, operation, [left, right], output, BTreeMap::new())
    }

    /// Converts `input` to `dtype` elementwise.
    // links: DES-OPS-009
    // satisfies: REQ-OPS-044
    pub fn cast(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        dtype: crate::types::DType,
    ) -> Result<ValueId, GraphError> {
        let mut output = self.tensor(input)?.clone();
        output.dtype = dtype.clone();
        output.quantization = None;
        let attributes = BTreeMap::from([(
            "to".to_string(),
            AttributeValue::String(dtype.as_str().to_string()),
        )]);
        self.operation(name, Operation::Cast, [input], output, attributes)
    }

    /// A 1-D sequence `start, start + delta, ...` up to but excluding `limit`.
    // links: DES-OPS-009
    // satisfies: REQ-OPS-045
    pub fn range(
        &mut self,
        name: impl Into<String>,
        start: f64,
        limit: f64,
        delta: f64,
        dtype: crate::types::DType,
    ) -> Result<ValueId, GraphError> {
        if matches!(
            dtype,
            crate::types::DType::Int32 | crate::types::DType::Int64
        ) {
            let integer = |name: &str, value| {
                range_integer(&AttributeValue::Float(value)).ok_or_else(|| {
                    GraphError::InvalidAttribute {
                        operation: Operation::Range,
                        name: name.into(),
                    }
                })
            };
            return self.range_i64(
                name,
                integer("start", start)?,
                integer("limit", limit)?,
                integer("delta", delta)?,
                dtype,
            );
        }
        let length =
            range_length(start, limit, delta).ok_or_else(|| GraphError::InvalidOperationShape {
                operation: Operation::Range,
                reason: "invalid range length or delta".to_string(),
            })?;
        self.operation(
            name,
            Operation::Range,
            [],
            TensorType::new(dtype, vec![length]),
            BTreeMap::from([
                ("start".into(), AttributeValue::Float(start)),
                ("limit".into(), AttributeValue::Float(limit)),
                ("delta".into(), AttributeValue::Float(delta)),
            ]),
        )
    }

    /// Integer Range with exact attributes, including values beyond f64 precision.
    // links: DES-OPS-009
    // satisfies: REQ-OPS-045
    pub fn range_i64(
        &mut self,
        name: impl Into<String>,
        start: i64,
        limit: i64,
        delta: i64,
        dtype: crate::types::DType,
    ) -> Result<ValueId, GraphError> {
        if !matches!(
            dtype,
            crate::types::DType::Int32 | crate::types::DType::Int64
        ) {
            return Err(GraphError::InvalidAttribute {
                operation: Operation::Range,
                name: "dtype".into(),
            });
        }
        let length = range_length_i64(start, limit, delta).ok_or_else(|| {
            GraphError::InvalidOperationShape {
                operation: Operation::Range,
                reason: "invalid integer range length or delta".into(),
            }
        })?;
        self.operation(
            name,
            Operation::Range,
            [],
            TensorType::new(dtype, vec![length]),
            BTreeMap::from([
                ("start".into(), AttributeValue::Int(start)),
                ("limit".into(), AttributeValue::Int(limit)),
                ("delta".into(), AttributeValue::Int(delta)),
            ]),
        )
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-046
    pub fn erf(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Erf, input)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-047
    pub fn log(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Log, input)
    }

    /// Elementwise absolute value (Opset 5).
    // links: DES-OPS-002
    // satisfies: REQ-OPS-049
    pub fn abs(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Abs, input)
    }

    /// Elementwise sine in radians (Opset 5).
    // links: DES-OPS-002
    // satisfies: REQ-OPS-050
    pub fn sin(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Sin, input)
    }

    /// Elementwise cosine in radians (Opset 5).
    // links: DES-OPS-002
    // satisfies: REQ-OPS-051
    pub fn cos(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        self.unary_elementwise(name, Operation::Cos, input)
    }

    /// Elementwise `base ^ exponent` with broadcasting (Opset 5).
    // links: DES-OPS-002
    // satisfies: REQ-OPS-052
    pub fn pow(
        &mut self,
        name: impl Into<String>,
        base: ValueId,
        exponent: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.binary_elementwise(name, Operation::Pow, base, exponent)
    }

    /// Elementwise minimum with broadcasting; NaN propagates (Opset 5).
    // links: DES-OPS-002
    // satisfies: REQ-OPS-053
    pub fn min(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.binary_elementwise(name, Operation::Min, left, right)
    }

    /// Elementwise maximum with broadcasting; NaN propagates (Opset 5).
    // links: DES-OPS-002
    // satisfies: REQ-OPS-054
    pub fn max(
        &mut self,
        name: impl Into<String>,
        left: ValueId,
        right: ValueId,
    ) -> Result<ValueId, GraphError> {
        self.binary_elementwise(name, Operation::Max, left, right)
    }

    /// Clamps every element to `[min, max]`; a missing bound is unbounded
    /// (Opset 5). NaN inputs stay NaN.
    // links: DES-OPS-002
    // satisfies: REQ-OPS-055
    pub fn clip(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        min: Option<f64>,
        max: Option<f64>,
    ) -> Result<ValueId, GraphError> {
        let invalid = |name: &str| GraphError::InvalidAttribute {
            operation: Operation::Clip,
            name: name.to_string(),
        };
        if min.is_some_and(f64::is_nan) {
            return Err(invalid("min"));
        }
        if max.is_some_and(f64::is_nan) {
            return Err(invalid("max"));
        }
        if let (Some(low), Some(high)) = (min, max) {
            if low > high {
                return Err(invalid("min"));
            }
        }
        let mut attributes = BTreeMap::new();
        if let Some(low) = min {
            attributes.insert("min".to_string(), AttributeValue::Float(low));
        }
        if let Some(high) = max {
            attributes.insert("max".to_string(), AttributeValue::Float(high));
        }
        let output = self.tensor(input)?.clone();
        self.operation(name, Operation::Clip, [input], output, attributes)
    }

    /// Minimum over `axes` (Opset 5).
    // links: DES-OPS-006
    // satisfies: REQ-OPS-056
    pub fn reduce_min(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axes: impl Into<Vec<i64>>,
        keepdims: bool,
    ) -> Result<ValueId, GraphError> {
        self.reduce(name, Operation::ReduceMin, input, axes.into(), keepdims)
    }

    /// Index of the first maximum along `axis` as `int64` (Opset 5). NaN
    /// counts as larger than every number, as in PyTorch.
    // links: DES-OPS-006
    // satisfies: REQ-OPS-057
    pub fn argmax(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axis: i64,
        keepdims: bool,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let normalized = normalize_axis(axis, input_tensor.shape.len()).ok_or_else(|| {
            GraphError::InvalidAttribute {
                operation: Operation::ArgMax,
                name: "axis".to_string(),
            }
        })?;
        let shape = reduced_shape(&input_tensor.shape, &[normalized], keepdims);
        let attributes = BTreeMap::from([
            ("axis".to_string(), AttributeValue::Int(axis)),
            ("keepdims".to_string(), AttributeValue::Bool(keepdims)),
        ]);
        self.operation(
            name,
            Operation::ArgMax,
            [input],
            TensorType::new(crate::types::DType::Int64, shape),
            attributes,
        )
    }

    /// GELU with an explicit approximation: `"tanh"` (the default of
    /// [`Self::gelu`]) or `"none"` for the exact erf form.
    pub fn gelu_with_approximation(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        approximate: &str,
    ) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        let attributes = BTreeMap::from([(
            "approximate".to_string(),
            AttributeValue::String(approximate.to_string()),
        )]);
        self.operation(name, Operation::GELU, [input], output, attributes)
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-005
    pub fn relu(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        self.operation(name, Operation::ReLU, [input], output, BTreeMap::new())
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-006
    pub fn sigmoid(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
    ) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        self.operation(name, Operation::Sigmoid, [input], output, BTreeMap::new())
    }

    // links: DES-OPS-002
    // satisfies: REQ-OPS-007
    pub fn tanh(&mut self, name: impl Into<String>, input: ValueId) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        self.operation(name, Operation::Tanh, [input], output, BTreeMap::new())
    }

    // links: DES-OPS-004
    // satisfies: REQ-OPS-008
    pub fn softmax(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
    ) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        self.operation(name, Operation::Softmax, [input], output, BTreeMap::new())
    }

    pub fn softmax_with_axis(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axis: i64,
    ) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        self.operation(
            name,
            Operation::Softmax,
            [input],
            output,
            BTreeMap::from([("axis".to_string(), AttributeValue::Int(axis))]),
        )
    }

    /// Softmax along `axis` that yields zeros for every lane whose elements
    /// all equal `mask_value` (a fully masked attention row).
    // links: DES-OPS-004
    // satisfies: REQ-OPS-048
    pub fn masked_softmax(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        axis: i64,
        mask_value: f64,
    ) -> Result<ValueId, GraphError> {
        let output = self.tensor(input)?.clone();
        self.operation(
            name,
            Operation::MaskedSoftmax,
            [input],
            output,
            BTreeMap::from([
                ("axis".to_string(), AttributeValue::Int(axis)),
                ("mask_value".to_string(), AttributeValue::Float(mask_value)),
            ]),
        )
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-009
    // links: DES-VAL-003
    // satisfies: REQ-VAL-007
    pub fn reshape(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        shape: impl Into<Vec<usize>>,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let shape = shape.into();
        if checked_element_count(&input_tensor.shape).is_none()
            || checked_element_count(&input_tensor.shape) != checked_element_count(&shape)
        {
            return Err(GraphError::InvalidReshape {
                from: input_tensor.shape,
                to: shape,
            });
        }

        let mut attributes = BTreeMap::new();
        attributes.insert(
            "shape".to_string(),
            AttributeValue::Ints(shape.iter().map(|dim| *dim as i64).collect()),
        );

        let mut output = self.tensor(input)?.clone();
        output.shape = shape;
        self.operation(name, Operation::Reshape, [input], output, attributes)
    }

    // links: DES-OPS-005
    // satisfies: REQ-OPS-010
    // links: DES-VAL-003
    // satisfies: REQ-VAL-007
    pub fn transpose(
        &mut self,
        name: impl Into<String>,
        input: ValueId,
        perm: impl Into<Vec<usize>>,
    ) -> Result<ValueId, GraphError> {
        let input_tensor = self.tensor(input)?.clone();
        let perm = perm.into();
        let rank = input_tensor.shape.len();
        if perm.len() != rank {
            return Err(GraphError::InvalidTransposePermutation { rank, perm });
        }
        let mut seen = vec![false; rank];
        for &p in &perm {
            if p >= rank || seen[p] {
                return Err(GraphError::InvalidTransposePermutation { rank, perm });
            }
            seen[p] = true;
        }

        let new_shape: Vec<usize> = perm.iter().map(|&p| input_tensor.shape[p]).collect();
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "perm".to_string(),
            AttributeValue::Ints(perm.iter().map(|&p| p as i64).collect()),
        );

        let mut output = input_tensor;
        output.shape = new_shape;
        self.operation(name, Operation::Transpose, [input], output, attributes)
    }
}
