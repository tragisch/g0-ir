//! Prepared forward Scan over a concrete, typed region.
use crate::{
    DType, Graph, JsonError, ReferenceExecutor, RuntimeDimension, RuntimeTensor, TensorValue,
};

#[cfg(test)]
thread_local! {
    static REGION_DISPATCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_region_dispatches() -> usize {
    REGION_DISPATCHES.with(|count| count.replace(0))
}

#[derive(Clone, Debug)]
pub struct ScanModel {
    pub(crate) body: Graph,
    pub(crate) inputs: [String; 2],
    pub(crate) outputs: [String; 2],
    pub(crate) length: RuntimeDimension,
}

impl ScanModel {
    // links: DES-DYN-003
    // satisfies: REQ-DYN-011
    pub fn from_json(input: &str) -> Result<Self, JsonError> {
        crate::serialization::json::read_scan_model(input)
    }

    pub(crate) fn new(
        body: Graph,
        inputs: [String; 2],
        outputs: [String; 2],
        length: RuntimeDimension,
    ) -> Result<Self, String> {
        body.validate().map_err(|e| e.to_string())?;
        if body.inputs.len() != 2 || body.outputs.len() != 2 || !body.state.is_empty() {
            return Err("Scan body requires two inputs, two outputs and no StatePair".into());
        }
        if body.values.iter().any(|v| {
            v.tensor.quantization.is_some()
                || matches!(v.data, Some(crate::TensorData::External(_)))
        }) || body
            .inputs
            .iter()
            .chain(&body.outputs)
            .any(|id| body.values[id.0].tensor.dtype != DType::Float32)
        {
            return Err(
                "Scan body requires float32 ports, unquantized tensors and inline weights".into(),
            );
        }
        let carry = &body.values[body.inputs[0].0].tensor;
        let next = &body.values[body.outputs[0].0].tensor;
        if carry.shape != next.shape {
            return Err("Scan carry shape must be invariant".into());
        }
        let names = inputs
            .iter()
            .chain(outputs.iter())
            .collect::<std::collections::BTreeSet<_>>();
        if names.len() != 4 || names.iter().any(|name| name.is_empty()) {
            return Err("Scan public port names must be distinct and nonempty".into());
        }
        Ok(Self {
            body,
            inputs,
            outputs,
            length,
        })
    }

    /// The concrete body: inputs carry and element, outputs next carry and
    /// sample.
    pub fn body(&self) -> &Graph {
        &self.body
    }

    /// Public names of the initial carry and the sequence.
    pub fn input_names(&self) -> &[String; 2] {
        &self.inputs
    }

    /// Public names of the final carry and the stacked outputs.
    pub fn output_names(&self) -> &[String; 2] {
        &self.outputs
    }

    /// The declared length: fixed, symbolic or unknown.
    pub fn length(&self) -> &RuntimeDimension {
        &self.length
    }

    fn input_shape(&self, port: usize) -> &[usize] {
        &self.body.values[self.body.inputs[port].0].tensor.shape
    }

    fn output_shape(&self, port: usize) -> &[usize] {
        &self.body.values[self.body.outputs[port].0].tensor.shape
    }

    pub fn check_shapes(&self, shapes: &[Vec<usize>], budget: usize) -> Result<usize, String> {
        if shapes.len() != 2
            || shapes[0] != self.input_shape(0)
            || shapes[1].get(1..) != Some(self.input_shape(1))
        {
            return Err(
                "Scan invocation shapes do not match carry and sequence element signatures".into(),
            );
        }
        let length = shapes[1][0];
        if let RuntimeDimension::Fixed(expected) = self.length {
            if length != expected {
                return Err(format!("Scan expected length {expected}, got {length}"));
            }
        }
        if length > budget {
            return Err(format!(
                "Scan iteration budget {budget} exceeded by {length} steps"
            ));
        }
        for shape in [
            shapes[0].as_slice(),
            shapes[1].as_slice(),
            self.output_shape(1),
        ] {
            count(shape)?;
        }
        count(self.output_shape(1))?
            .checked_mul(length)
            .and_then(|n| n.checked_mul(4))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or("Scan output size overflow")?;
        Ok(length)
    }
}

fn count(shape: &[usize]) -> Result<usize, String> {
    crate::graph::checked_element_count(shape)
        .filter(|n| {
            n.checked_mul(4)
                .is_some_and(|bytes| bytes <= isize::MAX as usize)
        })
        .ok_or_else(|| "Scan tensor size overflow".into())
}

/// The body is prepared once. Each invocation owns its carry and result buffer.
pub struct ScanSession {
    model: ScanModel,
    body: ReferenceExecutor,
}

impl ScanSession {
    pub fn new(model: ScanModel) -> Result<Self, String> {
        let body = ReferenceExecutor::new(model.body.clone()).map_err(|e| e.to_string())?;
        Ok(Self { model, body })
    }

    // links: DES-DYN-003
    // satisfies: REQ-DYN-009
    pub fn execute(
        &self,
        inputs: &[RuntimeTensor],
        budget: usize,
    ) -> Result<Vec<RuntimeTensor>, String> {
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape.clone()).collect();
        let length = self.model.check_shapes(&shapes, budget)?;
        let data = inputs
            .iter()
            .map(|input| {
                if input.dtype != DType::Float32 {
                    return Err("Scan requires float32 inputs".to_string());
                }
                let values = input
                    .value
                    .as_f32()
                    .ok_or("Scan requires float32 storage")?;
                if values.len() != count(&input.shape)? {
                    return Err("Scan input payload length mismatch".into());
                }
                Ok(values)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let width = count(self.model.input_shape(1))?;
        let output_width = count(self.model.output_shape(1))?;
        let mut carry = TensorValue::F32(data[0].to_vec());
        let mut collected = Vec::new();
        collected
            .try_reserve_exact(length * output_width)
            .map_err(|e| e.to_string())?;
        for step in 0..length {
            #[cfg(test)]
            REGION_DISPATCHES.with(|count| count.set(count.get() + 1));
            let element = TensorValue::F32(data[1][step * width..(step + 1) * width].to_vec());
            let mut out = self
                .body
                .execute_typed_outputs_positional(&[carry, element])
                .map_err(|e| format!("Scan iteration {step}: {e}"))?;
            let sample = out.pop().expect("validated body output");
            collected.extend_from_slice(sample.as_f32().ok_or("Scan output storage mismatch")?);
            carry = out.pop().expect("validated carry output");
        }
        let mut shape = vec![length];
        shape.extend_from_slice(self.model.output_shape(1));
        Ok(vec![
            RuntimeTensor {
                dtype: DType::Float32,
                shape: self.model.output_shape(0).to_vec(),
                value: carry,
            },
            RuntimeTensor {
                dtype: DType::Float32,
                shape,
                value: TensorValue::F32(collected),
            },
        ])
    }
}
