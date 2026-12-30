//! Forward Scan programs (runtime version 2) over one prepared body session.

use crate::{error, CubeClSession, SessionStats};
use g0_ir::{BackendError, DType, EmitOptions, RuntimeTensor, ScanModel, TensorValue};

/// One Scan program whose concrete body is prepared once on Metal.
// links: DES-CUBECL-009
// satisfies: REQ-CUBECL-019
pub struct CubeClScanSession {
    model: ScanModel,
    body: CubeClSession,
    invocations: usize,
    steps: usize,
}

impl CubeClScanSession {
    /// Check the body against the concrete profile and prepare it.
    pub fn new(model: ScanModel, options: &EmitOptions, index: u16) -> Result<Self, BackendError> {
        let body = CubeClSession::prepare(model.body(), options, index)?;
        if body.plan().graph().outputs.len() != 2 {
            return Err(error("Scan body must keep two outputs"));
        }
        Ok(Self {
            model,
            body,
            invocations: 0,
            steps: 0,
        })
    }

    pub fn model(&self) -> &ScanModel {
        &self.model
    }

    /// Statistics of the body session; each step is one body invocation.
    pub fn body_stats(&self) -> SessionStats {
        self.body.stats()
    }

    /// Completed Scan invocations and the steps they ran.
    pub fn invocations(&self) -> (usize, usize) {
        (self.invocations, self.steps)
    }

    pub fn allocator_usage(&self) -> cubecl::MemoryUsage {
        self.body.allocator_usage()
    }

    /// Run `[initial carry, sequence]` and return `[final carry, stacked
    /// outputs]`. Shapes, payloads and `budget` are checked before the first
    /// step; the caller's tensors are never modified.
    pub fn execute(
        &mut self,
        inputs: &[RuntimeTensor],
        budget: usize,
    ) -> Result<Vec<RuntimeTensor>, BackendError> {
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape.clone()).collect();
        let length = self.model.check_shapes(&shapes, budget).map_err(error)?;
        let mut data = Vec::with_capacity(2);
        for input in inputs {
            let values = match (&input.dtype, &input.value) {
                (DType::Float32, TensorValue::F32(values)) => values,
                _ => return Err(error("Scan requires float32 inputs")),
            };
            let count = input.shape.iter().product::<usize>();
            if values.len() != count {
                return Err(error("Scan input payload length mismatch"));
            }
            data.push(values);
        }
        let body = self.model.body();
        let shape = |id: g0_ir::ValueId| body.values[id.0].tensor.shape.clone();
        let (carry_shape, element_shape) = (shape(body.inputs[0]), shape(body.inputs[1]));
        let sample_shape = shape(body.outputs[1]);
        let width = element_shape.iter().product::<usize>();
        let sample_width = sample_shape.iter().product::<usize>();
        let mut collected = Vec::new();
        collected
            .try_reserve_exact(length * sample_width)
            .map_err(error)?;
        let mut carry = RuntimeTensor {
            dtype: DType::Float32,
            shape: carry_shape,
            value: TensorValue::F32(data[0].clone()),
        };
        for step in 0..length {
            let element = RuntimeTensor {
                dtype: DType::Float32,
                shape: element_shape.clone(),
                value: TensorValue::F32(data[1][step * width..(step + 1) * width].to_vec()),
            };
            let mut outputs = self
                .body
                .execute(&[carry, element])
                .map_err(|e| error(format!("Scan iteration {step}: {e}")))?;
            let sample = outputs.pop().expect("two body outputs");
            collected.extend_from_slice(sample.value.as_f32().expect("FP32 session"));
            carry = outputs.pop().expect("two body outputs");
        }
        self.invocations += 1;
        self.steps += length;
        let mut stacked = vec![length];
        stacked.extend(sample_shape);
        Ok(vec![
            carry,
            RuntimeTensor {
                dtype: DType::Float32,
                shape: stacked,
                value: TensorValue::F32(collected),
            },
        ])
    }
}
