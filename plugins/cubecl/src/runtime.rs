use std::collections::{BTreeSet, VecDeque};

use cubecl::{prelude::*, server::Handle};
use g0_ir::weights::FileWeightResolver;
use g0_ir::{
    BackendError, DType, EmitOptions, Graph, RuntimeGraph, RuntimeTensor, TensorData, TensorValue,
};

use crate::session::{metal_client, CubeClSession, Prepared};
use crate::{error, BACKEND};

/// Counters of one runtime session. Plan figures cover the retained plans and
/// exclude the shared constants; the other counters accumulate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeSessionStats {
    pub preparations: usize,
    pub cached_plans: usize,
    /// Uploads of constants shared by all plans.
    pub constant_uploads: usize,
    pub constant_bytes: usize,
    pub plan_buffers: usize,
    pub plan_bytes: usize,
    pub invocations: usize,
    pub input_uploads: usize,
    pub input_upload_bytes: usize,
    pub dispatches: usize,
    /// Device-to-host reads; one per output and call.
    pub output_reads: usize,
    pub output_read_bytes: usize,
}

/// Bitwise equality: `0.0` and `-0.0` are different constants.
fn same_data(a: &TensorData, b: &TensorData) -> bool {
    match (a, b) {
        (TensorData::Float32(a), TensorData::Float32(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
        }
        (TensorData::External(a), TensorData::External(b)) => a == b,
        _ => false,
    }
}

/// Constants on the device, identified by their stored data. Model constants
/// stay for the session. Constants that optimization derived from them, such
/// as a folded weight transpose, stay while a retained plan uses them.
#[derive(Default)]
pub(crate) struct SharedConstants {
    uploaded: Vec<Shared>,
    /// External references that were validated but are unused after optimization.
    checked: Vec<TensorData>,
    bytes: usize,
    uploads: usize,
}

struct Shared {
    data: TensorData,
    bytes: usize,
    handle: Handle,
    /// Retained plans that use a derived constant; `None` for model constants.
    users: Option<usize>,
}

impl SharedConstants {
    /// A constant belongs to the model if optimization left its data unchanged.
    pub(crate) fn is_model_constant(original: &Graph, data: &TensorData) -> bool {
        original
            .values
            .iter()
            .any(|v| v.data.as_ref().is_some_and(|other| same_data(other, data)))
    }

    fn position(&self, data: &TensorData, bytes: usize) -> Option<usize> {
        self.uploaded
            .iter()
            .position(|known| known.bytes == bytes && same_data(&known.data, data))
    }

    /// The device copy of `data`; a plan that uses a derived constant must
    /// [`SharedConstants::release`] it when it is dropped.
    pub(crate) fn acquire(&mut self, data: &TensorData, bytes: usize) -> Option<Handle> {
        let index = self.position(data, bytes)?;
        let known = &mut self.uploaded[index];
        if let Some(users) = &mut known.users {
            *users += 1;
        }
        Some(known.handle.clone())
    }

    /// A dropped plan no longer uses these derived constants.
    // links: DES-CUBECL-008
    // satisfies: REQ-CUBECL-018
    pub(crate) fn release(&mut self, derived: &[(TensorData, usize)]) {
        for (data, bytes) in derived {
            let Some(index) = self.position(data, *bytes) else {
                continue;
            };
            if let Some(users) = &mut self.uploaded[index].users {
                *users -= 1;
                if *users == 0 {
                    self.bytes -= self.uploaded.remove(index).bytes;
                }
            }
        }
    }

    /// Without a size, whether the data was already validated.
    pub(crate) fn knows(&self, data: &TensorData, bytes: Option<usize>) -> bool {
        match bytes {
            Some(bytes) => self.position(data, bytes).is_some(),
            None => self
                .uploaded
                .iter()
                .map(|known| &known.data)
                .chain(&self.checked)
                .any(|known| same_data(known, data)),
        }
    }

    pub(crate) fn upload(
        &mut self,
        client: &Client,
        data: &TensorData,
        values: &[f32],
        model: bool,
    ) -> Handle {
        let bytes = std::mem::size_of_val(values);
        let handle = client.create_from_slice(f32::as_bytes(values));
        self.uploaded.push(Shared {
            data: data.clone(),
            bytes,
            handle: handle.clone(),
            users: (!model).then_some(1),
        });
        self.bytes += bytes;
        self.uploads += 1;
        handle
    }
}

/// One runtime model with changing input shapes on one device. All plans use
/// the same uploaded model constants.
// links: DES-CUBECL-007
// satisfies: REQ-CUBECL-014
// satisfies: REQ-CUBECL-015
pub struct CubeClRuntimeSession {
    model: RuntimeGraph,
    options: EmitOptions,
    client: Client,
    constants: SharedConstants,
    /// Least recently used first.
    plans: VecDeque<(Vec<Vec<usize>>, CubeClSession)>,
    plan_byte_limit: Option<usize>,
    stats: RuntimeSessionStats,
    /// Kernel variants of every plan prepared so far.
    variants: BTreeSet<String>,
    unusable: bool,
}

impl CubeClRuntimeSession {
    pub const MAX_CACHED_PLANS: usize = 8;

    /// Load a model. Operations, dtypes, ranks and layouts are checked now;
    /// extents when a shape is bound. Weights are read and uploaded with the
    /// first shape.
    pub fn new(
        model: RuntimeGraph,
        options: &EmitOptions,
        index: u16,
    ) -> Result<Self, BackendError> {
        g0_ir::backends::reject_args(BACKEND, options)?;
        crate::check_runtime_model(&model)?;
        Ok(Self {
            model,
            options: options.clone(),
            client: metal_client(index)?,
            constants: SharedConstants::default(),
            plans: VecDeque::new(),
            plan_byte_limit: None,
            stats: RuntimeSessionStats::default(),
            variants: BTreeSet::new(),
            unusable: false,
        })
    }

    /// Bound the input, temporary and output buffers of all retained plans.
    /// Shared constants are not included.
    pub fn with_plan_byte_limit(mut self, bytes: usize) -> Self {
        self.plan_byte_limit = Some(bytes);
        self
    }

    pub fn stats(&self) -> RuntimeSessionStats {
        let plans = self.plans.iter().map(|(_, plan)| plan.stats());
        RuntimeSessionStats {
            cached_plans: self.plans.len(),
            constant_uploads: self.constants.uploads,
            constant_bytes: self.constants.bytes,
            plan_buffers: plans.clone().map(|s| s.logical_buffers).sum(),
            plan_bytes: plans.map(|s| s.logical_bytes).sum(),
            ..self.stats
        }
    }

    /// Number of distinct kernel variants that the plans prepared so far
    /// launch, evicted plans included.
    #[doc(hidden)]
    pub fn kernel_variants(&self) -> usize {
        self.variants.len()
    }

    /// Includes allocator and auxiliary caches on the owning CubeCL stream.
    pub fn allocator_usage(&self) -> cubecl::MemoryUsage {
        self.client
            .memory_report(cubecl::MemoryScope::CurrentStream)
            .usage()
    }

    /// Check everything that does not depend on the bound shape, so that an
    /// invalid call neither prepares a plan nor evicts one.
    fn check_inputs(inputs: &[RuntimeTensor]) -> Result<(), BackendError> {
        for (index, input) in inputs.iter().enumerate() {
            let count = input
                .shape
                .iter()
                .try_fold(1usize, |n, &size| n.checked_mul(size));
            if input.dtype != DType::Float32
                || !matches!(&input.value, TensorValue::F32(data) if Some(data.len()) == count)
            {
                return Err(error(format!(
                    "input {index} is not an FP32 tensor of shape {:?}",
                    input.shape
                )));
            }
        }
        Ok(())
    }

    /// Number of least recently used plans to drop before `plan` fits.
    fn plans_to_evict(&self, plan: &Prepared) -> Result<usize, BackendError> {
        let sizes: Vec<_> = self
            .plans
            .iter()
            .map(|(_, plan)| plan.stats().logical_bytes)
            .collect();
        let device = self.client.properties().memory.max_memory();
        let constants = self.constants.bytes + plan.new_shared_bytes();
        for evicted in 0..=sizes.len() {
            let bytes = sizes[evicted..].iter().sum::<usize>() + plan.bytes();
            if sizes.len() - evicted < Self::MAX_CACHED_PLANS
                && self.plan_byte_limit.is_none_or(|limit| bytes <= limit)
                && device.is_none_or(|max| (bytes + constants) as u64 <= max)
            {
                return Ok(evicted);
            }
        }
        Err(error(format!(
            "plan needs {} bytes and exceeds the plan byte limit or GPU memory budget",
            plan.bytes()
        )))
    }

    fn prepare(&mut self, shapes: &[Vec<usize>]) -> Result<CubeClSession, BackendError> {
        let graph = self.model.specialize(shapes).map_err(error)?;
        let resolver = self
            .options
            .weights_dir
            .as_ref()
            .map(FileWeightResolver::new);
        let prepared = Prepared::new(
            &graph,
            &self.options,
            self.options.no_optimize,
            resolver.as_ref().map(|r| r as _),
            Some(&self.constants),
            true,
        )?;
        prepared.check_pages(&self.client)?;
        let evicted = self.plans_to_evict(&prepared)?;
        // Everything below touches the device; nothing above changed the session.
        let dropped: Vec<_> = self.plans.drain(..evicted).collect();
        self.unusable = true;
        let session = prepared.allocate(self.client.clone(), None, Some(&mut self.constants))?;
        self.unusable = false;
        // Release after the new plan acquired what it shares with dropped ones.
        for (_, plan) in dropped {
            self.constants.release(plan.derived_constants());
        }
        for value in &graph.values {
            if let Some(data @ TensorData::External(_)) = &value.data {
                if !self.constants.knows(data, None) {
                    self.constants.checked.push(data.clone());
                }
            }
        }
        self.stats.preparations += 1;
        self.variants.extend(session.kernel_variants());
        Ok(session)
    }

    /// Bind the input shapes, reuse or prepare their plan and execute it.
    /// Rejected calls leave the session unchanged; device errors invalidate it.
    pub fn execute(
        &mut self,
        inputs: &[RuntimeTensor],
    ) -> Result<Vec<RuntimeTensor>, BackendError> {
        if self.unusable {
            return Err(error("session is unusable after a device error"));
        }
        Self::check_inputs(inputs)?;
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape.clone()).collect();
        let mut plan = match self.plans.iter().position(|(key, _)| *key == shapes) {
            Some(position) => self.plans.remove(position).expect("located plan").1,
            None => self.prepare(&shapes)?,
        };
        let before = plan.stats();
        // Inputs match the plan, so only the device can fail from here on.
        self.unusable = true;
        let outputs = plan.execute(inputs)?;
        self.unusable = false;
        let after = plan.stats();
        self.stats.invocations += 1;
        self.stats.input_uploads += after.input_uploads - before.input_uploads;
        self.stats.input_upload_bytes += after.input_upload_bytes - before.input_upload_bytes;
        self.stats.dispatches += after.dispatches - before.dispatches;
        self.stats.output_reads += after.output_reads - before.output_reads;
        self.stats.output_read_bytes += after.output_read_bytes - before.output_read_bytes;
        self.plans.push_back((shapes, plan));
        Ok(outputs)
    }
}
