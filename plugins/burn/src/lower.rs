//! Lowering of a recorded `burn_ir::GraphIr` to a G0-IR graph (DES-BURN-002,
//! DES-BURN-003).

use std::collections::{BTreeMap, HashMap};

use burn::tensor::{DType as BurnDType, TensorData as BurnData};
use burn_capture::{CapturedGraph, TensorId};
use burn_ir::{
    ActivationOperationIr, BaseOperationIr, BinaryOpIr, BoolOperationIr, FloatOperationIr,
    IntOperationIr, ModuleOperationIr, NumericOperationIr, OperationIr, ScalarIr, ScalarOpIr,
    TensorIr,
};
use g0_ir::{AttributeValue, DType, Graph, GraphError, Operation, TensorType, ValueId};

use crate::{BurnError, CaptureReport, Captured, ConstantEntry, ParameterEntry, Visited};

/// The G0-IR dtype of a Burn dtype, or an error naming `name`.
pub(crate) fn dtype(name: &str, dtype: BurnDType) -> Result<DType, BurnError> {
    match dtype {
        BurnDType::F32 => Ok(DType::Float32),
        // Burn's default integer is int32. The reference executor computes
        // integers as int64, so int32 values are widened (DES-BURN-002).
        BurnDType::I64 | BurnDType::I32 => Ok(DType::Int64),
        BurnDType::Bool(_) => Ok(DType::Bool),
        other => Err(BurnError::UnsupportedDType {
            name: name.to_string(),
            dtype: format!("{other:?}"),
        }),
    }
}

/// Paths, identifier, shape and graph value of one parameter tensor.
type Group = (Vec<String>, String, Vec<usize>, Option<ValueId>);

struct Lowering<'a> {
    graph: Graph,
    captured: &'a CapturedGraph,
    values: HashMap<TensorId, ValueId>,
    inputs: HashMap<TensorId, String>,
    /// Capture tensor to parameter group.
    groups: HashMap<TensorId, usize>,
    /// Parameter group: paths, identifier, shape and its graph value.
    parameters: Vec<Group>,
    constants: Vec<ConstantEntry>,
    position: usize,
    operation: String,
}

fn variant(op: &OperationIr) -> String {
    // `Float(F32, Matmul(MatmulOpIr { .. }))` becomes `Float.Matmul`.
    let text = format!("{op:?}");
    let mut parts = Vec::new();
    for word in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if word.is_empty()
            || matches!(
                word,
                "F32"
                    | "F64"
                    | "F16"
                    | "BF16"
                    | "Flex32"
                    | "I64"
                    | "I32"
                    | "I16"
                    | "I8"
                    | "U64"
                    | "U32"
                    | "U16"
                    | "U8"
                    | "Bool"
                    | "Native"
            ) && !parts.is_empty()
        {
            continue;
        }
        if word.ends_with("Ir") || word.starts_with(char::is_lowercase) {
            break;
        }
        parts.push(word.to_string());
        if parts.len() == 2 {
            break;
        }
    }
    parts.join(".")
}

impl Lowering<'_> {
    fn unsupported(&self, reason: impl Into<String>) -> BurnError {
        BurnError::Unsupported {
            operation: self.operation.clone(),
            position: self.position,
            reason: reason.into(),
        }
    }

    fn graph_error(&self, error: GraphError) -> BurnError {
        self.unsupported(error.to_string())
    }

    fn name(&self, suffix: &str) -> String {
        if suffix.is_empty() {
            format!("{}:{}", self.position, self.operation)
        } else {
            format!("{}:{}.{suffix}", self.position, self.operation)
        }
    }

    fn tensor_type(&self, tensor: &TensorIr) -> Result<TensorType, BurnError> {
        let dtype = dtype(&self.name(""), tensor.dtype)?;
        Ok(TensorType::new(dtype, tensor.shape.to_vec()))
    }

    fn constant_data(
        &mut self,
        name: &str,
        tensor: TensorType,
        data: &BurnData,
    ) -> Result<ValueId, BurnError> {
        let wrong = |e: burn::tensor::DataError| BurnError::UnsupportedDType {
            name: name.to_string(),
            dtype: format!("{:?} ({e:?})", data.dtype()),
        };
        let result = match data.dtype() {
            BurnDType::F32 => {
                let values = data.as_slice::<f32>().map_err(wrong)?.to_vec();
                self.graph.constant_f32(name, tensor, values)
            }
            BurnDType::I64 => {
                let values = data.as_slice::<i64>().map_err(wrong)?.to_vec();
                self.graph.constant_i64(name, tensor, values)
            }
            BurnDType::I32 => {
                let values = data.as_slice::<i32>().map_err(wrong)?;
                self.graph.constant_i64(
                    name,
                    tensor,
                    values.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
                )
            }
            BurnDType::Bool(_) => {
                let values: Vec<bool> = match data.as_slice::<bool>() {
                    Ok(values) => values.to_vec(),
                    Err(_) => data.as_bytes().iter().map(|&b| b != 0).collect(),
                };
                self.graph.constant_bool(name, tensor, values)
            }
            other => {
                return Err(BurnError::UnsupportedDType {
                    name: name.to_string(),
                    dtype: format!("{other:?}"),
                });
            }
        };
        result.map_err(|e| BurnError::Graph(format!("{name}: {e}")))
    }

    /// The graph value of a recorded tensor; parameters and other recorded
    /// constants are created on first use.
    fn value(&mut self, tensor: &TensorIr) -> Result<ValueId, BurnError> {
        if let Some(&value) = self.values.get(&tensor.id) {
            return Ok(value);
        }
        let data = self.captured.values.get(&tensor.id).ok_or_else(|| {
            self.unsupported(format!(
                "operand {:?} has no recorded producer or value",
                tensor.id
            ))
        })?;
        let owner = match self.groups.get(&tensor.id) {
            Some(&group) => self.parameters[group].0[0].clone(),
            None => format!("constant:{}", self.constants.len()),
        };
        let tensor_type = TensorType::new(dtype(&owner, tensor.dtype)?, tensor.shape.to_vec());
        let value = if let Some(&group) = self.groups.get(&tensor.id) {
            if let Some(value) = self.parameters[group].3 {
                value
            } else {
                let path = self.parameters[group].0[0].clone();
                let value = self.constant_data(&path, tensor_type, data)?;
                self.parameters[group].3 = Some(value);
                value
            }
        } else {
            let name = format!("constant:{}", self.constants.len());
            let shape = tensor_type.shape.clone();
            let dtype = tensor_type.dtype.clone();
            let value = self.constant_data(&name, tensor_type, data)?;
            self.constants.push(ConstantEntry {
                name,
                shape,
                dtype,
                value,
            });
            value
        };
        self.values.insert(tensor.id, value);
        Ok(value)
    }

    fn scalar(
        &mut self,
        scalar: ScalarIr,
        like: &TensorIr,
        suffix: &str,
    ) -> Result<ValueId, BurnError> {
        let name = self.name(suffix);
        let dtype = dtype(&name, like.dtype)?;
        let tensor = TensorType::new(dtype.clone(), vec![]);
        let value = match (dtype.clone(), scalar) {
            (DType::Float32, ScalarIr::Float(v)) => {
                self.graph.constant_f32(&name, tensor, vec![v as f32])
            }
            (DType::Float32, ScalarIr::Int(v)) => {
                self.graph.constant_f32(&name, tensor, vec![v as f32])
            }
            (DType::Float32, ScalarIr::UInt(v)) => {
                self.graph.constant_f32(&name, tensor, vec![v as f32])
            }
            (DType::Int64 | DType::Int32, ScalarIr::Int(v)) => {
                self.graph.constant_i64(&name, tensor, vec![v])
            }
            (DType::Int64 | DType::Int32, ScalarIr::UInt(v)) => {
                let v = i64::try_from(v).map_err(|_| self.unsupported("scalar exceeds int64"))?;
                self.graph.constant_i64(&name, tensor, vec![v])
            }
            (DType::Bool, ScalarIr::Bool(v)) => self.graph.constant_bool(&name, tensor, vec![v]),
            (dtype, scalar) => {
                return Err(self.unsupported(format!("scalar {scalar:?} for a {dtype} operand")));
            }
        }
        .map_err(|e| self.graph_error(e))?;
        self.constants.push(ConstantEntry {
            name,
            shape: vec![],
            dtype,
            value,
        });
        Ok(value)
    }

    /// Bind the recorded output to `value` after checking shape and dtype.
    fn bind(&mut self, out: &TensorIr, value: ValueId) -> Result<(), BurnError> {
        let expected = self.tensor_type(out)?;
        let actual = &self.graph.values[value.0].tensor;
        if actual.shape != expected.shape || actual.dtype != expected.dtype {
            return Err(BurnError::Mismatch {
                operation: self.operation.clone(),
                position: self.position,
                reason: format!(
                    "recorded {} {:?}, lowered {} {:?}",
                    expected.dtype, expected.shape, actual.dtype, actual.shape
                ),
            });
        }
        self.values.insert(out.id, value);
        Ok(())
    }

    fn emit(
        &mut self,
        out: &TensorIr,
        build: impl FnOnce(&mut Graph, String) -> Result<ValueId, GraphError>,
    ) -> Result<(), BurnError> {
        let name = self.name("");
        let value = build(&mut self.graph, name).map_err(|e| self.graph_error(e))?;
        self.bind(out, value)
    }

    fn binary(
        &mut self,
        op: &BinaryOpIr,
        build: impl FnOnce(&mut Graph, String, ValueId, ValueId) -> Result<ValueId, GraphError>,
    ) -> Result<(), BurnError> {
        let (lhs, rhs) = (self.value(&op.lhs)?, self.value(&op.rhs)?);
        self.emit(&op.out, |g, name| build(g, name, lhs, rhs))
    }

    fn with_scalar(
        &mut self,
        op: &ScalarOpIr,
        build: impl FnOnce(&mut Graph, String, ValueId, ValueId) -> Result<ValueId, GraphError>,
    ) -> Result<(), BurnError> {
        let lhs = self.value(&op.lhs)?;
        let rhs = self.scalar(op.rhs, &op.lhs, "scalar")?;
        self.emit(&op.out, |g, name| build(g, name, lhs, rhs))
    }

    fn compare(&mut self, op: &BinaryOpIr, operation: Operation) -> Result<(), BurnError> {
        self.binary(op, |g, name, l, r| g.compare(name, operation, l, r))
    }

    fn compare_scalar(&mut self, op: &ScalarOpIr, operation: Operation) -> Result<(), BurnError> {
        self.with_scalar(op, |g, name, l, r| g.compare(name, operation, l, r))
    }

    fn unary(
        &mut self,
        input: &TensorIr,
        out: &TensorIr,
        build: impl FnOnce(&mut Graph, String, ValueId) -> Result<ValueId, GraphError>,
    ) -> Result<(), BurnError> {
        let input = self.value(input)?;
        self.emit(out, |g, name| build(g, name, input))
    }

    fn float_only(&self, tensor: &TensorIr) -> Result<(), BurnError> {
        if tensor.dtype != BurnDType::F32 {
            return Err(self.unsupported(format!("dtype {:?} (only float32)", tensor.dtype)));
        }
        Ok(())
    }

    /// Reduce over one axis, keeping it as Burn does.
    fn reduce_dim(
        &mut self,
        input: &TensorIr,
        out: &TensorIr,
        axis: usize,
        operation: Operation,
    ) -> Result<(), BurnError> {
        let x = self.value(input)?;
        self.emit(out, |g, name| match operation {
            Operation::ReduceMean => g.reduce_mean(name, x, vec![axis as i64], true),
            Operation::ReduceSum => g.reduce_sum(name, x, vec![axis as i64], true),
            Operation::ReduceMax => g.reduce_max(name, x, vec![axis as i64], true),
            _ => g.reduce_min(name, x, vec![axis as i64], true),
        })
    }

    /// Reduce over all axes; Burn returns shape `[1]`.
    fn reduce_all(
        &mut self,
        input: &TensorIr,
        out: &TensorIr,
        operation: Operation,
    ) -> Result<(), BurnError> {
        let x = self.value(input)?;
        let axes: Vec<i64> = (0..input.shape.num_dims() as i64).collect();
        let name = self.name("all");
        let reduced = match operation {
            Operation::ReduceMean => self.graph.reduce_mean(&name, x, axes, false),
            Operation::ReduceSum => self.graph.reduce_sum(&name, x, axes, false),
            Operation::ReduceMax => self.graph.reduce_max(&name, x, axes, false),
            _ => self.graph.reduce_min(&name, x, axes, false),
        }
        .map_err(|e| self.graph_error(e))?;
        let shape = out.shape.to_vec();
        self.emit(out, |g, name| g.reshape(name, reduced, shape))
    }

    fn base(&mut self, op: &BaseOperationIr) -> Result<(), BurnError> {
        use BaseOperationIr as B;
        match op {
            B::Reshape(op) => {
                let shape = op.out.shape.to_vec();
                self.unary(&op.input, &op.out, |g, name, x| g.reshape(name, x, shape))
            }
            B::SwapDims(op) => {
                let mut perm: Vec<usize> = (0..op.input.shape.num_dims()).collect();
                perm.swap(op.dim1, op.dim2);
                self.unary(&op.input, &op.out, |g, name, x| g.transpose(name, x, perm))
            }
            B::Permute(op) => {
                let perm = op.axes.clone();
                self.unary(&op.input, &op.out, |g, name, x| g.transpose(name, x, perm))
            }
            B::Expand(op) => {
                let shape = op.out.shape.to_vec();
                self.unary(&op.input, &op.out, |g, name, x| g.expand(name, x, shape))
            }
            B::Slice(op) => {
                let dims = op.tensor.shape.to_vec();
                let (mut starts, mut ends, mut axes, mut steps) = (vec![], vec![], vec![], vec![]);
                for (axis, range) in op.ranges.iter().enumerate() {
                    if range.step <= 0 {
                        return Err(
                            self.unsupported(format!("slice step {} on axis {axis}", range.step))
                        );
                    }
                    let size = dims[axis] as i64;
                    let clamp = |v: isize| {
                        let v = v as i64;
                        (if v < 0 { v + size } else { v }).clamp(0, size)
                    };
                    starts.push(clamp(range.start));
                    ends.push(range.end.map_or(size, clamp));
                    axes.push(axis as i64);
                    steps.push(range.step as i64);
                }
                self.unary(&op.tensor, &op.out, |g, name, x| {
                    g.slice(name, x, starts, ends, Some(axes), Some(steps))
                })
            }
            B::Select(op) => {
                let data = self.value(&op.tensor)?;
                let indices = self.value(&op.indices)?;
                let axis = op.dim as i64;
                self.emit(&op.out, |g, name| g.gather(name, data, indices, axis))
            }
            B::MaskWhere(op) => {
                let tensor = self.value(&op.tensor)?;
                let mask = self.value(&op.mask)?;
                let value = self.value(&op.value)?;
                self.emit(&op.out, |g, name| g.where_select(name, mask, value, tensor))
            }
            B::MaskFill(op) => {
                let tensor = self.value(&op.tensor)?;
                let mask = self.value(&op.mask)?;
                let value = self.scalar(op.value, &op.tensor, "fill")?;
                self.emit(&op.out, |g, name| g.where_select(name, mask, value, tensor))
            }
            B::Equal(op) => self.compare(op, Operation::Equal),
            B::EqualElem(op) => self.compare_scalar(op, Operation::Equal),
            B::NotEqual(op) => {
                let (l, r) = (self.value(&op.lhs)?, self.value(&op.rhs)?);
                let name = self.name("equal");
                let equal = self
                    .graph
                    .compare(name, Operation::Equal, l, r)
                    .map_err(|e| self.graph_error(e))?;
                self.emit(&op.out, |g, name| g.logical_not(name, equal))
            }
            B::NotEqualElem(op) => {
                let l = self.value(&op.lhs)?;
                let r = self.scalar(op.rhs, &op.lhs, "scalar")?;
                let name = self.name("equal");
                let equal = self
                    .graph
                    .compare(name, Operation::Equal, l, r)
                    .map_err(|e| self.graph_error(e))?;
                self.emit(&op.out, |g, name| g.logical_not(name, equal))
            }
            B::Cat(op) => {
                let inputs = op
                    .tensors
                    .iter()
                    .map(|t| self.value(t))
                    .collect::<Result<Vec<_>, _>>()?;
                let axis = op.dim as i64;
                self.emit(&op.out, |g, name| g.concat(name, inputs, axis))
            }
            B::Cast(op) => {
                let target = self.tensor_type(&op.out)?.dtype;
                self.unary(&op.input, &op.out, |g, name, x| g.cast(name, x, target))
            }
            B::Zeros(op) => self.filled(&op.out, 0.0),
            B::Ones(op) => self.filled(&op.out, 1.0),
            other => {
                Err(self.unsupported(format!("variant {} is not in the profile", short(other))))
            }
        }
    }

    fn filled(&mut self, out: &TensorIr, fill: f64) -> Result<(), BurnError> {
        let tensor = self.tensor_type(out)?;
        let count: usize = tensor.shape.iter().product();
        let name = self.name("");
        let shape = tensor.shape.clone();
        let dtype = tensor.dtype.clone();
        let value = match dtype.clone() {
            DType::Float32 => self
                .graph
                .constant_f32(&name, tensor, vec![fill as f32; count]),
            DType::Int64 | DType::Int32 => {
                self.graph
                    .constant_i64(&name, tensor, vec![fill as i64; count])
            }
            DType::Bool => self
                .graph
                .constant_bool(&name, tensor, vec![fill != 0.0; count]),
            other => return Err(self.unsupported(format!("filled {other} tensor"))),
        }
        .map_err(|e| self.graph_error(e))?;
        self.constants.push(ConstantEntry {
            name,
            shape,
            dtype,
            value,
        });
        self.bind(out, value)
    }

    fn numeric(&mut self, op: &NumericOperationIr, float: bool) -> Result<(), BurnError> {
        use NumericOperationIr as N;
        match op {
            N::Add(op) => self.binary(op, |g, n, l, r| g.add(n, l, r)),
            N::AddScalar(op) => self.with_scalar(op, |g, n, l, r| g.add(n, l, r)),
            N::Sub(op) => self.binary(op, |g, n, l, r| g.sub(n, l, r)),
            N::SubScalar(op) => self.with_scalar(op, |g, n, l, r| g.sub(n, l, r)),
            N::Mul(op) => self.binary(op, |g, n, l, r| g.mul(n, l, r)),
            N::MulScalar(op) => self.with_scalar(op, |g, n, l, r| g.mul(n, l, r)),
            N::Div(op) if float => self.binary(op, |g, n, l, r| g.div(n, l, r)),
            N::DivScalar(op) if float => self.with_scalar(op, |g, n, l, r| g.div(n, l, r)),
            N::Neg(op) if float => self.unary(&op.input, &op.out, |g, n, x| g.neg(n, x)),
            N::Abs(op) if float => self.unary(&op.input, &op.out, |g, n, x| g.abs(n, x)),
            // Integer negation and absolute value as subtraction from zero.
            N::Neg(op) => {
                let x = self.value(&op.input)?;
                let zero = self.scalar(ScalarIr::Int(0), &op.input, "zero")?;
                self.emit(&op.out, |g, n| g.sub(n, zero, x))
            }
            N::Abs(op) => {
                let x = self.value(&op.input)?;
                let zero = self.scalar(ScalarIr::Int(0), &op.input, "zero")?;
                let negative = self
                    .graph
                    .compare(self.name("negative"), Operation::Less, x, zero)
                    .map_err(|e| self.graph_error(e))?;
                let negated = self
                    .graph
                    .sub(self.name("negated"), zero, x)
                    .map_err(|e| self.graph_error(e))?;
                self.emit(&op.out, |g, n| g.where_select(n, negative, negated, x))
            }
            N::MeanDim(op) if float => {
                self.reduce_dim(&op.input, &op.out, op.axis, Operation::ReduceMean)
            }
            N::SumDim(op) if float => {
                self.reduce_dim(&op.input, &op.out, op.axis, Operation::ReduceSum)
            }
            N::MaxDim(op) if float => {
                self.reduce_dim(&op.input, &op.out, op.axis, Operation::ReduceMax)
            }
            N::MinDim(op) if float => {
                self.reduce_dim(&op.input, &op.out, op.axis, Operation::ReduceMin)
            }
            N::Mean(op) if float => self.reduce_all(&op.input, &op.out, Operation::ReduceMean),
            N::Sum(op) if float => self.reduce_all(&op.input, &op.out, Operation::ReduceSum),
            N::Max(op) if float => self.reduce_all(&op.input, &op.out, Operation::ReduceMax),
            N::Min(op) if float => self.reduce_all(&op.input, &op.out, Operation::ReduceMin),
            N::Greater(op) => self.compare(op, Operation::Greater),
            N::GreaterElem(op) => self.compare_scalar(op, Operation::Greater),
            N::GreaterEqual(op) => self.compare(op, Operation::GreaterOrEqual),
            N::GreaterEqualElem(op) => self.compare_scalar(op, Operation::GreaterOrEqual),
            N::Lower(op) => self.compare(op, Operation::Less),
            N::LowerElem(op) => self.compare_scalar(op, Operation::Less),
            N::LowerEqual(op) => self.compare(op, Operation::LessOrEqual),
            N::LowerEqualElem(op) => self.compare_scalar(op, Operation::LessOrEqual),
            N::ArgMax(op) if float => {
                let x = self.value(&op.input)?;
                let axis = op.axis as i64;
                let name = self.name("");
                let index = self
                    .graph
                    .argmax(&name, x, axis, true)
                    .map_err(|e| self.graph_error(e))?;
                let target = self.tensor_type(&op.out)?.dtype;
                if self.graph.values[index.0].tensor.dtype == target {
                    self.bind(&op.out, index)
                } else {
                    let name = self.name("cast");
                    let cast = self
                        .graph
                        .cast(name, index, target)
                        .map_err(|e| self.graph_error(e))?;
                    self.bind(&op.out, cast)
                }
            }
            N::Clamp(op) if float => {
                let (min, max) = (scalar_f64(op.min), scalar_f64(op.max));
                self.unary(&op.tensor, &op.out, |g, n, x| g.clip(n, x, min, max))
            }
            N::ClampMin(op) if float => {
                let min = scalar_f64(op.rhs);
                self.unary(&op.lhs, &op.out, |g, n, x| g.clip(n, x, min, None))
            }
            N::ClampMax(op) if float => {
                let max = scalar_f64(op.rhs);
                self.unary(&op.lhs, &op.out, |g, n, x| g.clip(n, x, None, max))
            }
            N::PowiScalar(op) if float => self.with_scalar(op, |g, n, l, r| g.pow(n, l, r)),
            N::Pad(op) => {
                let burn_ir::PadModeIr::Constant(fill) = op.mode else {
                    return Err(self.unsupported(format!("attribute mode = {:?}", op.mode)));
                };
                let fill = scalar_f64(fill).ok_or_else(|| self.unsupported("pad value"))?;
                let mut pads: Vec<usize> = op.padding.iter().map(|p| p.0).collect();
                pads.extend(op.padding.iter().map(|p| p.1));
                self.unary(&op.input, &op.out, |g, n, x| g.pad(n, x, pads, fill))
            }
            N::Full(op) => {
                let fill = scalar_f64(op.value).ok_or_else(|| self.unsupported("fill value"))?;
                self.filled(&op.out, fill)
            }
            other => Err(self.unsupported(format!(
                "variant {} is not in the profile{}",
                short(other),
                if float { "" } else { " for integer tensors" }
            ))),
        }
    }

    fn float(&mut self, op: &FloatOperationIr) -> Result<(), BurnError> {
        use FloatOperationIr as F;
        match op {
            F::Exp(op) => self.unary(&op.input, &op.out, |g, n, x| g.exp(n, x)),
            F::Log(op) => self.unary(&op.input, &op.out, |g, n, x| g.log(n, x)),
            F::Sqrt(op) => self.unary(&op.input, &op.out, |g, n, x| g.sqrt(n, x)),
            F::Erf(op) => self.unary(&op.input, &op.out, |g, n, x| g.erf(n, x)),
            F::Sin(op) => self.unary(&op.input, &op.out, |g, n, x| g.sin(n, x)),
            F::Cos(op) => self.unary(&op.input, &op.out, |g, n, x| g.cos(n, x)),
            F::Tanh(op) => self.unary(&op.input, &op.out, |g, n, x| g.tanh(n, x)),
            F::Matmul(op) => {
                self.float_only(&op.lhs)?;
                let (l, r) = (self.value(&op.lhs)?, self.value(&op.rhs)?);
                self.emit(&op.out, |g, n| g.matmul(n, l, r))
            }
            F::PowfScalar(op) => self.with_scalar(op, |g, n, l, r| g.pow(n, l, r)),
            F::Recip(op) => {
                let x = self.value(&op.input)?;
                let one = self.scalar(ScalarIr::Float(1.0), &op.input, "one")?;
                self.emit(&op.out, |g, n| g.div(n, one, x))
            }
            F::IntoInt(op) => {
                let target = self.tensor_type(&op.out)?.dtype;
                self.unary(&op.input, &op.out, |g, n, x| g.cast(n, x, target))
            }
            other => {
                Err(self.unsupported(format!("variant {} is not in the profile", short(other))))
            }
        }
    }

    fn activation(&mut self, op: &ActivationOperationIr) -> Result<(), BurnError> {
        use ActivationOperationIr as A;
        match op {
            A::Relu(op) => self.unary(&op.input, &op.out, |g, n, x| g.relu(n, x)),
            A::Gelu(op) => self.unary(&op.input, &op.out, |g, n, x| {
                g.gelu_with_approximation(n, x, "none")
            }),
            A::Sigmoid(op) => self.unary(&op.input, &op.out, |g, n, x| g.sigmoid(n, x)),
            A::Softmax(op) => {
                let axis = op.axis as i64;
                self.unary(&op.input, &op.out, |g, n, x| {
                    g.softmax_with_axis(n, x, axis)
                })
            }
            other => {
                Err(self.unsupported(format!("variant {} is not in the profile", short(other))))
            }
        }
    }

    fn module(&mut self, op: &ModuleOperationIr) -> Result<(), BurnError> {
        use ModuleOperationIr as M;
        match op {
            M::Linear(op) => {
                self.float_only(&op.x)?;
                let (x, w) = (self.value(&op.x)?, self.value(&op.weight)?);
                match &op.bias {
                    None => self.emit(&op.out, |g, n| g.matmul(n, x, w)),
                    Some(bias) => {
                        let b = self.value(bias)?;
                        let name = self.name("matmul");
                        let product = self
                            .graph
                            .matmul(name, x, w)
                            .map_err(|e| self.graph_error(e))?;
                        self.emit(&op.out, |g, n| g.add(n, product, b))
                    }
                }
            }
            M::Conv2d(op) => {
                let o = &op.options;
                let (x, w) = (self.value(&op.x)?, self.value(&op.weight)?);
                let bias = op.bias.as_ref().map(|b| self.value(b)).transpose()?;
                let pads = [
                    o.padding[0].0,
                    o.padding[1].0,
                    o.padding[0].1,
                    o.padding[1].1,
                ];
                let (stride, dilation, groups) = (o.stride, o.dilation, o.groups);
                self.emit(&op.out, |g, n| {
                    g.conv2d(n, x, w, bias, stride, pads, dilation, groups)
                })
            }
            M::BatchNorm(op) => {
                if op.x.shape.num_dims() != 4 {
                    return Err(self.unsupported(format!(
                        "input rank {} (only rank 4)",
                        op.x.shape.num_dims()
                    )));
                }
                let epsilon = scalar_f64(op.epsilon).ok_or_else(|| self.unsupported("epsilon"))?;
                let x = self.value(&op.x)?;
                let (scale, bias) = (self.value(&op.gamma)?, self.value(&op.beta)?);
                let (mean, variance) = (self.value(&op.mean)?, self.value(&op.variance)?);
                self.emit(&op.out, |g, n| {
                    g.batch_norm2d(n, x, scale, bias, mean, variance, epsilon)
                })
            }
            M::LayerNorm(op) => {
                let epsilon = scalar_f64(op.epsilon).ok_or_else(|| self.unsupported("epsilon"))?;
                let width = *op
                    .input
                    .shape
                    .as_slice()
                    .last()
                    .ok_or_else(|| self.unsupported("rank 0 input"))?;
                let x = self.value(&op.input)?;
                let scale = self.value(&op.gamma)?;
                let bias = op.beta.as_ref().map(|b| self.value(b)).transpose()?;
                self.emit(&op.out, |g, n| {
                    g.layer_norm(n, x, vec![width], epsilon, Some(scale), bias)
                })
            }
            M::Embedding(op) => {
                let (weights, indices) = (self.value(&op.weights)?, self.value(&op.indices)?);
                self.emit(&op.out, |g, n| g.gather(n, weights, indices, 0))
            }
            M::MaxPool2d(op) => {
                if op.ceil_mode {
                    return Err(self.unsupported("attribute ceil_mode = true"));
                }
                if op.dilation != [1, 1] {
                    return Err(self.unsupported(format!("attribute dilation = {:?}", op.dilation)));
                }
                let x = self.value(&op.x)?;
                let (kernel, stride) = (op.kernel_size, op.stride);
                let pads = [op.padding[0], op.padding[1], op.padding[0], op.padding[1]];
                self.emit(&op.out, |g, n| g.max_pool2d(n, x, kernel, stride, pads))
            }
            M::AvgPool2d(op) => {
                if op.ceil_mode {
                    return Err(self.unsupported("attribute ceil_mode = true"));
                }
                let x = self.value(&op.x)?;
                let output = self.tensor_type(&op.out)?;
                let mut attributes = BTreeMap::new();
                attributes.insert(
                    "kernel".into(),
                    AttributeValue::Ints(op.kernel_size.map(|v| v as i64).to_vec()),
                );
                attributes.insert(
                    "strides".into(),
                    AttributeValue::Ints(op.stride.map(|v| v as i64).to_vec()),
                );
                let pads = [op.padding[0], op.padding[1], op.padding[0], op.padding[1]];
                attributes.insert(
                    "pads".into(),
                    AttributeValue::Ints(pads.map(|v| v as i64).to_vec()),
                );
                attributes.insert(
                    "count_include_pad".into(),
                    AttributeValue::Bool(op.count_include_pad),
                );
                self.emit(&op.out, |g, n| {
                    g.operation(n, Operation::AveragePool2D, [x], output, attributes)
                })
            }
            other => {
                Err(self.unsupported(format!("variant {} is not in the profile", short(other))))
            }
        }
    }

    fn boolean(&mut self, op: &BoolOperationIr) -> Result<(), BurnError> {
        use BoolOperationIr as B;
        match op {
            B::Not(op) => self.unary(&op.input, &op.out, |g, n, x| g.logical_not(n, x)),
            B::And(op) => self.binary(op, |g, n, l, r| g.logical_and(n, l, r)),
            B::Or(op) => self.binary(op, |g, n, l, r| g.logical_or(n, l, r)),
            B::IntoFloat(op) | B::IntoInt(op) => {
                let target = self.tensor_type(&op.out)?.dtype;
                self.unary(&op.input, &op.out, |g, n, x| g.cast(n, x, target))
            }
            other => {
                Err(self.unsupported(format!("variant {} is not in the profile", short(other))))
            }
        }
    }

    fn int(&mut self, op: &IntOperationIr) -> Result<(), BurnError> {
        match op {
            IntOperationIr::IntoFloat(op) => {
                let target = self.tensor_type(&op.out)?.dtype;
                self.unary(&op.input, &op.out, |g, n, x| g.cast(n, x, target))
            }
            other => {
                Err(self.unsupported(format!("variant {} is not in the profile", short(other))))
            }
        }
    }

    // links: DES-BURN-002
    // satisfies: REQ-BURN-003
    fn operation(&mut self, op: &OperationIr) -> Result<(), BurnError> {
        match op {
            // Recorded values become constants when an operation uses them.
            OperationIr::Init(_) | OperationIr::Drop(_) => Ok(()),
            OperationIr::BaseFloat(op) | OperationIr::BaseInt(op) | OperationIr::BaseBool(op) => {
                self.base(op)
            }
            OperationIr::NumericFloat(_, op) => self.numeric(op, true),
            OperationIr::NumericInt(_, op) => self.numeric(op, false),
            OperationIr::Float(_, op) => self.float(op),
            OperationIr::Activation(op) => self.activation(op),
            OperationIr::Module(op) => self.module(op),
            OperationIr::Bool(op) => self.boolean(op),
            OperationIr::Int(op) => self.int(op),
            OperationIr::Custom(op) => {
                Err(self.unsupported(format!("custom operation `{}`", op.id)))
            }
            OperationIr::Distributed(_) => {
                Err(self.unsupported("distributed operations are not in the profile"))
            }
        }
    }
}

fn short(op: &impl std::fmt::Debug) -> String {
    format!("{op:?}")
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect()
}

fn scalar_f64(scalar: ScalarIr) -> Option<f64> {
    match scalar {
        ScalarIr::Float(v) => Some(v),
        ScalarIr::Int(v) => Some(v as f64),
        ScalarIr::UInt(v) => Some(v as f64),
        ScalarIr::Bool(_) => None,
    }
}

// links: DES-BURN-003
// satisfies: REQ-BURN-004
pub(crate) fn lower(
    name: &str,
    captured: &CapturedGraph,
    inputs: &[(String, TensorId, Vec<usize>)],
    outputs: &[(String, TensorId)],
    visited: &[Visited],
) -> Result<Captured, BurnError> {
    // Group visited parameters by `ParamId`; a shared parameter is one tensor.
    let mut parameters: Vec<Group> = Vec::new();
    let mut groups = HashMap::new();
    let mut by_param: HashMap<String, usize> = HashMap::new();
    for entry in visited {
        let id = entry.param.to_string();
        let group = *by_param.entry(id.clone()).or_insert_with(|| {
            parameters.push((Vec::new(), id.clone(), entry.shape.clone(), None));
            parameters.len() - 1
        });
        if !parameters[group].0.contains(&entry.path) {
            parameters[group].0.push(entry.path.clone());
        }
        match entry.tensor {
            Some(tensor) => {
                groups.insert(tensor, group);
            }
            None => {
                return Err(BurnError::UnmatchedParameter {
                    path: entry.path.clone(),
                    reason: "the parameter is not on the capture device".into(),
                });
            }
        }
    }
    let mut lowering = Lowering {
        graph: Graph::new(name),
        captured,
        values: HashMap::new(),
        inputs: HashMap::new(),
        groups,
        parameters,
        constants: Vec::new(),
        position: 0,
        operation: String::new(),
    };
    for (port, id, _) in inputs {
        let data = captured.values.get(id);
        let tensor = captured
            .graph
            .operations
            .iter()
            .flat_map(|op| op.outputs())
            .find(|t| t.id == *id)
            .cloned();
        let (dtype, shape) = match (&tensor, data) {
            (Some(t), _) => (t.dtype, t.shape.to_vec()),
            (None, Some(d)) => (d.dtype(), d.shape().to_vec()),
            (None, None) => {
                return Err(BurnError::InvalidPort {
                    port: port.clone(),
                    reason: "the capture did not record the input".into(),
                });
            }
        };
        let tensor = TensorType::new(crate::lower::dtype(port, dtype)?, shape);
        let value = lowering
            .graph
            .input(port, tensor)
            .map_err(|e| BurnError::InvalidPort {
                port: port.clone(),
                reason: e.to_string(),
            })?;
        lowering.values.insert(*id, value);
        lowering.inputs.insert(*id, port.clone());
    }
    for (position, op) in captured.graph.operations.iter().enumerate() {
        lowering.position = position;
        lowering.operation = variant(op);
        lowering.operation(op)?;
    }
    for (port, id) in outputs {
        let tensor = captured
            .graph
            .operations
            .iter()
            .flat_map(|op| op.outputs())
            .find(|t| t.id == *id)
            .cloned();
        let value = match (lowering.values.get(id), tensor) {
            (Some(&value), _) => value,
            (None, Some(t)) => lowering.value(&t)?,
            (None, None) => return Err(BurnError::UnknownPort(port.clone())),
        };
        // A public output gets its port name; reused values are copied by
        // an identity Where so that two ports never share one value.
        let value = if lowering.graph.outputs.contains(&value)
            || lowering.graph.inputs.contains(&value)
            || lowering.graph.values[value.0].data.is_some()
        {
            let condition = lowering
                .graph
                .constant_bool(
                    format!("{port}:condition"),
                    TensorType::new(DType::Bool, vec![]),
                    vec![true],
                )
                .map_err(|e| BurnError::Graph(e.to_string()))?;
            lowering
                .graph
                .where_select(port.clone(), condition, value, value)
                .map_err(|e| BurnError::Graph(e.to_string()))?
        } else {
            value
        };
        let node = lowering.graph.values[value.0].producer;
        lowering.graph.values[value.0].name = Some(port.clone());
        lowering.graph.values[value.0].tensor.name = Some(port.clone());
        if let Some(node) = node {
            lowering.graph.nodes[node.0].name = Some(port.clone());
        }
        lowering
            .graph
            .set_output(value)
            .map_err(|e| BurnError::Graph(e.to_string()))?;
    }
    lowering
        .graph
        .validate()
        .map_err(|e| BurnError::Graph(e.to_string()))?;
    let mut report = CaptureReport {
        constants: lowering.constants,
        ..CaptureReport::default()
    };
    for (paths, param_id, shape, value) in lowering.parameters {
        let dtype = value.map_or(DType::Float32, |v| {
            lowering.graph.values[v.0].tensor.dtype.clone()
        });
        let entry = ParameterEntry {
            paths,
            param_id,
            shape,
            dtype,
            value,
        };
        if value.is_some() {
            report.parameters.push(entry);
        } else {
            report.unused.push(entry);
        }
    }
    report
        .parameters
        .sort_by_key(|entry| entry.value.map(|v| v.0));
    Ok(Captured {
        graph: lowering.graph,
        report,
    })
}
