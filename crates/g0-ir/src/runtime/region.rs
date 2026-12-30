//! Typed If and While regions over concrete graphs (runtime version 3).
//!
//! A region declares typed inputs, runs its steps in order and returns named
//! outputs. Steps read only names defined earlier in the same region, so a
//! nested region sees nothing but its own inputs: every capture is explicit.

use std::collections::BTreeMap;

use crate::{DType, Graph, JsonError, ReferenceExecutor, RuntimeTensor, TensorData, TensorValue};

/// The dtype and fixed shape of a value at a region boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RegionType {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl RegionType {
    pub fn new(dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            dtype,
            shape: shape.into(),
        }
    }

    fn scalar_bool() -> Self {
        Self::new(DType::Bool, [])
    }

    fn describe(&self) -> String {
        format!("{} {:?}", self.dtype.as_str(), self.shape)
    }
}

/// A named, typed region input.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionPort {
    pub name: String,
    pub ty: RegionType,
}

impl RegionPort {
    pub fn new(name: impl Into<String>, ty: RegionType) -> Self {
        Self {
            name: name.into(),
            ty,
        }
    }
}

/// Typed inputs, ordered steps and named outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub inputs: Vec<RegionPort>,
    pub steps: Vec<RegionStep>,
    pub outputs: Vec<String>,
}

/// One step of a region. `inputs` and `outputs` are names of the enclosing
/// region; each output name is defined by this step.
#[derive(Clone, Debug, PartialEq)]
pub enum RegionStep {
    /// A concrete graph; names bind its inputs and outputs in order.
    Graph {
        graph: Graph,
        inputs: Vec<String>,
        outputs: Vec<String>,
    },
    /// Runs `then_region` if `condition` (scalar `bool`) is true, else
    /// `else_region`, with `inputs` as the branch inputs.
    If {
        condition: String,
        inputs: Vec<String>,
        then_region: Region,
        else_region: Region,
        outputs: Vec<String>,
    },
    /// Starting from `inputs`, runs `body` while `condition` returns true.
    /// Both take the carry; `body` returns the next carry.
    While {
        inputs: Vec<String>,
        condition: Region,
        body: Region,
        outputs: Vec<String>,
    },
}

/// A named region program.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionProgram {
    name: String,
    body: Region,
    output_types: Vec<RegionType>,
}

impl RegionProgram {
    /// Validate a program; errors name the region path.
    // links: DES-DYN-003
    // satisfies: REQ-DYN-008
    pub fn new(name: impl Into<String>, body: Region) -> Result<Self, String> {
        let output_types = check_region(&body, "body")?;
        Ok(Self {
            name: name.into(),
            body,
            output_types,
        })
    }

    pub fn from_json(input: &str) -> Result<Self, JsonError> {
        crate::serialization::json::read_region_program(input)
    }

    /// The canonical runtime version 3 document.
    pub fn to_json(&self) -> String {
        crate::serialization::json::write_region_program(self)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn body(&self) -> &Region {
        &self.body
    }

    pub fn output_types(&self) -> &[RegionType] {
        &self.output_types
    }
}

const DTYPES: [DType; 3] = [DType::Float32, DType::Int64, DType::Bool];

fn define(
    scope: &mut BTreeMap<String, RegionType>,
    name: &str,
    ty: RegionType,
    path: &str,
) -> Result<(), String> {
    if name.is_empty() {
        return Err(format!("{path}: empty name"));
    }
    if scope.insert(name.to_string(), ty).is_some() {
        return Err(format!("{path}: `{name}` is defined twice"));
    }
    Ok(())
}

fn lookup(
    scope: &BTreeMap<String, RegionType>,
    names: &[String],
    path: &str,
) -> Result<Vec<RegionType>, String> {
    names
        .iter()
        .map(|name| {
            scope.get(name).cloned().ok_or_else(|| {
                format!("{path}: `{name}` is not defined in this region (captures must be region inputs)")
            })
        })
        .collect()
}

fn input_types(region: &Region) -> Vec<RegionType> {
    region.inputs.iter().map(|port| port.ty.clone()).collect()
}

fn same(
    expected: &[RegionType],
    actual: &[RegionType],
    what: &str,
    path: &str,
) -> Result<(), String> {
    if expected != actual {
        let list = |types: &[RegionType]| {
            types
                .iter()
                .map(RegionType::describe)
                .collect::<Vec<_>>()
                .join(", ")
        };
        return Err(format!(
            "{path}: {what} [{}] do not match [{}]",
            list(actual),
            list(expected)
        ));
    }
    Ok(())
}

/// Check a region and return its output types.
fn check_region(region: &Region, path: &str) -> Result<Vec<RegionType>, String> {
    let mut scope = BTreeMap::new();
    for port in &region.inputs {
        if !DTYPES.contains(&port.ty.dtype) {
            return Err(format!(
                "{path}: input `{}` has unsupported dtype {}",
                port.name,
                port.ty.dtype.as_str()
            ));
        }
        crate::graph::checked_element_count(&port.ty.shape)
            .ok_or_else(|| format!("{path}: input `{}` size overflows", port.name))?;
        define(&mut scope, &port.name, port.ty.clone(), path)?;
    }
    for (index, step) in region.steps.iter().enumerate() {
        let path = format!("{path}.steps[{index}]");
        let (inputs, outputs) = match step {
            RegionStep::Graph {
                inputs, outputs, ..
            }
            | RegionStep::If {
                inputs, outputs, ..
            }
            | RegionStep::While {
                inputs, outputs, ..
            } => (inputs, outputs),
        };
        let types = lookup(&scope, inputs, &path)?;
        let results = match step {
            RegionStep::Graph { graph, .. } => check_graph(graph, &types, outputs.len(), &path)?,
            RegionStep::If {
                condition,
                then_region,
                else_region,
                ..
            } => {
                let condition = lookup(&scope, std::slice::from_ref(condition), &path)?;
                same(
                    &[RegionType::scalar_bool()],
                    &condition,
                    "condition type",
                    &path,
                )?;
                let then_path = format!("{path}.then");
                let else_path = format!("{path}.else");
                same(
                    &input_types(then_region),
                    &types,
                    "branch inputs",
                    &then_path,
                )?;
                same(
                    &input_types(else_region),
                    &types,
                    "branch inputs",
                    &else_path,
                )?;
                let then_out = check_region(then_region, &then_path)?;
                let else_out = check_region(else_region, &else_path)?;
                same(&then_out, &else_out, "else results", &else_path)?;
                then_out
            }
            RegionStep::While {
                condition, body, ..
            } => {
                let condition_path = format!("{path}.condition");
                let body_path = format!("{path}.body");
                same(
                    &input_types(condition),
                    &types,
                    "condition inputs",
                    &condition_path,
                )?;
                same(&input_types(body), &types, "body inputs", &body_path)?;
                let decision = check_region(condition, &condition_path)?;
                same(
                    &[RegionType::scalar_bool()],
                    &decision,
                    "condition results",
                    &condition_path,
                )?;
                let next = check_region(body, &body_path)?;
                same(&types, &next, "next carry", &body_path)?;
                next
            }
        };
        if results.len() != outputs.len() {
            return Err(format!(
                "{path}: {} output names for {} results",
                outputs.len(),
                results.len()
            ));
        }
        for (name, ty) in outputs.iter().zip(results) {
            define(&mut scope, name, ty, &path)?;
        }
    }
    lookup(&scope, &region.outputs, &format!("{path}.outputs"))
}

fn check_graph(
    graph: &Graph,
    types: &[RegionType],
    outputs: usize,
    path: &str,
) -> Result<Vec<RegionType>, String> {
    graph
        .validate()
        .map_err(|error| format!("{path}: {error}"))?;
    if !graph.state.is_empty() {
        return Err(format!("{path}: graphs in regions have no StatePair"));
    }
    if graph.values.iter().any(|value| {
        value.tensor.quantization.is_some() || matches!(value.data, Some(TensorData::External(_)))
    }) {
        return Err(format!(
            "{path}: graphs in regions use unquantized tensors and inline weights"
        ));
    }
    let port = |id: crate::ValueId| {
        let tensor = &graph.values[id.0].tensor;
        RegionType::new(tensor.dtype.clone(), tensor.shape.clone())
    };
    let expected: Vec<_> = graph.inputs.iter().map(|&id| port(id)).collect();
    same(&expected, types, "graph inputs", path)?;
    let results: Vec<_> = graph.outputs.iter().map(|&id| port(id)).collect();
    if results.len() != outputs {
        return Err(format!(
            "{path}: {outputs} output names for {} graph outputs",
            results.len()
        ));
    }
    if let Some(ty) = results.iter().find(|ty| !DTYPES.contains(&ty.dtype)) {
        return Err(format!(
            "{path}: graph output dtype {} is unsupported",
            ty.dtype.as_str()
        ));
    }
    Ok(results)
}

/// Graph runs and While iterations of one invocation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RegionCounts {
    pub graph_runs: usize,
    pub iterations: usize,
}

enum Prepared {
    Graph(Box<ReferenceExecutor>, Vec<RegionType>),
    If(Box<PreparedRegion>, Box<PreparedRegion>),
    While(Box<PreparedRegion>, Box<PreparedRegion>),
}

struct PreparedRegion {
    steps: Vec<Prepared>,
}

fn prepare(region: &Region) -> Result<PreparedRegion, String> {
    let steps = region
        .steps
        .iter()
        .map(|step| {
            Ok(match step {
                RegionStep::Graph { graph, .. } => {
                    let outputs = graph
                        .outputs
                        .iter()
                        .map(|id| {
                            let tensor = &graph.values[id.0].tensor;
                            RegionType::new(tensor.dtype.clone(), tensor.shape.clone())
                        })
                        .collect();
                    let executor =
                        ReferenceExecutor::new(graph.clone()).map_err(|e| e.to_string())?;
                    Prepared::Graph(Box::new(executor), outputs)
                }
                RegionStep::If {
                    then_region,
                    else_region,
                    ..
                } => Prepared::If(
                    Box::new(prepare(then_region)?),
                    Box::new(prepare(else_region)?),
                ),
                RegionStep::While {
                    condition, body, ..
                } => Prepared::While(Box::new(prepare(condition)?), Box::new(prepare(body)?)),
            })
        })
        .collect::<Result<_, String>>()?;
    Ok(PreparedRegion { steps })
}

/// Every graph of a program, prepared once.
pub struct RegionSession {
    program: RegionProgram,
    prepared: PreparedRegion,
}

struct Invocation {
    budget: usize,
    counts: RegionCounts,
}

impl RegionSession {
    pub fn new(program: RegionProgram) -> Result<Self, String> {
        let prepared = prepare(&program.body)?;
        Ok(Self { program, prepared })
    }

    pub fn program(&self) -> &RegionProgram {
        &self.program
    }

    /// Run the program. `budget` bounds the While iterations of this
    /// invocation, nested ones included. The caller's tensors are never
    /// modified, and a failure leaves the session usable.
    pub fn execute(
        &self,
        inputs: &[RuntimeTensor],
        budget: usize,
    ) -> Result<Vec<RuntimeTensor>, String> {
        self.execute_counted(inputs, budget)
            .map(|(outputs, _)| outputs)
    }

    // links: DES-DYN-003
    // satisfies: REQ-DYN-008
    // satisfies: REQ-DYN-017
    pub fn execute_counted(
        &self,
        inputs: &[RuntimeTensor],
        budget: usize,
    ) -> Result<(Vec<RuntimeTensor>, RegionCounts), String> {
        let body = &self.program.body;
        if inputs.len() != body.inputs.len() {
            return Err(format!(
                "region program expects {} inputs, got {}",
                body.inputs.len(),
                inputs.len()
            ));
        }
        for (port, input) in body.inputs.iter().zip(inputs) {
            let matches = input.dtype == port.ty.dtype
                && input.shape == port.ty.shape
                && input.value.len() == port.ty.shape.iter().product::<usize>()
                && matches!(
                    (&input.dtype, &input.value),
                    (DType::Float32, TensorValue::F32(_))
                        | (DType::Int64, TensorValue::I64(_))
                        | (DType::Bool, TensorValue::Bool(_))
                );
            if !matches {
                return Err(format!(
                    "input `{}` does not match {}",
                    port.name,
                    port.ty.describe()
                ));
            }
        }
        let mut invocation = Invocation {
            budget,
            counts: RegionCounts::default(),
        };
        let outputs = run(
            body,
            &self.prepared,
            inputs.to_vec(),
            &mut invocation,
            "body",
        )?;
        Ok((outputs, invocation.counts))
    }
}

fn run(
    region: &Region,
    prepared: &PreparedRegion,
    inputs: Vec<RuntimeTensor>,
    invocation: &mut Invocation,
    path: &str,
) -> Result<Vec<RuntimeTensor>, String> {
    let mut scope: BTreeMap<&str, RuntimeTensor> = region
        .inputs
        .iter()
        .map(|port| port.name.as_str())
        .zip(inputs)
        .collect();
    for (index, (step, prepared)) in region.steps.iter().zip(&prepared.steps).enumerate() {
        let path = format!("{path}.steps[{index}]");
        let take =
            |scope: &BTreeMap<&str, RuntimeTensor>, names: &[String]| -> Vec<RuntimeTensor> {
                names
                    .iter()
                    .map(|name| scope[name.as_str()].clone())
                    .collect()
            };
        let (results, outputs) = match (step, prepared) {
            (
                RegionStep::Graph {
                    inputs, outputs, ..
                },
                Prepared::Graph(executor, types),
            ) => {
                let values: Vec<_> = inputs
                    .iter()
                    .map(|name| scope[name.as_str()].value.clone())
                    .collect();
                invocation.counts.graph_runs += 1;
                let results = executor
                    .execute_typed_outputs_positional(&values)
                    .map_err(|e| format!("{path}: {e}"))?;
                let results = results
                    .into_iter()
                    .zip(types)
                    .map(|(value, ty)| RuntimeTensor {
                        dtype: ty.dtype.clone(),
                        shape: ty.shape.clone(),
                        value,
                    })
                    .collect();
                (results, outputs)
            }
            (
                RegionStep::If {
                    condition,
                    inputs,
                    then_region,
                    else_region,
                    outputs,
                },
                Prepared::If(then_prepared, else_prepared),
            ) => {
                let TensorValue::Bool(flag) = &scope[condition.as_str()].value else {
                    unreachable!("validated condition");
                };
                let branch_inputs = take(&scope, inputs);
                let results = if flag[0] {
                    run(
                        then_region,
                        then_prepared,
                        branch_inputs,
                        invocation,
                        &format!("{path}.then"),
                    )?
                } else {
                    run(
                        else_region,
                        else_prepared,
                        branch_inputs,
                        invocation,
                        &format!("{path}.else"),
                    )?
                };
                (results, outputs)
            }
            (
                RegionStep::While {
                    inputs,
                    condition,
                    body,
                    outputs,
                },
                Prepared::While(condition_prepared, body_prepared),
            ) => {
                let mut carry = take(&scope, inputs);
                let condition_path = format!("{path}.condition");
                let body_path = format!("{path}.body");
                loop {
                    let decision = run(
                        condition,
                        condition_prepared,
                        carry.clone(),
                        invocation,
                        &condition_path,
                    )?;
                    let TensorValue::Bool(flag) = &decision[0].value else {
                        unreachable!("validated condition");
                    };
                    if !flag[0] {
                        break;
                    }
                    if invocation.counts.iterations == invocation.budget {
                        return Err(format!(
                            "{path}: region iteration budget {} exhausted",
                            invocation.budget
                        ));
                    }
                    invocation.counts.iterations += 1;
                    carry = run(body, body_prepared, carry, invocation, &body_path)?;
                }
                (carry, outputs)
            }
            _ => unreachable!("prepared from the same region"),
        };
        for (name, value) in outputs.iter().zip(results) {
            scope.insert(name.as_str(), value);
        }
    }
    Ok(region
        .outputs
        .iter()
        .map(|name| scope[name.as_str()].clone())
        .collect())
}
