//! Run repeated inputs through one prepared Metal session. A runtime version 1
//! model runs every invocation, whatever its shapes, in one runtime session.
//! A runtime version 2 Scan program runs its body once per step and needs an
//! explicit `--budget`.

#[cfg(target_os = "macos")]
use g0_ir::{DType, EmitOptions, RuntimeTensor, TensorValue};
#[cfg(target_os = "macos")]
use g0_ir_cubecl::{CubeClRuntimeSession, CubeClScanSession, CubeClSession};
#[cfg(target_os = "macos")]
use serde_json::{json, Value};

#[cfg(target_os = "macos")]
fn parse_tensor(value: &Value) -> Result<RuntimeTensor, Box<dyn std::error::Error>> {
    if value.get("dtype").and_then(Value::as_str) != Some("float32") {
        return Err("input dtype must be float32".into());
    }
    let shape: Vec<usize> =
        serde_json::from_value(value.get("shape").ok_or("missing input shape")?.clone())?;
    let data: Vec<f32> =
        serde_json::from_value(value.get("data").ok_or("missing input data")?.clone())?;
    if data.iter().any(|v| !v.is_finite()) {
        return Err("runner requires finite FP32 input data".into());
    }
    Ok(RuntimeTensor {
        dtype: DType::Float32,
        shape,
        value: TensorValue::F32(data),
    })
}

/// One concrete graph, or one runtime model for all shapes of the input file.
#[cfg(target_os = "macos")]
enum Session {
    Concrete(CubeClSession),
    Runtime(CubeClRuntimeSession),
    Scan(CubeClScanSession, usize),
}

#[cfg(target_os = "macos")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let graph_path = args.next().ok_or(
        "usage: g0-ir-cubecl-run GRAPH --inputs INPUTS [--weights DIR] [--device-index INDEX] [--budget STEPS] [--no-optimize]",
    )?;
    let mut input_path = None;
    let mut weights = None;
    let mut device = None;
    let mut budget = None;
    let mut no_optimize = false;
    while let Some(flag) = args.next() {
        if flag == "--no-optimize" && !no_optimize {
            no_optimize = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--inputs" if input_path.is_none() => input_path = Some(value),
            "--weights" if weights.is_none() => weights = Some(value),
            "--device-index" if device.is_none() => device = Some(value.parse::<u16>()?),
            "--budget" if budget.is_none() => budget = Some(value.parse::<usize>()?),
            _ => return Err(format!("invalid or repeated argument {flag}").into()),
        }
    }
    let text = std::fs::read_to_string(graph_path)?;
    let graph = match g0_ir::serialization::json::from_json(&text) {
        Ok(graph) => Some(graph),
        Err(g0_ir::serialization::json::JsonError::RuntimeModel) => None,
        Err(error) => return Err(error.into()),
    };
    // A runtime model is read before the inputs.
    let scan = graph.is_none()
        && serde_json::from_str::<Value>(&text)?
            .get("runtime_version")
            .and_then(Value::as_i64)
            == Some(2);
    let model = match graph {
        Some(_) => None,
        None if scan => None,
        None => Some(g0_ir::RuntimeGraph::from_json(&text)?),
    };
    let scan = if scan {
        let budget = budget.ok_or("Scan programs require --budget")?;
        Some((g0_ir::ScanModel::from_json(&text)?, budget))
    } else if budget.is_some() {
        return Err("--budget applies only to Scan programs".into());
    } else {
        None
    };
    let document: Value = serde_json::from_reader(std::fs::File::open(
        input_path.ok_or("--inputs is required")?,
    )?)?;
    let invocations = document
        .as_array()
        .ok_or("inputs must be an array of invocations")?;
    if invocations.is_empty() {
        return Err("at least one invocation is required".into());
    }
    // Parse the entire input file before initializing Metal.
    let inputs = invocations
        .iter()
        .map(|invocation| {
            invocation
                .as_array()
                .ok_or("invocation must be an array of ordered tensors")?
                .iter()
                .map(parse_tensor)
                .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut options = EmitOptions::new().with_no_optimize(no_optimize);
    if let Some(directory) = weights {
        options = options.with_weights_dir(directory);
    }
    let device = device.unwrap_or(0);
    let mut session = match (graph, model, scan) {
        (Some(graph), _, _) => {
            Session::Concrete(CubeClSession::prepare_prepared(&graph, &options, device)?)
        }
        (None, Some(model), _) => {
            Session::Runtime(CubeClRuntimeSession::new(model, &options, device)?)
        }
        (None, None, Some((model, budget))) => {
            Session::Scan(CubeClScanSession::new(model, &options, device)?, budget)
        }
        (None, None, None) => unreachable!("runtime model was read"),
    };
    let mut results = Vec::new();
    for input in inputs {
        let mut tensors = Vec::new();
        let outputs = match &mut session {
            Session::Concrete(session) => session.execute(&input)?,
            Session::Runtime(session) => session.execute(&input)?,
            Session::Scan(session, budget) => session.execute(&input, *budget)?,
        };
        for output in outputs {
            let data = output.value.as_f32().expect("FP32 session");
            if data.iter().any(|v| !v.is_finite()) {
                return Err(
                    "runner cannot serialize nonfinite outputs; use the typed session API".into(),
                );
            }
            tensors.push(json!({"dtype":"float32","shape":output.shape,"data":data}));
        }
        results.push(tensors);
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("native Metal requires macOS".into())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("cubecl-run: {error}");
        std::process::exit(1);
    }
}
