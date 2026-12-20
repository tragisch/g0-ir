//! External `nm_lib` backend plugin and optional C-API session adapter for G0-IR.

use g0_ir::backends::{prepare, prepare_unoptimized};
use g0_ir::serialization::json;
use g0_ir::{
    Backend, BackendError, BackendOutput, Capabilities, EmitOptions, ExecutionPlan, Graph,
};

#[cfg(feature = "ffi")]
pub mod session;

const BACKEND: &str = "nm_lib";

/// Returns the `nm_lib` capability profile.
// links: DES-NMLIB-001
// satisfies: REQ-NMLIB-001
pub fn capabilities() -> Capabilities {
    Capabilities::from_profile_json_for(include_str!("nm_lib.profile.json"), BACKEND)
        .expect("the committed nm_lib profile is valid")
}

/// Optimizes and capability-checks a graph against the `nm_lib` profile.
// links: DES-CAP-003
// satisfies: REQ-CAP-010
pub fn prepare_nm_lib(graph: &Graph) -> Result<ExecutionPlan, BackendError> {
    check_static(graph)?;
    prepare(graph, &capabilities())
}

fn check_static(graph: &Graph) -> Result<(), BackendError> {
    if !graph.state.is_empty() {
        return Err(BackendError::Other {
            backend: BACKEND.into(),
            message: "stateful graphs are not supported".into(),
        });
    }
    Ok(())
}

/// External backend `g0-ir-nm_lib`: validates and optimizes a graph against
/// the `nm_lib` capability profile and emits canonical G0-IR JSON.
#[derive(Clone, Copy, Debug, Default)]
pub struct NmLibBackend;

impl Backend for NmLibBackend {
    fn name(&self) -> &str {
        BACKEND
    }

    fn description(&self) -> &str {
        "check against the nm_lib profile, emit the optimized G0-IR JSON"
    }

    fn capabilities(&self) -> Capabilities {
        capabilities()
    }

    // links: DES-NMLIB-002
    // satisfies: REQ-NMLIB-002
    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        check_static(graph)?;
        if options.weights_dir.is_some() {
            return Err(BackendError::Other {
                backend: BACKEND.into(),
                message: "nm_lib resolves external weights itself; --weights is not used"
                    .to_string(),
            });
        }
        if let Some(argument) = options.args.first() {
            return Err(BackendError::Other {
                backend: BACKEND.into(),
                message: format!("unexpected argument `{argument}`"),
            });
        }
        let plan = if options.no_optimize {
            prepare_unoptimized(graph, &capabilities())?
        } else {
            prepare(graph, &capabilities())?
        };
        Ok(BackendOutput::Text(json::to_json(plan.graph())))
    }
}
