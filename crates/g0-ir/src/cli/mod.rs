//! The `g0-ir` command line.
//!
//! Built-in commands (`check`, `dot`, `vex`, `json`, `optimize`) and backends
//! ([`crate::backends::builtin`]) are dispatched by name. A custom binary adds
//! its own backends with [`run_with`]. Any other command `g0-ir foo` runs the
//! program `g0-ir-foo` found next to the `g0-ir` executable or on `PATH`
//! (see [`crate::plugin`] and `docs/specifications/plugin-protocol.md`); `g0-ir import foo` runs
//! the frontend `g0-ir-import-foo`.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::backends::{self, Backend, BackendOutput, Capabilities, EmitOptions};
use crate::emitters::{dot, vex};
use crate::optimizer;
use crate::plugin::{PROTOCOL_ENV, PROTOCOL_VERSION};
use crate::runtime::{ReferenceExecutor, TensorValue};
use crate::serialization::json::{self, FORMAT_VERSION};
use crate::types::DType;
use crate::validation::format_validation_error;
use crate::weights::{self, FileWeightResolver};

/// Runs the command line with the built-in backends and returns the exit code.
pub fn run() -> i32 {
    run_with(&[])
}

/// Like [`run`], with `backends` in addition to the built-in ones. A backend
/// whose name matches a built-in one replaces it.
// links: DES-CLI-001
// satisfies: REQ-CLI-001
pub fn run_with(backends: &[&dyn Backend]) -> i32 {
    let args = env::args().skip(1).collect::<Vec<_>>();
    match run_args(&args, backends, |path| {
        fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))
    }) {
        Ok(output) => {
            print!("{output}");
            0
        }
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}

/// Runs `args` (without the program name) with the built-in backends, reading
/// graph files through `load`, and returns what would go to standard output.
pub fn run_with_loader<F>(args: &[String], load: F) -> Result<String, String>
where
    F: FnMut(&str) -> Result<String, String>,
{
    run_args(args, &[], load)
}

/// Like [`run_with_loader`], with `backends` in addition to the built-in ones.
// links: DES-CLI-001
// links: DES-PLG-001
// satisfies: REQ-CLI-001
// satisfies: REQ-CLI-002
// satisfies: REQ-CLI-003
// satisfies: REQ-CLI-006
// satisfies: REQ-PLG-002
// satisfies: REQ-PLG-003
pub fn run_args<F>(
    args: &[String],
    backends: &[&dyn Backend],
    mut load: F,
) -> Result<String, String>
where
    F: FnMut(&str) -> Result<String, String>,
{
    let registry = Registry::new(backends);
    let Some(command) = args.first() else {
        return Err(registry.usage());
    };
    if matches!(command.as_str(), "help" | "--help" | "-h") && args.len() == 1 {
        return Ok(registry.usage());
    }
    match command.as_str() {
        "capabilities" => {
            let [_, name] = args else {
                return Err(registry.usage());
            };
            return match registry.backend(name) {
                Some(backend) => Ok(backend.capabilities().to_profile_json()),
                None => {
                    let program = find_plugin(&registry, name, "")?;
                    Ok(plugin_capabilities(&program)?.to_profile_json())
                }
            };
        }
        "import" => {
            let Some(name) = args.get(1) else {
                return Err(registry.usage());
            };
            let program = find_plugin(&registry, name, "import-")?;
            return run_frontend(&program, &args[2..]);
        }
        "weights" => {
            let [_, path] = args else {
                return Err(registry.usage());
            };
            if path.starts_with('-') {
                return Err(registry.usage());
            }
            return format_weight_package(path);
        }
        _ => {}
    }

    let Some(path) = args.get(1).filter(|path| !path.starts_with('-')) else {
        return Err(registry.usage());
    };
    let mut options =
        parse_options(&args[2..]).map_err(|error| format!("{error}\n\n{}", registry.usage()))?;
    let context = |message: &str| format!("{command} {path}: {message}");
    if !options.shapes.is_empty() && !matches!(command.as_str(), "run" | "check" | "json") {
        return Err(context(
            "--shape is only supported with runtime run, check or json",
        ));
    }

    if command == "vex" {
        let out = options
            .out
            .take()
            .ok_or_else(|| context("pass --out <file.vex>"))?;
        if !options.is_empty() {
            return Err(registry.usage());
        }
        let document = load(path)?;
        let graph = match json::from_json_with_dimensions(&document, &options.dims) {
            Ok(graph) => graph,
            Err(error) => return Err(context(&error.to_string())),
        };
        let bytes = vex::to_vex(&graph).map_err(|error| context(&error))?;
        fs::write(&out, bytes).map_err(|error| format!("{}: {error}", out.display()))?;
        return Ok(String::new());
    }

    if matches!(command.as_str(), "check" | "dot" | "json" | "optimize") {
        if !options.is_empty() {
            return Err(registry.usage());
        }
        let document = load(path)?;
        let graph = match json::from_json_with_dimensions(&document, &options.dims) {
            Ok(graph) if options.shapes.is_empty() => graph,
            Ok(_) => return Err(context("--shape requires a runtime model")),
            Err(json::JsonError::RuntimeModel) if matches!(command.as_str(), "check" | "json") => {
                if json::runtime_version(&document).map_err(|e| context(&e.to_string()))? == 3 {
                    let program = crate::RegionProgram::from_json(&document)
                        .map_err(|e| context(&e.to_string()))?;
                    if !options.dims.is_empty() || !options.shapes.is_empty() {
                        return Err(context("region programs declare fixed input shapes"));
                    }
                    return Ok(if command == "check" {
                        "ok\n".into()
                    } else {
                        program.to_json()
                    });
                }
                if json::runtime_version(&document).map_err(|e| context(&e.to_string()))? == 2 {
                    let model = crate::ScanModel::from_json(&document)
                        .map_err(|e| context(&e.to_string()))?;
                    if !options.dims.is_empty() || command == "json" && !options.shapes.is_empty() {
                        return Err(context(
                            "Scan programs retain their regions; use check --shape or run",
                        ));
                    }
                    if !options.shapes.is_empty() {
                        let shapes = reference::scan_input_shapes(&model, &options)
                            .map_err(|e| context(&e))?;
                        model
                            .check_shapes(&shapes, reference::SCAN_BUDGET)
                            .map_err(|e| context(&e))?;
                    }
                    return Ok(if command == "check" {
                        "ok\n".into()
                    } else {
                        document
                    });
                }
                let model = crate::RuntimeGraph::from_json(&document)
                    .map_err(|e| context(&e.to_string()))?;
                if options.shapes.is_empty() {
                    if !options.dims.is_empty() {
                        return Err(context("runtime models use --shape instead of --dim"));
                    }
                    return Ok(if command == "check" {
                        "ok\n".to_string()
                    } else {
                        document
                    });
                }
                let shapes =
                    reference::runtime_input_shapes(&model, &options).map_err(|e| context(&e))?;
                model
                    .specialize(&shapes)
                    .map_err(|e| context(&e.to_string()))?
            }
            Err(error) => return Err(context(&error.to_string())),
        };
        let validate = |graph: &crate::graph::Graph| {
            graph
                .validate()
                .map_err(|error| context(&format_validation_error(graph, &error)))
        };
        return match command.as_str() {
            "check" => validate(&graph).map(|()| "ok\n".to_string()),
            "dot" => validate(&graph).map(|()| dot::to_dot(&graph)),
            "json" => Ok(json::to_json(&graph)),
            _ => optimizer::optimize(&graph)
                .map(|optimized| json::to_json(&optimized))
                .map_err(|error| context(&error.to_string())),
        };
    }

    if command == "run" {
        if options.out.is_some() || !options.emit.args.is_empty() {
            return Err(registry.usage());
        }
        let document = load(path)?;
        let graph = match json::from_json_with_dimensions(&document, &options.dims) {
            Ok(graph) if options.shapes.is_empty() => graph,
            Ok(_) => return Err(context("--shape requires a runtime model")),
            Err(json::JsonError::RuntimeModel) => {
                let version =
                    json::runtime_version(&document).map_err(|e| context(&e.to_string()))?;
                if version == 3 {
                    let program = crate::RegionProgram::from_json(&document)
                        .map_err(|e| context(&e.to_string()))?;
                    return reference::run_region_executor(program, &options)
                        .map_err(|e| context(&e));
                }
                if version == 2 {
                    let model = crate::ScanModel::from_json(&document)
                        .map_err(|e| context(&e.to_string()))?;
                    return reference::run_scan_executor(model, &options).map_err(|e| context(&e));
                }
                let model = crate::RuntimeGraph::from_json(&document)
                    .map_err(|e| context(&e.to_string()))?;
                return reference::run_runtime_executor(path, model, &options)
                    .map_err(|e| context(&e));
            }
            Err(error) => return Err(context(&error.to_string())),
        };
        return run_reference_executor(path, graph, &options).map_err(|error| context(&error));
    }

    if !options.inputs.is_empty() {
        return Err(format!(
            "--input is only supported with `g0-ir run`\n\n{}",
            registry.usage()
        ));
    }

    if let Some(backend) = registry.backend(command) {
        let document = load(path)?;
        let graph = match json::from_json_with_dimensions(&document, &options.dims) {
            Ok(graph) => graph,
            Err(json::JsonError::RuntimeModel)
                if command == "rust"
                    && !backends.iter().any(|backend| backend.name() == "rust")
                    && backend.capabilities().runtime_versions.contains(&2)
                    && json::runtime_version(&document).map_err(|e| context(&e.to_string()))?
                        == 2 =>
            {
                if !options.dims.is_empty() {
                    return Err(context("Scan programs use invocation shapes"));
                }
                let model =
                    crate::ScanModel::from_json(&document).map_err(|e| context(&e.to_string()))?;
                let source = crate::backends::rust::emit_scan(model, &options.emit)
                    .map_err(|e| context(&e))?;
                return deliver(BackendOutput::Text(source), options.out.as_deref())
                    .map_err(|e| context(&e));
            }
            Err(error) => return Err(context(&error.to_string())),
        };
        let output = backend
            .emit(&graph, &options.emit)
            .map_err(|error| context(&error.to_string()))?;
        return deliver(output, options.out.as_deref()).map_err(|error| context(&error));
    }

    let program = find_plugin(&registry, command, "")?;
    let capabilities = plugin_capabilities(&program)?;
    if !capabilities.supports_format_version(FORMAT_VERSION) {
        return Err(format!(
            "{}: reads G0-IR JSON format_version {:?}, g0-ir writes {FORMAT_VERSION}",
            program.display(),
            capabilities.format_versions
        ));
    }
    let document = load(path)?;
    let graph = match json::from_json_with_dimensions(&document, &options.dims) {
        Ok(graph) => graph,
        Err(json::JsonError::RuntimeModel) => {
            if json::runtime_version(&document).map_err(|e| context(&e.to_string()))? == 2 {
                if !capabilities.runtime_versions.contains(&2) {
                    return Err(context("backend does not support Scan runtime_version 2"));
                }
                if !options.dims.is_empty() {
                    return Err(context("Scan programs use invocation shapes"));
                }
                let model =
                    crate::ScanModel::from_json(&document).map_err(|e| context(&e.to_string()))?;
                capabilities
                    .check(&model.body)
                    .map_err(|e| context(&e.to_string()))?;
                return invoke_backend(&program, &options, document);
            }
            if !capabilities.runtime_versions.contains(&1) {
                return Err(context("backend does not support runtime_version 1; explicitly specialize with g0-ir json --shape"));
            }
            if !options.dims.is_empty() {
                return Err(context(
                    "runtime models use --shape for explicit specialization",
                ));
            }
            let model =
                crate::RuntimeGraph::from_json(&document).map_err(|e| context(&e.to_string()))?;
            // Static shape rules cannot be applied to unresolved placeholders.
            // Runtime-aware plugins remain authoritative for their dynamic rules.
            capabilities
                .check_runtime(&model)
                .map_err(|e| context(&e.to_string()))?;
            return invoke_backend(&program, &options, document);
        }
        Err(error) => return Err(context(&error.to_string())),
    };
    graph
        .validate()
        .map_err(|error| context(&format_validation_error(&graph, &error)))?;
    let graph = if options.emit.no_optimize {
        graph
    } else {
        optimizer::optimize(&graph).map_err(|error| context(&error.to_string()))?
    };
    // Keep references that the plugin can consume; inline unsupported storage
    // for static emitters while still validating every referenced package.
    let graph = match &options.emit.weights_dir {
        Some(directory) => crate::backends::inline_selected_external_weights(
            &graph,
            &FileWeightResolver::new(directory),
            command.as_str(),
            |id| {
                let Some(crate::TensorData::External(reference)) = &graph.values[id.0].data else {
                    return false;
                };
                !capabilities.supports_external_weights
                    || !capabilities
                        .external_storage_dtypes
                        .contains(&reference.storage_dtype)
            },
        )
        .map_err(|error| context(&error.to_string()))?,
        None => graph,
    };
    capabilities
        .check_validated(&graph)
        .map_err(|error| context(&error.to_string()))?;

    invoke_backend(&program, &options, json::to_json(&graph))
}

fn invoke_backend(program: &Path, options: &Options, document: String) -> Result<String, String> {
    let mut plugin_args = Vec::<OsString>::new();
    if let Some(directory) = &options.emit.weights_dir {
        plugin_args.extend(["--weights".into(), directory.into()]);
    }
    if let Some(directory) = &options.out {
        plugin_args.extend(["--out".into(), directory.into()]);
    }
    if options.emit.no_optimize {
        plugin_args.push("--no-optimize".into());
    }
    if !options.emit.args.is_empty() {
        plugin_args.push("--".into());
        plugin_args.extend(options.emit.args.iter().map(OsString::from));
    }
    let stdout = run_program(program, &plugin_args, Some(document))?;
    String::from_utf8(stdout).map_err(|_| format!("{}: output is not UTF-8", program.display()))
}

mod options;
mod output;
mod reference;
mod transport;

pub(crate) use options::parse_options;
use options::Options;
pub(crate) use output::deliver;
use output::format_weight_package;
use reference::run_reference_executor;
use transport::{find_plugin, plugin_capabilities, run_frontend, run_program};

struct Registry<'a> {
    backends: Vec<&'a dyn Backend>,
}

impl<'a> Registry<'a> {
    // links: DES-CLI-001
    // satisfies: REQ-CLI-006
    fn new(extra: &[&'a dyn Backend]) -> Self {
        let mut backends = extra.to_vec();
        for builtin in backends::builtin() {
            if !backends
                .iter()
                .any(|backend| backend.name() == builtin.name())
            {
                backends.push(builtin);
            }
        }
        Self { backends }
    }

    fn backend(&self, name: &str) -> Option<&'a dyn Backend> {
        self.backends
            .iter()
            .copied()
            .find(|backend| backend.name() == name)
    }

    fn usage(&self) -> String {
        let mut commands = vec![
            ("check", "validate a G0-IR JSON file"),
            ("dot", "validate and emit Graphviz DOT"),
            ("json", "canonicalize G0-IR JSON"),
            ("optimize", "validate and optimize G0-IR JSON"),
            (
                "vex",
                "validate and write a VeX document with --out <file.vex>",
            ),
            ("run", "execute a G0-IR JSON file on the reference executor"),
            ("weights", "inspect and verify a .girw weight package"),
        ];
        for backend in &self.backends {
            commands.push((backend.name(), backend.description()));
        }
        commands.sort_by_key(|(name, _)| *name);
        commands.extend([
            ("capabilities", "print a backend's capability profile"),
            (
                "import",
                "run g0-ir-import-<frontend> and canonicalize its JSON",
            ),
            (
                "<other>",
                "run the external backend g0-ir-<other> from PATH",
            ),
            ("help", "show this help"),
        ]);
        let width = commands
            .iter()
            .map(|(name, _)| name.len())
            .max()
            .unwrap_or(0);
        let mut usage = String::from(
            "usage: g0-ir <command> <path.json> [options] [-- <args>...]\n\
             \x20      g0-ir weights <path.girw>\n\
             \x20      g0-ir capabilities <backend>\n\
             \x20      g0-ir import <frontend> [<args>...]\n\ncommands:\n",
        );
        for (name, description) in &commands {
            usage.push_str(&format!("  {name:width$}  {description}\n"));
        }
        usage.push_str(
            "\noptions:\n\
             \x20 --weights <dir>          resolve external .girw weights from <dir>\n\
             \x20 --input <name>=<v1,...>  override graph input values for `g0-ir run`\n\
             \x20 --dim <name>=<size>      bind a symbolic dimension of a graph template\n\
             \x20 --shape <name>=<d1,...>  bind a runtime input shape for run/check/json\n\
             \x20 --out <path>             VeX output file or backend output directory\n\
             \x20 --no-optimize            skip G0-IR's optimization passes\n\
             \x20 -- <args>...             pass the remaining arguments to the backend\n",
        );
        usage
    }
}
