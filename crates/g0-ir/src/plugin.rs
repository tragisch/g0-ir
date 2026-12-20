//! The external-backend protocol, from the backend's side.
//!
//! `g0-ir foo graph.json` runs the program `g0-ir-foo` with the
//! environment variable [`PROTOCOL_ENV`] set to [`PROTOCOL_VERSION`]:
//!
//! 1. `g0-ir-foo --capabilities` prints the backend's capability profile
//!    (JSON, see [`crate::Capabilities::to_profile_json`]) and exits with 0.
//! 2. `g0-ir-foo [--weights <dir>] [--out <dir>] [--no-optimize] [-- <args>...]`
//!    reads one validated, optimized (unoptimized with `--no-optimize`),
//!    canonical G0-IR JSON document (current `format_version`) from standard
//!    input, prints its result to standard
//!    output, writes diagnostics to standard error, and exits with 0 on
//!    success.
//!
//! G0-IR checks the graph against the profile before step 2, so the
//! program only sees graphs it declared it can run. A Rust [`Backend`] gets
//! both steps from [`serve`]; programs in other languages implement them
//! directly (`docs/specifications/plugin-protocol.md`).

use std::env;
use std::io::{self, Read, Write};

use crate::backends::Backend;
use crate::cli::{deliver, parse_options};
use crate::serialization::json;

/// Environment variable G0-IR sets when it runs an external backend or
/// frontend.
pub const PROTOCOL_ENV: &str = "G0_IR_PLUGIN_PROTOCOL";

/// The protocol version G0-IR sets in [`PROTOCOL_ENV`].
pub const PROTOCOL_VERSION: &str = "1";

/// True if G0-IR started this process as an external backend or frontend.
// links: DES-PLG-002
// satisfies: REQ-PLG-005
pub fn is_plugin_invocation() -> bool {
    env::var_os(PROTOCOL_ENV).is_some()
}

/// Serves `backend` over the protocol, with the process arguments and
/// standard input, and returns the exit code.
// links: DES-PLG-002
// satisfies: REQ-PLG-005
pub fn serve(backend: &dyn Backend) -> i32 {
    if let Some(version) = env::var_os(PROTOCOL_ENV) {
        if version != PROTOCOL_VERSION {
            eprintln!(
                "{}: unsupported {PROTOCOL_ENV}={}, expected {PROTOCOL_VERSION}",
                backend.name(),
                version.to_string_lossy()
            );
            return 1;
        }
    }
    let args = env::args().skip(1).collect::<Vec<_>>();
    let read_stdin = || {
        let mut input = String::new();
        io::stdin()
            .read_to_string(&mut input)
            .map(|_| input)
            .map_err(|error| format!("standard input: {error}"))
    };
    match serve_with(backend, &args, read_stdin) {
        Ok(output) => match io::stdout().write_all(output.as_bytes()) {
            Ok(()) => 0,
            Err(error) => {
                eprintln!("{}: standard output: {error}", backend.name());
                1
            }
        },
        Err(error) => {
            eprintln!("{}: {error}", backend.name());
            1
        }
    }
}

/// [`serve`] with explicit arguments (without the program name) and input,
/// returning what goes to standard output.
// links: DES-PLG-002
// satisfies: REQ-PLG-005
pub fn serve_with<F>(
    backend: &dyn Backend,
    args: &[String],
    read_input: F,
) -> Result<String, String>
where
    F: FnOnce() -> Result<String, String>,
{
    if matches!(args, [flag] if flag == "--capabilities") {
        return Ok(backend.capabilities().to_profile_json());
    }
    let options = parse_options(args)?;
    let graph = json::from_json(&read_input()?).map_err(|error| error.to_string())?;
    let output = backend
        .emit(&graph, &options.emit)
        .map_err(|error| error.to_string())?;
    deliver(output, options.out.as_deref())
}
