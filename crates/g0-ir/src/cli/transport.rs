use super::*;

fn is_plugin_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('-')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// Finds `g0-ir-<prefix><name>` next to the running executable or on `PATH`.
// links: DES-PLG-001
// satisfies: REQ-PLG-001
// satisfies: REQ-PLG-004
pub(super) fn find_plugin(
    registry: &Registry,
    name: &str,
    prefix: &str,
) -> Result<PathBuf, String> {
    let file_name = format!("g0-ir-{prefix}{name}{}", env::consts::EXE_SUFFIX);
    let not_found = || {
        format!(
            "unknown command `{prefix}{name}`: no built-in command and no `{file_name}` next to \
             g0-ir or on PATH\n\n{}",
            registry.usage()
        )
    };
    if !is_plugin_name(name) {
        return Err(not_found());
    }
    let own_directory = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let path_directories = env::var_os("PATH")
        .map(|path| env::split_paths(&path).collect::<Vec<_>>())
        .unwrap_or_default();
    own_directory
        .into_iter()
        .chain(path_directories)
        .map(|directory| directory.join(&file_name))
        .find(|candidate| candidate.is_file())
        .ok_or_else(not_found)
}

/// Runs `program --capabilities` and reads its profile.
// links: DES-PLG-001
// satisfies: REQ-PLG-002
pub(super) fn plugin_capabilities(program: &Path) -> Result<Capabilities, String> {
    let stdout = run_program(program, &["--capabilities".into()], None)?;
    let profile = String::from_utf8(stdout)
        .map_err(|_| format!("{} --capabilities: output is not UTF-8", program.display()))?;
    Capabilities::from_profile_json(&profile)
        .map_err(|error| format!("{} --capabilities: {error}", program.display()))
}

/// Runs a frontend program and canonicalizes the graph it prints. A graph
/// template (one that declares symbolic `dimensions`) has no concrete form
/// to canonicalize; it is checked for well-formed declarations and passed
/// through unchanged.
// links: DES-PLG-001
// satisfies: REQ-PLG-001
pub(super) fn run_frontend(program: &Path, args: &[String]) -> Result<String, String> {
    let args = args.iter().map(OsString::from).collect::<Vec<_>>();
    let stdout = run_program(program, &args, None)?;
    let input = String::from_utf8(stdout)
        .map_err(|_| format!("{}: output is not UTF-8", program.display()))?;
    let dimensions = match json::declared_dimensions(&input) {
        Ok(dimensions) => dimensions,
        Err(json::JsonError::RuntimeModel) => {
            if json::runtime_version(&input).map_err(|e| format!("{}: {e}", program.display()))?
                == 2
            {
                crate::ScanModel::from_json(&input)
                    .map_err(|e| format!("{}: {e}", program.display()))?;
            } else {
                crate::RuntimeGraph::from_json(&input)
                    .map_err(|e| format!("{}: {e}", program.display()))?;
            }
            return Ok(input.trim_end().to_string());
        }
        Err(error) => return Err(format!("{}: {error}", program.display())),
    };
    if !dimensions.is_empty() {
        return Ok(input.trim_end().to_string());
    }
    let graph =
        json::from_json(&input).map_err(|error| format!("{}: {error}", program.display()))?;
    graph.validate().map_err(|error| {
        format!(
            "{}: {}",
            program.display(),
            format_validation_error(&graph, &error)
        )
    })?;
    Ok(json::to_json(&graph))
}

/// Runs `program` with the plugin protocol set, `stdin` piped in if given
/// (inherited otherwise) and standard error inherited; returns its output.
// links: DES-PLG-001
// satisfies: REQ-PLG-003
// satisfies: REQ-PLG-004
pub(super) fn run_program(
    program: &Path,
    args: &[OsString],
    stdin: Option<String>,
) -> Result<Vec<u8>, String> {
    let describe = || program.display().to_string();
    let mut child = Command::new(program)
        .args(args)
        .env(PROTOCOL_ENV, PROTOCOL_VERSION)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::inherit()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| format!("{}: {error}", describe()))?;
    // Write on another thread so a plugin that prints before reading all of
    // its input cannot deadlock against a full pipe.
    let writer = stdin.map(|input| {
        let mut pipe = child.stdin.take().expect("stdin is piped");
        std::thread::spawn(move || pipe.write_all(input.as_bytes()))
    });
    let output = child
        .wait_with_output()
        .map_err(|error| format!("{}: {error}", describe()))?;
    if let Some(writer) = writer {
        // A plugin may exit without reading everything; its exit status says
        // whether that was a failure.
        let _ = writer.join();
    }
    if !output.status.success() {
        return Err(format!("{}: {}", describe(), output.status));
    }
    Ok(output.stdout)
}
