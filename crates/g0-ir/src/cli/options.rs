use super::*;

/// Options after `<command> <path>`.
#[derive(Debug, Default)]
pub(crate) struct Options {
    pub(crate) emit: EmitOptions,
    pub(crate) out: Option<PathBuf>,
    pub(crate) inputs: Vec<(String, String)>,
    /// `--dim <name>=<size>` bindings for symbolic dimensions.
    pub(crate) dims: std::collections::BTreeMap<String, usize>,
    /// Concrete per-input shapes of runtime models. Empty string denotes rank zero.
    pub(crate) shapes: std::collections::BTreeMap<String, Vec<usize>>,
}

impl Options {
    /// Whether no option other than `--dim` is given.
    pub(super) fn is_empty(&self) -> bool {
        self.emit == EmitOptions::default() && self.out.is_none() && self.inputs.is_empty()
    }
}

/// Parses `[--weights <dir>] [--out <dir>] [--no-optimize] [--input <name>=<vals>]
/// [--dim <name>=<size>] [-- <args>...]`.
// links: DES-JSON-002
// satisfies: REQ-JSON-014
// links: DES-CLI-001
// satisfies: REQ-CLI-003
pub(crate) fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut options = Options::default();
    let mut index = 0;
    while index < args.len() {
        let value = || {
            args.get(index + 1)
                .map(PathBuf::from)
                .ok_or_else(|| format!("{} needs a path", args[index]))
        };
        match args[index].as_str() {
            "--weights" if options.emit.weights_dir.is_none() => {
                options.emit.weights_dir = Some(value()?);
                index += 2;
            }
            "--out" if options.out.is_none() => {
                options.out = Some(value()?);
                index += 2;
            }
            "--no-optimize" if !options.emit.no_optimize => {
                options.emit.no_optimize = true;
                index += 1;
            }
            "--input" => {
                let raw = args
                    .get(index + 1)
                    .ok_or_else(|| "--input needs <name>=<v1,v2,...>".to_string())?;
                let Some((name, vals)) = raw.split_once('=') else {
                    return Err(format!(
                        "--input `{raw}` must have the form <name>=<v1,v2,...>"
                    ));
                };
                if name.is_empty() {
                    return Err("--input name must not be empty".to_string());
                }
                options.inputs.push((name.to_string(), vals.to_string()));
                index += 2;
            }
            "--dim" => {
                let raw = args
                    .get(index + 1)
                    .ok_or_else(|| "--dim needs <name>=<size>".to_string())?;
                let parsed = raw
                    .split_once('=')
                    .and_then(|(name, size)| Some((name, size.parse::<usize>().ok()?)))
                    .filter(|(name, _)| !name.is_empty());
                let Some((name, size)) = parsed else {
                    return Err(format!(
                        "--dim `{raw}` must have the form <name>=<size> with a non-negative integer size"
                    ));
                };
                if options.dims.insert(name.to_string(), size).is_some() {
                    return Err(format!("--dim `{name}` is given twice"));
                }
                index += 2;
            }
            "--shape" => {
                let raw = args
                    .get(index + 1)
                    .ok_or_else(|| "--shape needs <name>=<d1,d2,...>".to_string())?;
                let (name, sizes) = raw
                    .split_once('=')
                    .filter(|(name, _)| !name.is_empty())
                    .ok_or_else(|| {
                        format!("--shape `{raw}` must have the form <name>=<d1,d2,...>")
                    })?;
                let shape = if sizes.is_empty() {
                    Vec::new()
                } else {
                    sizes
                        .split(',')
                        .map(|size| {
                            size.parse::<usize>()
                                .map_err(|_| format!("invalid extent in --shape `{raw}`"))
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                if options.shapes.insert(name.to_string(), shape).is_some() {
                    return Err(format!("--shape `{name}` is given twice"));
                }
                index += 2;
            }
            "--" => {
                options.emit.args = args[index + 1..].to_vec();
                break;
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    Ok(options)
}
