use super::*;

// links: DES-CLI-002
// satisfies: REQ-CLI-005
pub(super) fn format_weight_package(path: &str) -> Result<String, String> {
    let info =
        weights::inspect_package(path).map_err(|error| format!("weights {path}: {error}"))?;
    let mut out = format!(
        "package: {path}\nversion: {}\ndata_start: {}\nentries: {}\n",
        info.version,
        info.data_start,
        info.entries.len()
    );
    if let Some(checksum) = info.index_checksum {
        out.push_str(&format!("index_checksum: 0x{checksum:016x}\n"));
    }
    for entry in &info.entries {
        match entry.checksum {
            Some(checksum) => out.push_str(&format!(
                "  {}  dtype={}  elements={}  offset={}  bytes={}  xxh64=0x{checksum:016x}\n",
                entry.name,
                entry.storage_dtype,
                entry.element_count,
                entry.offset,
                entry.byte_length
            )),
            None => out.push_str(&format!(
                "  {}  dtype={}  elements={}  offset={}  bytes={}\n",
                entry.name,
                entry.storage_dtype,
                entry.element_count,
                entry.offset,
                entry.byte_length
            )),
        }
    }
    Ok(out)
}

/// Prints text, or writes files below `out` and lists their paths.
// links: DES-PLG-003
// satisfies: REQ-PLG-006
pub(crate) fn deliver(output: BackendOutput, out: Option<&Path>) -> Result<String, String> {
    match output {
        BackendOutput::Text(text) => match out {
            None => Ok(text),
            Some(_) => Err("this backend writes text to standard output; drop --out".to_string()),
        },
        BackendOutput::Files(files) => {
            let directory =
                out.ok_or_else(|| "this backend writes files; pass --out <dir>".to_string())?;
            let mut listing = String::new();
            let redirects_outside = |part: &Path| {
                let path = directory.join(part);
                path.is_symlink()
                    && path
                        .canonicalize()
                        .ok()
                        .zip(directory.canonicalize().ok())
                        .is_none_or(|(target, root)| !target.starts_with(root))
            };
            for file in &files {
                if !file.has_safe_path() || file.path.ancestors().any(redirects_outside) {
                    return Err(format!(
                        "backend wants to write `{}` outside the output directory",
                        file.path.display()
                    ));
                }
            }
            for file in files {
                let target = directory.join(&file.path);
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|error| format!("{}: {error}", parent.display()))?;
                }
                fs::write(&target, &file.contents)
                    .map_err(|error| format!("{}: {error}", target.display()))?;
                listing.push_str(&format!("{}\n", target.display()));
            }
            Ok(listing)
        }
    }
}
