//! External constant storage in G0-IR `.girw` weight packages.
//!
//! [`WeightPackageBuilder`] creates deterministic version 2 packages with checksums
//! and aligned payloads. [`WeightPackageBuilder::write_to`] returns references
//! suitable for [`crate::Graph::constant_external`]. Inspect a package with
//! [`inspect_package`] or [`inspect_package_bytes`]. Version 1 remains readable.
//! [`FileWeightResolver`] resolves package references for execution or code generation;
//! implement [`WeightResolver`] to supply bytes from another source.
//!
//! # Example
//!
//! ```rust
//! use g0_ir::{inspect_package, WeightPackageBuilder, WeightStorageDType};
//!
//! let directory = std::env::temp_dir().join(format!("g0-ir-weights-{}", std::process::id()));
//! std::fs::create_dir(&directory)?;
//! let path = directory.join("weights.girw");
//! let mut builder = WeightPackageBuilder::new();
//! builder.add("bias", WeightStorageDType::Float32, 1, 2.0_f32.to_le_bytes())?;
//! let references = builder.write_to(&path)?;
//! let info = inspect_package(&path)?;
//! assert_eq!(info.entries[0].name, "bias");
//! assert_eq!(references[0].element_count, 1);
//! std::fs::remove_file(path)?;
//! std::fs::remove_dir(directory)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::graph::ExternalTensorData;
use crate::types::WeightStorageDType;
use crate::xxh64::xxh64;

const MAGIC: &[u8; 8] = b"GIRWPKG\0";
/// Version written by [`WeightPackageBuilder`]: checksummed index and blobs,
/// 64-byte aligned blob data.
const VERSION: u32 = 2;
/// Version 1 packages (no checksums, no alignment) stay readable.
const LEGACY_VERSION: u32 = 1;
const LEGACY_HEADER_SIZE: usize = 24;
const HEADER_SIZE: usize = 32;
/// Fixed bytes of a version 2 index entry, excluding the name.
const ENTRY_SIZE: usize = 36;
/// Blob data starts and ends on this boundary so that packages can be
/// memory-mapped and handed to consumers without copying.
const DATA_ALIGNMENT: usize = 64;

fn align_up(value: usize) -> Option<usize> {
    value
        .checked_add(DATA_ALIGNMENT - 1)
        .map(|value| value / DATA_ALIGNMENT * DATA_ALIGNMENT)
}

/// Errors raised while creating or resolving a G0-IR weight package.
#[derive(Debug)]
#[non_exhaustive]
pub enum WeightPackageError {
    Io(std::io::Error),
    InvalidPackage(String),
    InvalidEntry(String),
    DuplicateEntry(String),
}

impl fmt::Display for WeightPackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "weight package I/O error: {error}"),
            Self::InvalidPackage(message) => write!(f, "invalid weight package: {message}"),
            Self::InvalidEntry(message) => write!(f, "invalid weight entry: {message}"),
            Self::DuplicateEntry(name) => write!(f, "weight entry `{name}` already exists"),
        }
    }
}

impl std::error::Error for WeightPackageError {}

impl From<std::io::Error> for WeightPackageError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Resolves external tensor data without coupling graph validation to I/O.
pub trait WeightResolver {
    fn resolve(&self, reference: &ExternalTensorData) -> Result<Vec<u8>, WeightPackageError>;
}

/// Resolves package references relative to a configured directory.
#[derive(Clone, Debug)]
pub struct FileWeightResolver {
    root: PathBuf,
}

impl FileWeightResolver {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn current_dir() -> Result<Self, WeightPackageError> {
        Ok(Self::new(std::env::current_dir()?))
    }

    // links: DES-WGT-002
    // satisfies: REQ-WGT-006
    fn package_path(&self, package: &str) -> PathBuf {
        let package_path = Path::new(package);
        if package_path.is_absolute() {
            package_path.to_path_buf()
        } else {
            self.root.join(package_path)
        }
    }
}

impl WeightResolver for FileWeightResolver {
    fn resolve(&self, reference: &ExternalTensorData) -> Result<Vec<u8>, WeightPackageError> {
        let package = self.package_path(&reference.package);
        let bytes = fs::read(&package).map_err(|error| {
            WeightPackageError::InvalidPackage(format!("{}: {error}", package.display()))
        })?;
        resolve_bytes(&bytes, reference)
    }
}

#[derive(Clone, Debug)]
struct WeightBlob {
    name: String,
    storage_dtype: WeightStorageDType,
    element_count: usize,
    bytes: Vec<u8>,
}

/// Builds a deterministic G0-IR `.girw` package.
#[derive(Clone, Debug, Default)]
pub struct WeightPackageBuilder {
    blobs: Vec<WeightBlob>,
}

impl WeightPackageBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    // links: DES-WGT-001
    // links: DES-QNT-002
    // satisfies: REQ-WGT-007
    // satisfies: REQ-QNT-004
    // links: DES-VAL-004
    // satisfies: REQ-VAL-009
    pub fn add(
        &mut self,
        name: impl Into<String>,
        storage_dtype: WeightStorageDType,
        element_count: usize,
        bytes: impl Into<Vec<u8>>,
    ) -> Result<(), WeightPackageError> {
        let name = name.into();
        if self.blobs.iter().any(|blob| blob.name == name) {
            return Err(WeightPackageError::DuplicateEntry(name));
        }
        let mut bytes = bytes.into();
        let expected = storage_dtype
            .bytes_for_elements(element_count)
            .ok_or_else(|| {
                WeightPackageError::InvalidEntry("weight size overflows usize".into())
            })?;
        if bytes.len() != expected {
            return Err(WeightPackageError::InvalidEntry(format!(
                "entry `{name}` has {} bytes, expected {expected}",
                bytes.len()
            )));
        }
        if matches!(
            storage_dtype,
            WeightStorageDType::Int4 | WeightStorageDType::UInt4
        ) && element_count % 2 == 1
        {
            *bytes.last_mut().unwrap() &= 0x0f;
        }
        self.blobs.push(WeightBlob {
            name,
            storage_dtype,
            element_count,
            bytes,
        });
        Ok(())
    }

    /// Writes the package and returns references to all entries in file order.
    // links: DES-WGT-001
    // links: DES-WGT-002
    // satisfies: REQ-WGT-001
    // satisfies: REQ-WGT-004
    // satisfies: REQ-WGT-005
    // links: DES-VAL-004
    // satisfies: REQ-VAL-009
    pub fn write_to(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<Vec<ExternalTensorData>, WeightPackageError> {
        let path = path.as_ref();
        let index_size: usize = self
            .blobs
            .iter()
            .map(|blob| ENTRY_SIZE.saturating_add(blob.name.len()))
            .sum();
        let data_start = HEADER_SIZE
            .checked_add(index_size)
            .and_then(align_up)
            .ok_or_else(|| {
                WeightPackageError::InvalidEntry("package size overflows usize".into())
            })?;

        let mut references = Vec::with_capacity(self.blobs.len());
        let mut offsets = Vec::with_capacity(self.blobs.len());
        let mut offset = data_start;
        for blob in &self.blobs {
            if blob.name.len() > u16::MAX as usize {
                return Err(WeightPackageError::InvalidEntry(format!(
                    "entry name `{}` is too long",
                    blob.name
                )));
            }
            let end = offset.checked_add(blob.bytes.len()).ok_or_else(|| {
                WeightPackageError::InvalidEntry("package size overflows usize".into())
            })?;
            offsets.push((offset, end));
            let next = align_up(end).ok_or_else(|| {
                WeightPackageError::InvalidEntry("package size overflows usize".into())
            })?;
            references.push(ExternalTensorData {
                package: path.to_string_lossy().into_owned(),
                offset: offset as u64,
                byte_length: blob.bytes.len() as u64,
                element_count: blob.element_count,
                storage_dtype: blob.storage_dtype.clone(),
            });
            offset = next;
        }

        let mut index = Vec::with_capacity(index_size);
        for (blob, (data_offset, data_end)) in self.blobs.iter().zip(offsets.iter().copied()) {
            write_u16(&mut index, blob.name.len() as u16);
            index.extend_from_slice(blob.name.as_bytes());
            index.push(storage_dtype_code(&blob.storage_dtype));
            index.push(0);
            write_u64(&mut index, blob.element_count as u64);
            write_u64(&mut index, data_offset as u64);
            write_u64(&mut index, (data_end - data_offset) as u64);
            write_u64(&mut index, xxh64(&blob.bytes));
        }

        let mut output = Vec::with_capacity(offset);
        output.extend_from_slice(MAGIC);
        write_u32(&mut output, VERSION);
        write_u32(&mut output, self.blobs.len() as u32);
        write_u64(&mut output, data_start as u64);
        write_u64(&mut output, xxh64(&index));
        output.extend_from_slice(&index);
        output.resize(data_start, 0);
        for (blob, (data_offset, _)) in self.blobs.iter().zip(offsets.iter().copied()) {
            output.resize(data_offset, 0);
            output.extend_from_slice(&blob.bytes);
        }

        fs::write(path, output)?;
        Ok(references)
    }
}

/// Metadata for a single entry in a `.girw` weight package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightEntryInfo {
    pub name: String,
    pub storage_dtype: WeightStorageDType,
    pub element_count: usize,
    pub offset: u64,
    pub byte_length: u64,
    /// XXH64 checksum of the entry blob (`Some` in v2 packages, `None` in v1).
    pub checksum: Option<u64>,
}

/// Summary and entry index of a `.girw` weight package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPackageInfo {
    pub version: u32,
    pub data_start: u64,
    /// XXH64 checksum of the index (`Some` in v2 packages, `None` in v1).
    pub index_checksum: Option<u64>,
    pub entries: Vec<WeightEntryInfo>,
}

/// Reads and verifies the header, index, and blob checksums of a `.girw` file.
pub fn inspect_package(path: impl AsRef<Path>) -> Result<WeightPackageInfo, WeightPackageError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|error| {
        WeightPackageError::InvalidPackage(format!("{}: {error}", path.display()))
    })?;
    inspect_package_bytes(&bytes)
}

/// Reads and verifies the header, index, and blob checksums of `.girw` bytes.
// links: DES-WGT-002
// satisfies: REQ-WGT-005
// links: DES-VAL-004
// satisfies: REQ-VAL-009
pub fn inspect_package_bytes(bytes: &[u8]) -> Result<WeightPackageInfo, WeightPackageError> {
    let (version, data_start, index_checksum, entries) = read_package(bytes)?;
    let mut infos = Vec::with_capacity(entries.len());
    for entry in entries {
        let end = entry.offset + entry.byte_length;
        if let Some(expected) = entry.checksum {
            if xxh64(&bytes[entry.offset..end]) != expected {
                return Err(WeightPackageError::InvalidPackage(format!(
                    "checksum mismatch for entry `{}` at offset {}",
                    entry.name, entry.offset
                )));
            }
        }
        infos.push(WeightEntryInfo {
            name: entry.name,
            storage_dtype: entry.storage_dtype,
            element_count: entry.element_count,
            offset: entry.offset as u64,
            byte_length: entry.byte_length as u64,
            checksum: entry.checksum,
        });
    }
    Ok(WeightPackageInfo {
        version,
        data_start: data_start as u64,
        index_checksum,
        entries: infos,
    })
}

#[derive(Clone, Debug)]
struct PackageEntry {
    name: String,
    storage_dtype: WeightStorageDType,
    element_count: usize,
    offset: usize,
    byte_length: usize,
    /// XXH64 of the blob; absent in version 1 packages.
    checksum: Option<u64>,
}

// links: DES-WGT-002
// satisfies: REQ-WGT-005
// satisfies: REQ-WGT-006
fn resolve_bytes(
    bytes: &[u8],
    reference: &ExternalTensorData,
) -> Result<Vec<u8>, WeightPackageError> {
    let (_, _, _, entries) = read_package(bytes)?;
    let reference_offset = usize::try_from(reference.offset).map_err(|_| {
        WeightPackageError::InvalidPackage("reference offset overflows usize".into())
    })?;
    let reference_length = usize::try_from(reference.byte_length).map_err(|_| {
        WeightPackageError::InvalidPackage("reference length overflows usize".into())
    })?;

    let Some(entry) = entries.iter().find(|entry| {
        entry.offset == reference_offset
            && entry.byte_length == reference_length
            && entry.element_count == reference.element_count
            && entry.storage_dtype == reference.storage_dtype
    }) else {
        return Err(WeightPackageError::InvalidPackage(format!(
            "no entry matches offset {}, length {}, dtype {}",
            reference.offset, reference.byte_length, reference.storage_dtype
        )));
    };

    let end = entry
        .offset
        .checked_add(entry.byte_length)
        .ok_or_else(|| WeightPackageError::InvalidPackage("entry range overflows usize".into()))?;
    let blob = &bytes[entry.offset..end];
    if let Some(expected) = entry.checksum {
        if xxh64(blob) != expected {
            return Err(WeightPackageError::InvalidPackage(format!(
                "checksum mismatch for entry at offset {}",
                entry.offset
            )));
        }
    }
    Ok(blob.to_vec())
}

type ParsedPackage = (u32, usize, Option<u64>, Vec<PackageEntry>);

// links: DES-WGT-001
// links: DES-WGT-002
// satisfies: REQ-WGT-002
// satisfies: REQ-WGT-003
// satisfies: REQ-WGT-004
fn read_package(bytes: &[u8]) -> Result<ParsedPackage, WeightPackageError> {
    if bytes.len() < LEGACY_HEADER_SIZE || &bytes[..MAGIC.len()] != MAGIC {
        return Err(WeightPackageError::InvalidPackage(
            "invalid magic or truncated header".into(),
        ));
    }
    let mut cursor = Cursor::new(bytes, MAGIC.len());
    let version = cursor.read_u32()?;
    if version != VERSION && version != LEGACY_VERSION {
        return Err(WeightPackageError::InvalidPackage(format!(
            "unsupported package version {version}"
        )));
    }
    let checksummed = version == VERSION;
    let entry_count = cursor.read_u32()? as usize;
    let data_start = usize::try_from(cursor.read_u64()?)
        .map_err(|_| WeightPackageError::InvalidPackage("data offset overflows usize".into()))?;
    if data_start > bytes.len() || (checksummed && data_start % DATA_ALIGNMENT != 0) {
        return Err(WeightPackageError::InvalidPackage(
            "invalid data offset".into(),
        ));
    }
    let index_checksum = if checksummed {
        Some(cursor.read_u64()?)
    } else {
        None
    };
    let index_start = cursor.offset;
    let min_size = if checksummed { ENTRY_SIZE } else { 28 };
    if data_start < index_start || entry_count > (data_start - index_start) / min_size {
        return Err(WeightPackageError::InvalidPackage(
            "invalid index size".into(),
        ));
    }
    cursor.bytes = &bytes[..data_start];

    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        let name_length = cursor.read_u16()? as usize;
        let name_bytes = cursor.read_bytes(name_length)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| {
                WeightPackageError::InvalidPackage("entry name is not valid UTF-8".into())
            })?
            .to_string();
        let storage_dtype = storage_dtype_from_code(cursor.read_u8()?)?;
        if cursor.read_u8()? != 0 && checksummed {
            return Err(WeightPackageError::InvalidPackage(
                "invalid reserved byte".into(),
            ));
        }
        let element_count = usize::try_from(cursor.read_u64()?).map_err(|_| {
            WeightPackageError::InvalidPackage("element count overflows usize".into())
        })?;
        let offset = usize::try_from(cursor.read_u64()?).map_err(|_| {
            WeightPackageError::InvalidPackage("entry offset overflows usize".into())
        })?;
        let byte_length = usize::try_from(cursor.read_u64()?).map_err(|_| {
            WeightPackageError::InvalidPackage("entry length overflows usize".into())
        })?;
        let checksum = if checksummed {
            Some(cursor.read_u64()?)
        } else {
            None
        };
        let expected = storage_dtype
            .bytes_for_elements(element_count)
            .ok_or_else(|| {
                WeightPackageError::InvalidPackage("entry size overflows usize".into())
            })?;
        if offset < data_start
            || (checksummed && offset % DATA_ALIGNMENT != 0)
            || offset
                .checked_add(byte_length)
                .is_none_or(|end| end > bytes.len())
            || byte_length != expected
        {
            return Err(WeightPackageError::InvalidPackage(
                "entry range or byte length is invalid".into(),
            ));
        }
        entries.push(PackageEntry {
            name,
            storage_dtype,
            element_count,
            offset,
            byte_length,
            checksum,
        });
    }

    if let Some(expected) = index_checksum {
        if xxh64(&bytes[index_start..cursor.offset]) != expected {
            return Err(WeightPackageError::InvalidPackage(
                "index checksum mismatch".into(),
            ));
        }
    }

    let mut by_offset: Vec<_> = entries.iter().collect();
    by_offset.sort_unstable_by_key(|entry| (entry.offset, entry.byte_length));
    let mut end = 0;
    for entry in by_offset {
        if entry.offset < end {
            return Err(WeightPackageError::InvalidPackage(
                "weight entries overlap".into(),
            ));
        }
        end = entry.offset + entry.byte_length;
    }
    Ok((version, data_start, index_checksum, entries))
}

fn storage_dtype_code(dtype: &WeightStorageDType) -> u8 {
    match dtype {
        WeightStorageDType::Float16 => 1,
        WeightStorageDType::BFloat16 => 2,
        WeightStorageDType::Float32 => 3,
        WeightStorageDType::Int4 => 4,
        WeightStorageDType::UInt4 => 5,
        WeightStorageDType::Int8 => 6,
        WeightStorageDType::UInt8 => 7,
        WeightStorageDType::Float64 => 8,
    }
}

fn storage_dtype_from_code(code: u8) -> Result<WeightStorageDType, WeightPackageError> {
    match code {
        1 => Ok(WeightStorageDType::Float16),
        2 => Ok(WeightStorageDType::BFloat16),
        3 => Ok(WeightStorageDType::Float32),
        4 => Ok(WeightStorageDType::Int4),
        5 => Ok(WeightStorageDType::UInt4),
        6 => Ok(WeightStorageDType::Int8),
        7 => Ok(WeightStorageDType::UInt8),
        8 => Ok(WeightStorageDType::Float64),
        _ => Err(WeightPackageError::InvalidPackage(format!(
            "unknown storage dtype code {code}"
        ))),
    }
}

fn write_u16(output: &mut Vec<u8>, value: u16) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn write_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8], offset: usize) -> Self {
        Self { bytes, offset }
    }

    fn read_bytes(&mut self, length: usize) -> Result<&'a [u8], WeightPackageError> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| WeightPackageError::InvalidPackage("index overflows usize".into()))?;
        if end > self.bytes.len() {
            return Err(WeightPackageError::InvalidPackage(
                "truncated package index".into(),
            ));
        }
        let bytes = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(bytes)
    }

    fn read_u8(&mut self) -> Result<u8, WeightPackageError> {
        Ok(*self
            .read_bytes(1)?
            .first()
            .expect("read_bytes returned one byte"))
    }

    fn read_u16(&mut self) -> Result<u16, WeightPackageError> {
        let bytes = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, WeightPackageError> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, WeightPackageError> {
        let bytes = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }
}
