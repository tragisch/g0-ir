use std::fs;
use std::path::{Path, PathBuf};

use g0_ir::{
    inspect_package_bytes, ExternalTensorData, FileWeightResolver, WeightPackageBuilder,
    WeightPackageError, WeightResolver, WeightStorageDType,
};

fn temp_directory(label: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "g0_ir_weight_checksum_{label}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Two entries with fixed contents; the reference file is built from these.
fn reference_builder() -> WeightPackageBuilder {
    let weights: Vec<f32> = (0..24).map(|index| index as f32 * 0.25 - 3.0).collect();
    let bias = [0.5f32, -1.5, 2.0];
    let mut builder = WeightPackageBuilder::new();
    builder
        .add(
            "layer.0.weight",
            WeightStorageDType::Float32,
            weights.len(),
            float_bytes(&weights),
        )
        .unwrap();
    builder
        .add(
            "layer.0.bias",
            WeightStorageDType::Float32,
            bias.len(),
            float_bytes(&bias),
        )
        .unwrap();
    builder
}

fn resolve_all(
    path: &Path,
    references: &[ExternalTensorData],
) -> Result<Vec<Vec<u8>>, WeightPackageError> {
    let resolver = FileWeightResolver::new(path.parent().unwrap());
    references
        .iter()
        .map(|reference| resolver.resolve(reference))
        .collect()
}

// verifies: REQ-WGT-001
#[test]
fn blobs_are_aligned_and_resolve_to_their_bytes() {
    let directory = temp_directory("aligned");
    let path = directory.join("model.girw");
    let references = reference_builder().write_to(&path).unwrap();

    for reference in &references {
        assert_eq!(reference.offset % 64, 0, "blob offsets are 64-byte aligned");
    }
    let blobs = resolve_all(&path, &references).unwrap();
    assert_eq!(blobs[0].len(), 24 * 4);
    assert_eq!(blobs[1], float_bytes(&[0.5, -1.5, 2.0]));
}

// verifies: REQ-WGT-005
#[test]
fn corrupted_blob_is_rejected() {
    let directory = temp_directory("blob");
    let path = directory.join("model.girw");
    let references = reference_builder().write_to(&path).unwrap();

    let mut bytes = fs::read(&path).unwrap();
    let flipped = references[1].offset as usize;
    bytes[flipped] ^= 0x01;
    assert!(inspect_package_bytes(&bytes).is_err());
    fs::write(&path, bytes).unwrap();
    assert!(resolve_all(&path, &references[..1]).is_ok());

    let error = resolve_all(&path, &references).unwrap_err();
    assert!(error.to_string().contains("checksum mismatch"), "{error}");
}

// verifies: REQ-WGT-004
#[test]
fn corrupted_index_is_rejected() {
    let directory = temp_directory("index");
    let path = directory.join("model.girw");
    let references = reference_builder().write_to(&path).unwrap();

    let mut bytes = fs::read(&path).unwrap();
    bytes[34] ^= 0x01; // Change a name without invalidating the index structure.
    fs::write(&path, bytes).unwrap();

    let error = resolve_all(&path, &references).unwrap_err();
    assert!(
        error.to_string().contains("index checksum mismatch"),
        "{error}"
    );
}

/// Hand-built version 1 package: no checksums, no alignment.
// verifies: REQ-WGT-002
// verifies: REQ-WGT-006
#[test]
fn version_1_packages_remain_readable() {
    let directory = temp_directory("legacy");
    let path = directory.join("legacy.girw");
    let blob = float_bytes(&[1.0, 2.0]);

    let name = b"w";
    let index_size = 28 + name.len();
    let data_start = 24 + index_size;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GIRWPKG\0");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(data_start as u64).to_le_bytes());
    bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
    bytes.extend_from_slice(name);
    bytes.push(3); // Float32
    bytes.push(0);
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&(data_start as u64).to_le_bytes());
    bytes.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&blob);
    let info = inspect_package_bytes(&bytes).unwrap();
    assert_eq!(info.version, 1);
    assert_eq!(
        (info.index_checksum, info.entries[0].checksum),
        (None, None)
    );
    for end in 0..bytes.len() {
        assert!(inspect_package_bytes(&bytes[..end]).is_err());
    }
    let mut overlap = bytes.clone();
    overlap[16] -= 1;
    assert!(inspect_package_bytes(&overlap).is_err());
    fs::write(&path, bytes).unwrap();

    let reference = ExternalTensorData {
        package: "legacy.girw".to_string(),
        offset: data_start as u64,
        byte_length: blob.len() as u64,
        element_count: 2,
        storage_dtype: WeightStorageDType::Float32,
    };
    let resolved = FileWeightResolver::new(&directory)
        .resolve(&reference)
        .unwrap();
    assert_eq!(resolved, blob);
    let mut graph = g0_ir::Graph::new("legacy_weights");
    let weight = graph
        .constant_external(
            "w",
            g0_ir::TensorType::new(g0_ir::DType::Float32, [2]),
            reference,
        )
        .unwrap();
    graph.set_output(weight).unwrap();
    let executor =
        g0_ir::ReferenceExecutor::new_with_resolver(graph, FileWeightResolver::new(&directory))
            .unwrap();
    assert_eq!(
        executor.execute_typed_outputs(&[]).unwrap(),
        [g0_ir::TensorValue::F32(vec![1., 2.])]
    );
}

/// The committed file is the byte-exact reference for other implementations
/// (for example the C reader in nm_lib). Regenerate it deliberately with
/// `GIRW_UPDATE_FIXTURE=1 cargo test --test weight_package_checksum`, then
/// run the test again.
// verifies: REQ-WGT-001
#[test]
fn reference_package_matches_committed_fixture() {
    let directory = temp_directory("reference");
    let path = directory.join("weights_v2.girw");
    reference_builder().write_to(&path).unwrap();
    let produced = fs::read(&path).unwrap();

    if std::env::var_os("GIRW_UPDATE_FIXTURE").is_some() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("run through cargo to update");
        fs::write(
            PathBuf::from(manifest).join("tests/fixtures/weights_v2.girw"),
            &produced,
        )
        .unwrap();
        return;
    }
    let committed: &[u8] = include_bytes!("fixtures/weights_v2.girw");
    assert_eq!(produced, committed);

    let info = g0_ir::inspect_package(&path).unwrap();
    assert_eq!(info.version, 2);
    assert_eq!(info.entries.len(), 2);
    assert_eq!(info.entries[0].name, "layer.0.weight");
    assert_eq!(info.entries[0].element_count, 24);
    assert_eq!(info.entries[1].name, "layer.0.bias");
    assert_eq!(info.entries[1].element_count, 3);

    let cli_out = g0_ir::cli::run_with_loader(
        &["weights".to_string(), path.to_string_lossy().into_owned()],
        |_| unreachable!(),
    )
    .unwrap();
    assert!(cli_out.contains("version: 2"), "{cli_out}");
    assert!(
        cli_out.contains("layer.0.weight  dtype=float32  elements=24"),
        "{cli_out}"
    );
    assert!(
        cli_out.contains("layer.0.bias  dtype=float32  elements=3"),
        "{cli_out}"
    );
}

// verifies: REQ-WGT-003
// verifies: REQ-VAL-009
#[test]
fn rejects_truncated_packages_and_invalid_fields() {
    assert!(
        matches!(WeightPackageBuilder::new().add("short", WeightStorageDType::Float32, 1, [0]),
        Err(WeightPackageError::InvalidEntry(msg)) if msg.contains("short") && msg.contains("expected 4"))
    );
    let bytes = include_bytes!("fixtures/weights_v2.girw");
    for end in 0..bytes.len() {
        assert!(inspect_package_bytes(&bytes[..end]).is_err(), "{end}");
    }
    // Header, then name, type, reserved, count, offset and size of layer.0.weight.
    let dtype = 34 + "layer.0.weight".len();
    for (offset, value, reason) in [
        (0, 0, "magic"),
        (8, 3, "version"),
        (12, 255, "index"),
        (16, bytes[16] - 1, "data offset"),
        (34, 255, "UTF-8"),
        (dtype, 255, "dtype"),
        (dtype + 1, 1, "reserved"),
        (dtype + 2, 1, "length"),
        (dtype + 10, 193, "range"),
        (dtype + 18, 1, "length"),
    ] {
        let mut bad = *bytes;
        bad[offset] = value;
        let error = inspect_package_bytes(&bad).unwrap_err();
        assert!(matches!(error, WeightPackageError::InvalidPackage(_)));
        assert!(error.to_string().contains(reason), "{offset}: {error}");
    }
}

// verifies: REQ-WGT-003
#[test]
fn package_overlap_detection_preserves_unsorted_entries_and_boundaries() {
    fn package(ranges: &[(u64, u64)]) -> Vec<u8> {
        let data_start = 24 + 32 * ranges.len() as u64;
        let mut bytes = b"GIRWPKG\0".to_vec();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&data_start.to_le_bytes());
        for (index, &(offset, size)) in ranges.iter().enumerate() {
            bytes.extend_from_slice(&4u16.to_le_bytes());
            bytes.extend_from_slice(format!("{index:04}").as_bytes());
            bytes.extend_from_slice(&[7, 0]); // UInt8
            bytes.extend_from_slice(&size.to_le_bytes());
            bytes.extend_from_slice(&(data_start + offset).to_le_bytes());
            bytes.extend_from_slice(&size.to_le_bytes());
        }
        bytes.resize(
            (data_start + ranges.iter().map(|(o, s)| o + s).max().unwrap_or(0)) as usize,
            0,
        );
        bytes
    }
    let ranges: Vec<_> = (0..2048).rev().map(|i| (i * 2, 2)).collect();
    let info = inspect_package_bytes(&package(&ranges)).unwrap();
    assert_eq!(info.entries.len(), ranges.len());
    assert_eq!(info.entries[0].name, "0000");
    assert!(info.entries[0].offset > info.entries[1].offset);
    assert!(inspect_package_bytes(&package(&[(4, 0), (0, 4), (0, 0), (4, 2)])).is_ok());
    for ranges in [[(3, 2), (0, 4)], [(0, 4), (0, 1)], [(2, 0), (0, 4)]] {
        assert!(inspect_package_bytes(&package(&ranges))
            .unwrap_err()
            .to_string()
            .contains("overlap"));
    }
}

// verifies: REQ-WGT-001
// verifies: REQ-WGT-007
// verifies: REQ-QNT-004
#[test]
fn empty_packages_and_odd_packed_entries_roundtrip() {
    let path = temp_directory("packed").join("packed.girw");
    let mut builder = WeightPackageBuilder::new();
    builder.write_to(&path).unwrap();
    assert!(g0_ir::inspect_package(&path).unwrap().entries.is_empty());
    for dtype in [WeightStorageDType::UInt4, WeightStorageDType::Int4] {
        let name = dtype.to_string();
        assert!(builder.add(&name, dtype.clone(), 3, [0]).is_err());
        builder.add(&name, dtype.clone(), 3, [0x87, 0xfa]).unwrap();
        assert!(matches!(
            builder.add(&name, dtype, 3, [0, 0]),
            Err(WeightPackageError::DuplicateEntry(_))
        ));
    }
    let refs = builder.write_to(&path).unwrap();
    assert_eq!(
        resolve_all(&path, &refs).unwrap(),
        vec![vec![0x87, 0x0a]; 2]
    );
}

// verifies: REQ-WGT-006
// verifies: REQ-VAL-009
#[test]
fn resolver_requires_a_matching_file_and_entry() {
    let directory = temp_directory("resolver");
    assert!(
        matches!(reference_builder().write_to(directory.join("missing/file.girw")), Err(WeightPackageError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound)
    );
    let path = directory.join("absolute.girw");
    let mut entry = reference_builder().write_to(&path).unwrap().remove(0);
    entry.package = path.to_string_lossy().into_owned();
    let resolver = FileWeightResolver::current_dir().unwrap();
    assert_eq!(resolver.resolve(&entry).unwrap().len(), 96);
    for invalid in [
        ExternalTensorData {
            offset: entry.offset + 1,
            ..entry.clone()
        },
        ExternalTensorData {
            byte_length: 1,
            ..entry.clone()
        },
        ExternalTensorData {
            element_count: 1,
            ..entry.clone()
        },
        ExternalTensorData {
            storage_dtype: WeightStorageDType::Float16,
            ..entry.clone()
        },
    ] {
        assert!(resolver
            .resolve(&invalid)
            .unwrap_err()
            .to_string()
            .contains("no entry matches"));
    }
    fs::remove_file(path).unwrap();
    assert!(resolver
        .resolve(&entry)
        .unwrap_err()
        .to_string()
        .contains("absolute.girw"));
}
