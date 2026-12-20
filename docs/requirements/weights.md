+++
product_id: "G0-IR",
+++

# Weight packages and quantization

# `REQ-WGT-001`: Deterministic v2 layout

- **Parents:** ["PRD-003"]
- **Design:** "DES-WGT-001"
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Method:** "Golden"

Independent readers need reproducible little-endian fields and aligned payloads.

**Acceptance.** Match the committed two-entry fixture byte for byte, resolve both aligned blobs and inspect an empty package.

# `REQ-WGT-002`: Weight package structure and bounds

- **Parents:** ["PRD-003"]
- **Design:** "DES-WGT-001"
- **Source:** "crates/g0-ir/src/weights.rs / LEGACY_VERSION and docs/specifications/weights.md / .girw Weight Packages (v2) and crates/g0-ir/src/weights.rs / WeightPackageBuilder"
- **Method:** "Integration"
- **Replaces:** ["REQ-WGT-003", "REQ-WGT-007"]

## REQ-WGT-002: Legacy package reading

Existing v1 packages lack checksums and alignment.

**Acceptance.** Resolve an unaligned hand-built package without checksums. Reject every truncated prefix and an index extending into data. Execute a graph using the v1 external constant and compare the two decoded floats.

## REQ-WGT-003: Package bounds

Malformed headers and entries must fail before data access.

**Acceptance.** Reject each truncated fixture prefix, bad magic, version, count, data alignment, UTF-8, type, reserved byte, size and misaligned offset. Check the error category for each field. Reject overlapping entries regardless of index order; preserve index order and allow adjacent ranges including zero-length boundaries.

## REQ-WGT-007: Entry consistency

Reject duplicate names and inconsistent storage descriptions.

**Acceptance.** Reject a duplicate, a short packed entry and mismatched external shape, byte count and storage.

# `REQ-WGT-004`: Index integrity

- **Parents:** ["PRD-003"]
- **Design:** "DES-WGT-001"
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Method:** "Golden"

XXH64 protects the encoded descriptors from accidental changes.

**Acceptance.** Match published and patterned vectors and report an index checksum error for a valid UTF-8 name change.

# `REQ-WGT-005`: Payload integrity

- **Parents:** ["PRD-003"]
- **Design:** "DES-WGT-001"
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Method:** "Integration"

Each blob has its own checksum.

**Acceptance.** Flip one bit in the second blob. Inspection and resolution of that entry fail while the first remains readable.

# `REQ-WGT-006`: File and descriptor matching

- **Parents:** ["PRD-003"]
- **Design:** "DES-WGT-001"
- **Source:** "crates/g0-ir/src/weights.rs / FileWeightResolver"
- **Method:** "Integration"

Resolve paths relative to the configured root or use absolute paths directly.

**Acceptance.** Read both forms, report the missing file path and reject separate changes to offset, byte length, count and dtype.

# `REQ-QNT-001`: Quantization descriptors and parameters

- **Parents:** ["PRD-003"]
- **Design:** "DES-QNT-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Document and crates/g0-ir/src/validation/structure.rs / validate_linear_quantization"
- **Method:** "Integration"
- **Replaces:** ["REQ-QNT-002", "REQ-QNT-003"]

## REQ-QNT-001: Quantization metadata

Preserve legacy descriptions separately from executable linear parameters.

**Acceptance.** Upgrade a legacy string to a legacy object and round-trip structured v4 metadata.

## REQ-QNT-002: Scale selection

Scales must be finite and positive with a valid axis and nonzero block size.

**Acceptance.** Reject negative, zero, infinite and NaN scales, a missing channel scale, axis equal to rank and zero block size.

## REQ-QNT-003: Zero point bounds

Symmetric storage omits zero points. Affine storage needs one representable zero point per scale.

**Acceptance.** Check both endpoints and their outside neighbors for all four integer types. Reject missing, extra symmetric and wrong-length affine arrays.

# `REQ-QNT-004`: Odd nibble packing

- **Parents:** ["PRD-003"]
- **Design:** "DES-QNT-001"
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Method:** "Integration"

The writer must clear unused high bits without changing the last sample.

**Acceptance.** Store three signed and unsigned nibbles in two bytes. Require 0xfa to end as 0x0a and decode only three values.

# `REQ-QNT-005`: Quantized and half-precision decoding

- **Parents:** ["PRD-003"]
- **Design:** "DES-QNT-001"
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Method:** "Reference"
- **Replaces:** ["REQ-QNT-006"]

## REQ-QNT-005: Linear decoding

Apply the selected scale to each integer minus its zero point.

**Acceptance.** Compare signed and unsigned 4-bit and 8-bit outputs with hand calculations for tensor, channel and block parameters, including a partial block on axis zero.

## REQ-QNT-006: Logical half precision

Quantized external constants must respect logical precision.

**Acceptance.** Decode ones with scale 0.1 and compare exact binary16 and bfloat16 values against independently rounded constants.

# `REQ-QNT-007`: Generated packed weights

- **Parents:** ["PRD-003"]
- **Design:** "DES-QNT-001"
- **Source:** "crates/g0-ir/src/backends/rust.rs / RustBackend"
- **Method:** "Differential"
- **Backend:** "Rust"

Generated Rust retains packed bytes until decoding.

**Acceptance.** Inspect embedded decoding calls and compare compiled optimized and unoptimized outputs with the executor.
