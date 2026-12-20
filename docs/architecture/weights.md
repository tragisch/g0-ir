+++
product_id: "G0-IR",
+++

# Weight packages and quantization

# `DES-WGT-001`: Weight package structure, integrity and resolution

- **Manual Verification:** true
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2) and crates/g0-ir/src/weights.rs / FileWeightResolver"
- **Replaces:** ["DES-WGT-002"]

## DES-WGT-001: Package layout

Compute byte counts from storage and element counts. Assign offsets in insertion order, encode little-endian fields and zero-fill alignment gaps. Bound the reader to the declared index region before parsing names. Version one uses a shorter header and entries.

## DES-WGT-002: Integrity and resolution

Hash the serialized index excluding alignment padding and hash each payload separately with seed zero. Inspection checks every payload. Resolution matches a descriptor in the checked index before checking the selected blob.

# `DES-QNT-001`: Quantized representation and decoding

- **Manual Verification:** true
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Document and docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Replaces:** ["DES-QNT-002"]

## DES-QNT-001: Parameter validation

Keep legacy strings opaque. For linear metadata derive the parameter shape from the logical shape by selecting a channel dimension or replacing a block axis by its ceiling-divided extent. Check scale and zero point arrays against this shape.

## DES-QNT-002: Packed decoding

Read consecutive low and high nibbles up to the logical count. Sign-extend signed samples before subtracting the zero point. Use row-major parameter indices and round the scaled result to the logical precision.
