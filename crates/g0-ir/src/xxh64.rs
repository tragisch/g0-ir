//! XXH64 (seed 0), the checksum used by `.girw` packages.
//!
//! Implemented from the public xxHash specification so that G0-IR stays free
//! of dependencies. It detects corruption, not tampering.

const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

fn read_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("slice has eight bytes"))
}

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().expect("slice has four bytes"))
}

fn round(accumulator: u64, input: u64) -> u64 {
    accumulator
        .wrapping_add(input.wrapping_mul(PRIME64_2))
        .rotate_left(31)
        .wrapping_mul(PRIME64_1)
}

fn merge_round(accumulator: u64, value: u64) -> u64 {
    (accumulator ^ round(0, value))
        .wrapping_mul(PRIME64_1)
        .wrapping_add(PRIME64_4)
}

/// Returns the XXH64 hash of `input` with seed 0.
// links: DES-WGT-002
// satisfies: REQ-WGT-004
pub fn xxh64(input: &[u8]) -> u64 {
    let length = input.len();
    let mut rest = input;
    let mut hash;

    if length >= 32 {
        let mut v1 = PRIME64_1.wrapping_add(PRIME64_2);
        let mut v2 = PRIME64_2;
        let mut v3 = 0u64;
        let mut v4 = 0u64.wrapping_sub(PRIME64_1);
        while rest.len() >= 32 {
            v1 = round(v1, read_u64(&rest[0..]));
            v2 = round(v2, read_u64(&rest[8..]));
            v3 = round(v3, read_u64(&rest[16..]));
            v4 = round(v4, read_u64(&rest[24..]));
            rest = &rest[32..];
        }
        hash = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        hash = merge_round(hash, v1);
        hash = merge_round(hash, v2);
        hash = merge_round(hash, v3);
        hash = merge_round(hash, v4);
    } else {
        hash = PRIME64_5;
    }
    hash = hash.wrapping_add(length as u64);

    while rest.len() >= 8 {
        hash ^= round(0, read_u64(rest));
        hash = hash
            .rotate_left(27)
            .wrapping_mul(PRIME64_1)
            .wrapping_add(PRIME64_4);
        rest = &rest[8..];
    }
    if rest.len() >= 4 {
        hash ^= u64::from(read_u32(rest)).wrapping_mul(PRIME64_1);
        hash = hash
            .rotate_left(23)
            .wrapping_mul(PRIME64_2)
            .wrapping_add(PRIME64_3);
        rest = &rest[4..];
    }
    for &byte in rest {
        hash ^= u64::from(byte).wrapping_mul(PRIME64_5);
        hash = hash.rotate_left(11).wrapping_mul(PRIME64_1);
    }

    hash ^= hash >> 33;
    hash = hash.wrapping_mul(PRIME64_2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(PRIME64_3);
    hash ^ (hash >> 32)
}

#[cfg(test)]
mod tests {
    use super::xxh64;

    // verifies: REQ-WGT-004
    // libtest-module: xxh64::tests
    #[test]
    fn matches_published_vectors() {
        assert_eq!(xxh64(b""), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"a"), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh64(b"abc"), 0x44BC_2CF5_AD77_0999);
    }

    /// Values produced by the reference C implementation (xxhash.c) for the
    /// byte pattern `(index * 131 + 7) & 0xff`, covering every code path:
    /// empty, 4-byte, 8-byte and single-byte tails, and 32-byte stripes.
    // verifies: REQ-WGT-004
    // libtest-module: xxh64::tests
    #[test]
    fn matches_reference_implementation_for_patterned_input() {
        let expected: [(usize, u64); 14] = [
            (0, 0xef46db3751d8e999),
            (1, 0xa96c7f0ce858bbb7),
            (3, 0xbed43740ee6332bb),
            (4, 0xfa212ae44b3bb23d),
            (7, 0x2744460dd675d2c0),
            (8, 0x994b676b71ce94dd),
            (31, 0x6711d55e306b5d8f),
            (32, 0x07f7b8e3bc5d6e25),
            (33, 0x09f85eeb4e1cbe9f),
            (63, 0xb7c9968c066cb6a5),
            (64, 0x50d4159a0411632e),
            (100, 0x9ddada11d3dc2d8f),
            (1000, 0x0bf0bdbcc82eb373),
            (4096, 0xcf05adf75aca30cf),
        ];
        for (length, hash) in expected {
            let input: Vec<u8> = (0..length)
                .map(|index| ((index * 131 + 7) & 0xff) as u8)
                .collect();
            assert_eq!(xxh64(&input), hash, "length {length}");
        }
    }
}
