# Weight packages

## `.girw` Weight Packages (v2)

Little-endian deterministic binary format with 64-byte aligned blobs and XXH64 (seed 0) checksums:

| Byte Offset | Field |
| --- | --- |
| `0..8` | Magic `GIRWPKG\0` |
| `8..12` | Version `2` (`u32`) |
| `12..16` | Entry count (`u32`) |
| `16..24` | Data start offset (`u64`, multiple of 64) |
| `24..32` | XXH64 checksum of index bytes (`u64`, seed 0) |
| `32..data_start` | Index entries: `name_len` (`u16`), `name` (UTF-8), `dtype_code` (`u8`), `reserved` (`0u8`), `element_count` (`u64`), `offset` (`u64`), `byte_length` (`u64`), `blob_xxh64` (`u64`) |
| `data_start..` | 64-byte aligned tensor blobs (zero-padded between blobs) |

Sub-byte packing (`int4`, `uint4`):
- 2 row-major elements per byte: element `2*i` in low nibble (`byte & 0x0f`), element `2*i + 1` in high nibble (`(byte >> 4) & 0x0f`).
- `uint4`: unsigned `0..=15`; `int4`: two's complement `-8..=7`.
- Odd `element_count`: `(element_count + 1) / 2` bytes; final high nibble zero-padded and ignored on read.
- `ReferenceExecutor` dequantizes `int4`, `uint4`, `int8`, `uint8` external constants via `(q - zp) * scale` (rounded to `float16`/`bfloat16` when logical dtype is 16-bit).
- `dtype_code`: `1` `float16`, `2` `bfloat16`, `3` `float32`, `4` `int4`, `5` `uint4`, `6` `int8`, `7` `uint8`, `8` `float64`. Unquantized float storage must match the logical dtype (`float64` storage only for `float64` tensors).

