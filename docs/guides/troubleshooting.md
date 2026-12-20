# Troubleshooting

| Symptom | Check |
| --- | --- |
| `g0-ir: command not found` | Install the CLI and check Cargo's bin directory is on `PATH`. |
| Unknown plugin command | Check for the expected `g0-ir-<name>` or `g0-ir-import-<name>` executable next to the CLI or on `PATH`. |
| JSON parse/schema error | Check syntax, format/opset versions, contiguous IDs and references. Use the [JSON specification](../../crates/g0-ir/spec/g0-ir-json.md). |
| Validation error | Check input/output tensor shapes, dtype and attributes against the [operation contracts](../specifications/operations.md). |
| Wrong input length | Supply the product of the dimensions, comma-separated in `--input x=…`. |
| Missing dimension | Bind each symbolic dimension with a separate `--dim N=8`. |
| Capability rejection | Inspect `g0-ir capabilities <backend>` and choose a supported target or adjust the graph. Use `--no-optimize` to inspect support without rewrites. |
| Missing/corrupt weights | Check the package path and inspect with `g0-ir weights file.girw`; use the correct `--weights` directory. |
| Generated Python fails to import the framework | Use the matching locked plugin environment in the [installation guide](installation.md). |
| `dot` or VeX unavailable | Install the corresponding viewer/rendering tool; G0-IR can still produce its export. |

See [plugin safety](backends.md#plugin-safety) when resolving executable or
file access issues.
