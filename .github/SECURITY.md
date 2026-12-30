# Security policy

## Supported versions

G0-IR 0.5.0 is published. The next planned release is 0.9. Report vulnerabilities against the latest
development revision and include affected versions or commits where known.
The project currently has no published release support schedule.

## Reporting a vulnerability

Use the repository Security tab and private vulnerability reporting if
available. If that option is unavailable, open an issue requesting a
private reporting channel without including vulnerability details.

Include the affected revision, platform, reproduction steps, expected and
observed behavior, and potential impact. Share a small synthetic reproducer
when possible. Keep credentials, private model data and exploit details
out of public issues. Coordinate disclosure with the maintainers.

## Areas of interest

G0-IR reads JSON graphs and external weight packages, generates source
code and can execute external frontend and backend plugins. Reports may
involve malformed inputs, validation or weight resolution, code generation,
resource exhaustion, and plugin execution boundaries.

Only invoke plugins from trusted sources and review generated code before
executing it. Use the [format specification](../crates/g0-ir/spec/g0-ir-json.md)
and [plugin guide](../plugins/README.md) to identify the relevant interface.
