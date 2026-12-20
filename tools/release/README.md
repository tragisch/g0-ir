# Release verification

Validate crate contents, dependency and license metadata, supported Rust
versions, and independent consumers. Assemble revision-specific evidence
archives for release candidates.

Run the package checks from the repository root:

```sh
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-release
```

See the [release candidate procedure](../../docs/verification/release-candidate.md)
for cross-platform verification, evidence bundling and post-publication checks.
