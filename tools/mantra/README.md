# Mantra verification

Mantra 0.9.0 links requirements, source locations and test results. Bazel builds
its pinned CLI using `--config=mantra`.

## Collect requirements evidence

From the repository root:

```sh
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-cargo
```

The pilot checks all test identities and requirement assignments. It replaces
`target/mantra/` with the traceability matrix, coverage and test-run JSON,
change and impact reports, and `report/index.html`.

See the [verification guide](../../docs/verification/README.md) for platform
reports and [requirements guide](../../docs/requirements/README.md) for test markers.
