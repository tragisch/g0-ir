# Testing tools

Run native tests, compare Cargo and Bazel test discovery, check Bazel formatting,
and execute mutation tests against the documented requirements.

From the repository root:

```sh
tools/testing/buildifier.sh check
bazel run --lockfile_mode=error //tools/testing:unit_tests
bazel run --lockfile_mode=error //tools/testing:native_tests -- --check-cargo
bazel run --lockfile_mode=error //tools/testing:mutations
```

See the [native test guide](../../docs/native-tests.md) and
[mutation checks](../../docs/verification/README.md#mutation-checks).
