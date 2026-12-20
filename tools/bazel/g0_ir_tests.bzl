"""Common G0-IR integration tests and tests that compile emitted Rust."""

load("@rules_rust//rust:defs.bzl", "rust_test")

visibility("//crates/g0-ir")

_RUSTC = "@rules_rust//rust/toolchain:current_rustc_files"
_STDLIB = "@rules_rust//rust/toolchain:current_rust_stdlib_files"

def g0_ir_test(name, src, data = [], compile_data = []):
    rust_test(
        name = name,
        size = "small",
        srcs = [src],
        data = data,
        compile_data = compile_data,
        edition = "2021",
        deps = ["//crates/g0-ir:g0_ir_lib"],
    )

def g0_ir_codegen_test(name, src, support = [], data = [], compile_data = []):
    rust_test(
        name = name,
        size = "medium",
        srcs = [src] + support + ["//crates/g0-ir:tests/support/mod.rs"],
        crate_root = src,
        compile_data = compile_data,
        data = data + [_STDLIB, _RUSTC],
        edition = "2021",
        env = {"G0_IR_RUSTC": "$(rootpath %s)" % _RUSTC},
        deps = ["//crates/g0-ir:g0_ir_lib"],
    )
