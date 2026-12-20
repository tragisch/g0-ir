//! Links nm_lib's static user-API archive when the `ffi` feature is enabled.
//!
//! Build the archive in the nm_lib workspace first:
//!     bazel build //app/nm_lib/ffi:nm_api_static
//! `NM_LIB_STATIC_DIR` names the directory holding `libnm_api_static.a`.

use std::env;
use std::path::PathBuf;

const ARCHIVE: &str = "libnm_api_static.a";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=NM_LIB_STATIC_DIR");
    if env::var_os("CARGO_FEATURE_FFI").is_none() {
        return;
    }

    println!("cargo:rerun-if-env-changed=NM_LIB_STATIC_DIR");
    let dir = env::var_os("NM_LIB_STATIC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
            let sibling = root.join("../../../NN [C]/bazel-bin/app/nm_lib/ffi");
            if sibling.join(ARCHIVE).is_file() {
                sibling
            } else {
                root.join("../../../../../C/03_Projects/14_NN/bazel-bin/app/nm_lib/ffi")
            }
        });
    let archive = dir.join(ARCHIVE);
    if !archive.is_file() {
        panic!(
            "the `ffi` feature needs {ARCHIVE}, not found at {}.\n\
             Build it in the nm_lib workspace with \
             `bazel build //app/nm_lib/ffi:nm_api_static`, or set \
             NM_LIB_STATIC_DIR to the directory that holds it.",
            archive.display()
        );
    }
    println!("cargo:rerun-if-changed={}", archive.display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=nm_api_static");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        for framework in [
            "Accelerate",
            "Foundation",
            "Metal",
            "MetalPerformanceShaders",
            "MetalPerformanceShadersGraph",
        ] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
        println!("cargo:rustc-link-lib=objc");
    }
}
