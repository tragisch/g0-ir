//! The conformance contract of `docs/specifications/conformance.md` for Core AI: which corpus
//! cases the profile and the emitter accept, and that every rejection is a
//! capability error. Running the emitted programs needs macOS 27 and the
//! Core AI environment, so this test covers the capability side only.

use std::path::PathBuf;

use g0_ir::conformance::{self, Corpus, Verdict};
use g0_ir_coreai::CoreAiBackend;

/// The corpus G0-IR generates (`tests/conformance_corpus.rs`). Bazel runs
/// tests from the runfiles root, where the corpus sits at its workspace path.
fn corpus_directory() -> PathBuf {
    if std::env::var_os("TEST_SRCDIR").is_some() {
        PathBuf::from("crates/g0-ir/tests/fixtures/conformance")
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/g0-ir/tests/fixtures/conformance")
    }
}

// verifies: REQ-COREAI-001
#[test]
fn coreai_meets_the_conformance_contract_on_the_capability_side() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let reports = corpus.check_backend(&CoreAiBackend).unwrap();
    let rejected = |by_profile: bool| {
        reports
            .iter()
            .filter(|report| match &report.verdict {
                Verdict::RejectedByProfile(_) => by_profile,
                Verdict::RejectedByBackend(_) => !by_profile,
                _ => false,
            })
            .map(|report| report.name.as_str())
            .collect::<Vec<_>>()
    };
    // The 16-bit cases keep their weights in `.girw` packages, which the
    // Core AI profile does not take; `g0-ir coreai --weights` inlines
    // them only after the profile check.
    assert_eq!(
        rejected(true),
        [
            "dense_relu_softmax_bf16",
            "dense_tanh_linear_f16",
            "delay_one",
            "delay_three",
            "packed_int8",
            "interval_attention",
            "bounded_trig_extrema",
        ]
    );
    // Value-role rules the profile cannot express, including the int32-only
    // Gather index restriction.
    assert_eq!(
        rejected(false),
        [
            "gather_embedding",
            "ids_padding_embedding",
            "unsupported_int64_add",
            "unsupported_float64",
        ]
    );
    assert_eq!(
        conformance::accepted(&reports).len(),
        corpus.cases().len() - 11
    );
}
