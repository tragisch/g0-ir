// verifies: REQ-RUST-001
#[test]
fn generated_execution_mlp_matches_golden_values() {
    let output = run_execution_mlp(&[1.0, 2.0]);
    assert!((output[0] - 0.8859476).abs() < 1e-6);
    assert!((output[1] - 0.1140524).abs() < 1e-6);
}
