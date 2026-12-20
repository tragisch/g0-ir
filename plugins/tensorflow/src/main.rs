fn main() {
    std::process::exit(g0_ir::plugin::serve(&g0_ir_tensorflow::TensorFlowBackend));
}
