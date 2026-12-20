pub fn run_cli<const N: usize>(args: [&str; N], input: &str) -> Result<String, String> {
    let args = args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
    g0_ir::cli::run_with_loader(&args, |path| {
        if path == "graph.json" {
            Ok(input.to_string())
        } else {
            Err(format!("{path}: missing test fixture"))
        }
    })
}

pub fn run_cli_no_input<const N: usize>(args: [&str; N]) -> Result<String, String> {
    let args = args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
    g0_ir::cli::run_with_loader(&args, |path| Err(format!("{path}: unexpected load")))
}
