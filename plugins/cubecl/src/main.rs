#[cfg(target_os = "macos")]
mod smoke;

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--smoke") && !g0_ir::plugin::is_plugin_invocation() {
        let result = run_smoke(&args[1..]);
        if let Err(error) = result {
            eprintln!("cubecl: {error}");
            std::process::exit(1);
        }
        return;
    }
    std::process::exit(g0_ir::plugin::serve(&g0_ir_cubecl::CubeClBackend));
}

fn run_smoke(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let index = match args {
        [] => 0,
        [index] => index.parse::<u16>()?,
        _ => return Err("usage: g0-ir-cubecl --smoke [device-index]".into()),
    };
    #[cfg(target_os = "macos")]
    return smoke::run(index);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = index;
        Err("native Metal requires macOS".into())
    }
}
