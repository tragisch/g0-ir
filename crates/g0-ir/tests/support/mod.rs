use std::env;
use std::process::Command;

pub fn rustc() -> Command {
    if env::var_os("TEST_SRCDIR").is_some() {
        Command::new(env::var_os("G0_IR_RUSTC").expect("missing Bazel rustc runfile"))
    } else {
        Command::new(env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
    }
}
