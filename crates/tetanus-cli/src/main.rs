#[cfg(target_os = "macos")]
mod gpu;
#[cfg(target_os = "macos")]
mod hardware;
mod inference;

const USAGE: &str = "usage: tetanus doctor | hardware | models list | benchmark <model-id>";

fn main() -> Result<(), String> {
    let args = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string().map_err(|_| USAGE))
        .collect::<Result<Vec<_>, _>>()?;
    match args.as_slice() {
        [cmd] if cmd == "doctor" || cmd == "hardware" => {
            #[cfg(target_os = "macos")]
            return objc2::rc::autoreleasepool(|_| {
                if cmd == "doctor" {
                    gpu::check()?;
                    hardware::check()
                } else {
                    hardware::run()
                }
            });
            #[cfg(not(target_os = "macos"))]
            Err("Metal requires macOS".into())
        }
        [cmd, ..] if cmd == "models" || cmd == "benchmark" => inference::run(&args),
        _ => Err(USAGE.into()),
    }
}
