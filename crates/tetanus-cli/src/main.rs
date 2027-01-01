#[cfg(unix)]
mod chat;
mod evaluation;
#[cfg(target_os = "macos")]
mod gpu;
#[cfg(target_os = "macos")]
mod hardware;
mod inference;
mod inspect;
mod native;

const USAGE: &str = "usage: tetanus [doctor | chat [--context N] [--generate N] | replay --tokens IDS [options] | hardware | models list | benchmark <model-id> | inspect <model-id> [--execution|--descriptor] | layout <model-id> [retained-width] | evaluate self-check|case|score|score-pair|tools]";

fn main() -> Result<(), String> {
    let args = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string().map_err(|_| USAGE))
        .collect::<Result<Vec<_>, _>>()?;
    match args.as_slice() {
        #[cfg(unix)]
        [] => chat::run(),
        [cmd, ..] if cmd == "chat" || cmd == "replay" => native::run(&args),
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
        [cmd, id] if cmd == "inspect" => inspect::run(id),
        [cmd, id, flag] if cmd == "inspect" && flag == "--execution" => inspect::execution(id),
        [cmd, id, flag] if cmd == "inspect" && flag == "--descriptor" => inspect::descriptor(id),
        [cmd, id] if cmd == "layout" => inspect::layout(id, None),
        [cmd, id, width] if cmd == "layout" => inspect::layout(id, Some(width)),
        [cmd, rest @ ..] if cmd == "evaluate" => evaluation::run(rest),
        _ => Err(USAGE.into()),
    }
}
