#[cfg(target_os = "macos")]
mod gpu;

fn main() -> Result<(), String> {
    if std::env::args_os().skip(1).ne(["doctor"]) {
        return Err("usage: tetanus doctor".into());
    }
    #[cfg(target_os = "macos")]
    return objc2::rc::autoreleasepool(|_| gpu::check());

    #[cfg(not(target_os = "macos"))]
    Err("Metal requires macOS".into())
}
