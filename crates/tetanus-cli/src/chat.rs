use crate::inference::locked_models;
use std::io::{self, IsTerminal, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};

mod presentation;

const TARGET_MEMORY_BYTES: u64 = 8_000_000_000;

struct ChatModel {
    id: &'static str,
    path: PathBuf,
    cpu_only: bool,
}

pub fn run() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    if !stdin.is_terminal() || !stdout.is_terminal() {
        return Err(
            "chat requires an interactive terminal; run 'tetanus models list' for inventory".into(),
        );
    }
    let fd = stdin.as_raw_fd();
    let mut terminal =
        Terminal::open(fd, stdout.lock()).map_err(|error| format!("opening picker: {error}"))?;
    let model = choose_model(fd, &mut terminal.output);
    terminal
        .restore()
        .map_err(|error| format!("restoring terminal: {error}"))?;
    drop(terminal);

    match model? {
        Some(Choice::External(model)) => launch(&model),
        Some(Choice::Native) => crate::native::run(&["chat".into()]),
        None => Ok(()),
    }
}

enum Choice {
    Native,
    External(ChatModel),
}
fn choose_model(fd: RawFd, output: &mut impl Write) -> Result<Option<Choice>, String> {
    let picker_error = |error| format!("using picker: {error}");
    let engines = [
        ("llama.cpp", true),
        (
            "Tetanus · Qwen3 1.7B (Metal)",
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
        ),
    ];
    match pick("Inference engine", &engines, fd, output).map_err(picker_error)? {
        None => return Ok(None),
        Some(1) => return Ok(Some(Choice::Native)),
        _ => {}
    }

    let mut models = Vec::new();
    for model in locked_models() {
        let model = model?;
        if model.check_file().is_ok() {
            models.push(ChatModel {
                id: model.id,
                path: model.path,
                cpu_only: model.expected_size >= TARGET_MEMORY_BYTES,
            });
        }
    }
    if models.is_empty() {
        return Err("no ready models in the configured directory. Run 'scripts/models fetch' from the repository root or set TETANUS_MODELS_DIR".into());
    }

    let choices = models
        .iter()
        .map(|model| (model.id, true))
        .collect::<Vec<_>>();
    let selected = pick("Local models", &choices, fd, output).map_err(picker_error)?;
    let Some(model) = selected.map(|index| models.swap_remove(index)) else {
        return Ok(None);
    };
    if model.cpu_only {
        let warning = format!(
            "{} is at least as large as the target Mac's 8 GB of memory.\r\n\
             Chat will use CPU-only, memory-mapped weights and may be very slow.",
            model.id
        );
        if pick(
            &warning,
            &[("Cancel", true), ("Start chat", true)],
            fd,
            output,
        )
        .map_err(picker_error)?
            != Some(1)
        {
            return Ok(None);
        }
    }
    Ok(Some(Choice::External(model)))
}

fn chat_command(model: &ChatModel) -> Command {
    let mut command = Command::new("llama-cli");
    command
        .args(["--offline", "--ctx-size", "4096", "--model"])
        .arg(&model.path)
        .args(["--reasoning", "off"]);
    if model.cpu_only {
        command.args([
            "--n-gpu-layers",
            "0",
            "--load-mode",
            "mmap",
            "--no-repack",
            "--lazy-mode",
            "on",
        ]);
    }
    command
}

fn launch(model: &ChatModel) -> Result<(), String> {
    let launch_error = |error: io::Error| {
        if error.kind() == io::ErrorKind::NotFound {
            "llama-cli is required on PATH; on macOS install it with 'brew install llama.cpp'"
                .into()
        } else {
            format!("could not start llama-cli for {}: {error}", model.id)
        }
    };
    let mut command = chat_command(model);
    if std::env::var_os("TETANUS_CHAT_NATIVE").is_some_and(|value| value == "1") {
        return Err(launch_error(command.exec()));
    }
    command
        .args([
            "--simple-io",
            "--color",
            "off",
            "--no-log-jsonl",
            "--show-timings",
        ])
        .stdout(Stdio::piped());
    // Both processes receive terminal Ctrl+C. Let llama-cli handle it, including
    // stopping a generation without ending the conversation. The caught handler
    // is reset at exec, so the child can install its own handlers.
    extern "C" fn handle_interrupt(_: libc::c_int) {}
    // SAFETY: the initialized action installs a signal-safe function for SIGINT.
    // This is the last operation of the chat command before main returns.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handle_interrupt as *const () as usize;
        libc::sigemptyset(&mut action.sa_mask);
        if libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut()) == -1 {
            return Err(format!(
                "preparing chat interrupts: {}",
                io::Error::last_os_error()
            ));
        }
    }

    let mut child = command.spawn().map_err(launch_error)?;
    let mut stream = child.stdout.take().expect("piped chat stdout");
    let styled = presentation::use_style(
        std::env::var_os("NO_COLOR").as_deref(),
        std::env::var_os("TERM").as_deref(),
    );
    // Keep the child's stdin and stderr attached to the terminal. Only its stdout
    // carries model text, which must pass through the formatter before display.
    let display = presentation::stream(&mut stream, io::stdout().lock(), styled);
    if display.is_err() {
        let _ = child.kill();
    }
    let status = child.wait();
    display.map_err(|error| format!("displaying chat: {error}"))?;
    let status = status.map_err(|error| format!("waiting for llama-cli: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("llama-cli exited with {status}"))
    }
}

fn pick(
    heading: &str,
    choices: &[(&str, bool)],
    fd: RawFd,
    output: &mut impl Write,
) -> io::Result<Option<usize>> {
    let mut selected = 0;
    loop {
        write!(output, "\x1b[H\x1b[2J{heading}\r\n\r\n")?;
        for (index, (name, _)) in choices.iter().enumerate() {
            let marker = if selected == index { ">" } else { " " };
            write!(output, "{marker} {name}\r\n")?;
        }
        write!(output, "\r\n↑/↓ Move  Enter Select  Esc/q Quit\r\n")?;
        output.flush()?;

        match read_key(|timed| read_byte(fd, timed))? {
            Key::Up => selected = selected.saturating_sub(1),
            Key::Down => selected = (selected + 1).min(choices.len() - 1),
            Key::Enter if choices[selected].1 => return Ok(Some(selected)),
            Key::Quit => return Ok(None),
            _ => {}
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Key {
    Up,
    Down,
    Enter,
    Quit,
    Other,
}

fn read_key(mut byte: impl FnMut(bool) -> io::Result<Option<u8>>) -> io::Result<Key> {
    Ok(match byte(false)? {
        Some(b'\r' | b'\n') => Key::Enter,
        Some(b'q' | 3 | 4) | None => Key::Quit,
        Some(27) => match byte(true)? {
            None => Key::Quit,
            Some(b'[' | b'O') => match byte(true)? {
                Some(b'A') => Key::Up,
                Some(b'B') => Key::Down,
                _ => Key::Other,
            },
            _ => Key::Other,
        },
        _ => Key::Other,
    })
}

fn read_byte(fd: RawFd, timed: bool) -> io::Result<Option<u8>> {
    if timed {
        // Give the bytes after Esc time to arrive, including over a remote terminal.
        let mut descriptor = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: poll receives a pointer to one initialized descriptor.
        match unsafe { libc::poll(&mut descriptor, 1, 100) } {
            -1 => return Err(io::Error::last_os_error()),
            0 => return Ok(None),
            _ => {}
        }
    }
    let mut byte = 0u8;
    // SAFETY: read writes at most one byte into the live buffer.
    match unsafe { libc::read(fd, (&mut byte as *mut u8).cast(), 1) } {
        -1 => Err(io::Error::last_os_error()),
        0 => Ok(None),
        _ => Ok(Some(byte)),
    }
}

struct Terminal<W: Write> {
    fd: RawFd,
    original: Option<libc::termios>,
    output: W,
}

impl<W: Write> Terminal<W> {
    fn open(fd: RawFd, output: W) -> io::Result<Self> {
        let mut original = std::mem::MaybeUninit::uninit();
        // SAFETY: tcgetattr writes a termios value on success.
        if unsafe { libc::tcgetattr(fd, original.as_mut_ptr()) } == -1 {
            return Err(io::Error::last_os_error());
        }
        let original = unsafe { original.assume_init() };
        let mut raw = original;
        // SAFETY: raw is an initialized termios. The terminal owns the fd for this session.
        unsafe { libc::cfmakeraw(&mut raw) };
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;
        set_mode(fd, &raw)?;
        let mut terminal = Self {
            fd,
            original: Some(original),
            output,
        };
        terminal.output.write_all(b"\x1b[?1049h")?;
        Ok(terminal)
    }

    fn restore(&mut self) -> io::Result<()> {
        if let Some(original) = self.original.as_ref() {
            let screen = self
                .output
                .write_all(b"\x1b[?1049l")
                .and_then(|_| self.output.flush());
            set_mode(self.fd, original)?;
            self.original = None;
            screen?;
        }
        Ok(())
    }
}

impl<W: Write> Drop for Terminal<W> {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

fn set_mode(fd: RawFd, mode: &libc::termios) -> io::Result<()> {
    // SAFETY: mode points to an initialized termios and is only read by tcsetattr.
    if unsafe { libc::tcsetattr(fd, libc::TCSAFLUSH, mode) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_direct_offline_chat_with_cpu_only_options_for_large_models() {
        let mut model = ChatModel {
            id: "example",
            path: PathBuf::from("models with spaces/example.gguf"),
            cpu_only: false,
        };
        let command = chat_command(&model);
        assert_eq!(command.get_program(), "llama-cli");
        let regular = [
            "--offline",
            "--ctx-size",
            "4096",
            "--model",
            "models with spaces/example.gguf",
            "--reasoning",
            "off",
        ];
        assert!(command.get_args().eq(regular));

        model.cpu_only = true;
        let large = [
            "--n-gpu-layers",
            "0",
            "--load-mode",
            "mmap",
            "--no-repack",
            "--lazy-mode",
            "on",
        ];
        assert!(
            chat_command(&model)
                .get_args()
                .eq(regular.into_iter().chain(large))
        );
    }

    #[test]
    fn arrow_sequences_and_escape_are_distinct() {
        for (input, expected) in [
            (b"\x1b[A".as_slice(), Key::Up),
            (b"\x1bOB", Key::Down),
            (b"\r", Key::Enter),
            (b"q", Key::Quit),
            (b"\x03", Key::Quit),
            (b"\x1b", Key::Quit),
            (b"\x1b[C", Key::Other),
        ] {
            let mut bytes = input.iter().copied();
            assert_eq!(read_key(|_| Ok(bytes.next())).unwrap(), expected);
        }
    }
}
