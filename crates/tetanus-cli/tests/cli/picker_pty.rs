use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

const READ_SIZE: usize = 1024;

struct PickerChild(Child);

impl PickerChild {
    fn wait_until(&mut self, deadline: Instant) -> io::Result<ExitStatus> {
        loop {
            if let Some(status) = self.0.try_wait()? {
                return Ok(status);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            std::thread::sleep(remaining.min(Duration::from_millis(10)));
        }
    }
}

impl Drop for PickerChild {
    fn drop(&mut self) {
        // A failed assertion can leave the picker waiting for terminal input.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn read_until(
    stream: &mut (impl Read + AsRawFd),
    needle: &[u8],
    deadline: Instant,
) -> io::Result<Vec<u8>> {
    assert!(!needle.is_empty());
    let mut buffer = [0; READ_SIZE];
    let mut output = Vec::new();
    let mut descriptor = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let cause = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break io::ErrorKind::TimedOut.into();
        }
        // Round up so a live sub-millisecond remainder cannot become a busy poll.
        let timeout_ms = remaining
            .as_nanos()
            .div_ceil(1_000_000)
            .min(i32::MAX as u128) as i32;
        // SAFETY: poll receives a pointer to one initialized descriptor.
        match unsafe { libc::poll(&mut descriptor, 1, timeout_ms) } {
            0 => continue,
            -1 => {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                break error;
            }
            _ => {}
        }
        if descriptor.revents & libc::POLLNVAL != 0 {
            break io::Error::from_raw_os_error(libc::EBADF);
        }
        // Drain readable data even when poll reports hangup at the same time.
        match stream.read(&mut buffer) {
            Ok(0) => break io::ErrorKind::UnexpectedEof.into(),
            Ok(count) => {
                let search_start = output.len().saturating_sub(needle.len() - 1);
                output.extend_from_slice(&buffer[..count]);
                if output[search_start..]
                    .windows(needle.len())
                    .any(|window| window == needle)
                {
                    return Ok(output);
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            // Linux PTYs may report EIO after the slave closes.
            Err(error)
                if descriptor.revents & libc::POLLHUP != 0
                    && error.raw_os_error() == Some(libc::EIO) =>
            {
                break io::ErrorKind::UnexpectedEof.into();
            }
            Err(error) => break error,
        }
    };
    Err(io::Error::new(
        cause.kind(),
        format!(
            "waiting for {:?}: {cause}, output: {:?}",
            String::from_utf8_lossy(needle),
            String::from_utf8_lossy(&output)
        ),
    ))
}

#[test]
fn quitting_the_picker_restores_terminal_modes() {
    fn terminal_mode(file: &File) -> libc::termios {
        let mut mode = std::mem::MaybeUninit::uninit();
        // SAFETY: tcgetattr initializes mode on success.
        assert_eq!(
            unsafe { libc::tcgetattr(file.as_raw_fd(), mode.as_mut_ptr()) },
            0
        );
        // SAFETY: tcgetattr succeeded above.
        unsafe { mode.assume_init() }
    }

    let mut master_fd = -1;
    let mut slave_fd = -1;
    // SAFETY: openpty writes to two live descriptors and accepts null optional parameters.
    let result = unsafe {
        libc::openpty(
            &mut master_fd,
            &mut slave_fd,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(result, 0);
    // SAFETY: openpty returned two independent, owned descriptors.
    let (mut master, slave) =
        unsafe { (File::from_raw_fd(master_fd), File::from_raw_fd(slave_fd)) };
    let original = terminal_mode(&slave);
    let mut process = PickerChild(
        Command::new(env!("CARGO_BIN_EXE_tetanus"))
            .stdin(slave.try_clone().unwrap())
            .stdout(slave.try_clone().unwrap())
            .stderr(slave.try_clone().unwrap())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(15);

    read_until(
        &mut master,
        b"Tetanus custom engine (TODO, unavailable)",
        deadline,
    )
    .unwrap();
    assert_eq!(terminal_mode(&slave).c_lflag & libc::ICANON, 0);
    master.write_all(b"q").unwrap();
    let output = read_until(&mut master, b"\x1b[?1049l", deadline).unwrap();
    let status = process.wait_until(deadline).unwrap_or_else(|error| {
        panic!(
            "waiting for picker exit: {error}, output: {:?}",
            String::from_utf8_lossy(&output)
        )
    });
    assert!(
        status.success(),
        "picker exited with {status}, output: {:?}",
        String::from_utf8_lossy(&output)
    );
    let restored = terminal_mode(&slave);
    assert_eq!(restored.c_lflag, original.c_lflag);
    assert_eq!(restored.c_iflag, original.c_iflag);
    assert_eq!(restored.c_oflag, original.c_oflag);
    assert_eq!(restored.c_cc, original.c_cc);
}

#[test]
fn wait_matches_a_marker_split_across_reads_after_many_chunks() {
    use std::os::unix::net::UnixStream;

    struct ByteReader(UnixStream);

    impl Read for ByteReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.0.read(&mut buffer[..1])
        }
    }

    impl AsRawFd for ByteReader {
        fn as_raw_fd(&self) -> std::os::fd::RawFd {
            self.0.as_raw_fd()
        }
    }

    let (reader, mut writer) = UnixStream::pair().unwrap();
    let mut reader = ByteReader(reader);
    let expected = b"123456789marker";
    writer.write_all(expected).unwrap();
    drop(writer);

    let output = read_until(
        &mut reader,
        b"marker",
        Instant::now() + Duration::from_secs(15),
    )
    .unwrap();
    assert_eq!(output, expected.as_slice());
}

#[test]
fn wait_reports_eof_with_the_partial_output() {
    use std::os::unix::net::UnixStream;

    let (mut reader, mut writer) = UnixStream::pair().unwrap();
    writer.write_all(b"partial banner").unwrap();
    drop(writer);

    let error = read_until(
        &mut reader,
        b"marker",
        Instant::now() + Duration::from_secs(15),
    )
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert!(error.to_string().contains("partial banner"));
    assert!(error.to_string().contains("marker"));
}

#[test]
fn wait_respects_an_expired_deadline_even_with_output_ready() {
    use std::os::unix::net::UnixStream;

    let (mut reader, mut writer) = UnixStream::pair().unwrap();
    writer.write_all(b"marker").unwrap();

    let error = read_until(&mut reader, b"marker", Instant::now()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
}

#[test]
fn child_guard_reaps_an_unfinished_process() {
    let mut child = PickerChild(Command::new("/bin/sleep").arg("60").spawn().unwrap());
    let pid = child.0.id() as libc::pid_t;
    assert_eq!(
        child.wait_until(Instant::now()).unwrap_err().kind(),
        io::ErrorKind::TimedOut
    );
    drop(child);
    // SAFETY: pid identifies the process just created and status is optional.
    assert_eq!(
        unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) },
        -1
    );
    assert_eq!(
        io::Error::last_os_error().raw_os_error(),
        Some(libc::ECHILD)
    );
}
