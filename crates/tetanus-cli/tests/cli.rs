use std::process::Command;

#[test]
fn layout_rejects_invalid_width_before_opening_a_model() {
    for width in ["0", "-1", "1.25", "18446744073709551616"] {
        let result = Command::new(env!("CARGO_BIN_EXE_tetanus"))
            .args(["layout", "no-such-model", width])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains("retained width"));
    }
}

#[test]
fn invalid_arguments_fail_before_gpu_access() {
    for args in [vec!["unknown"], vec!["doctor", "extra"]] {
        let result = Command::new(env!("CARGO_BIN_EXE_tetanus"))
            .args(args)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("usage: tetanus [doctor"));
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn unsupported_hosts_do_not_report_a_gpu_pass() {
    let result = Command::new(env!("CARGO_BIN_EXE_tetanus"))
        .arg("doctor")
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Metal requires macOS"));
}

#[test]
fn both_worlds_require_exact_amounts_and_relevant_sources() {
    use std::io::Write;
    use std::process::Stdio;
    // Development pair 1 bills 13 × 8683 pence, with 12 units received.
    let answers = "decision=release_partial
release_pence=104196
hold_pence=8683
evidence=D661,D557,D585,D885
missing=none

decision=hold_all
release_pence=0
hold_pence=112879
evidence=D885,D661,D557,D585
missing=none
";
    for (input, expected) in [
        (answers.to_owned(), true),
        (answers.replace("104196", "104195"), false),
        (answers.replace("112879", "112878"), false),
        (answers.replacen("D585", "D917", 1), false),
        (String::new(), false),
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tetanus"))
            .args(["evaluate", "score-pair", "1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert_eq!(
            String::from_utf8(output.stdout).unwrap().trim(),
            format!("correct={expected}")
        );
    }
}

#[test]
fn model_inventory_does_not_require_weights_or_an_engine() {
    let output = Command::new(env!("CARGO_BIN_EXE_tetanus"))
        .args(["models", "list"])
        .env("TETANUS_MODELS_DIR", "missing model directory")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(output.status.success());
    let list = String::from_utf8(output.stdout).unwrap();
    for row in include_str!("../../../experiments/baseline-models.lock").lines() {
        let id = row.split_whitespace().next().unwrap();
        assert!(list.contains(&format!("{id}\tmissing model directory/{id}.gguf\tmissing")));
    }
}

#[test]
fn inspect_reports_unknown_and_unavailable_manifest_models() {
    for (id, error) in [
        ("../qwen3-4b.gguf", "unknown model"),
        ("qwen3-4b", "missing"),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_tetanus"))
            .args(["inspect", id])
            .env("TETANUS_MODELS_DIR", "missing model directory")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains(error));
    }
}

#[cfg(unix)]
#[test]
fn chat_requires_a_terminal() {
    let output = Command::new(env!("CARGO_BIN_EXE_tetanus"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("interactive terminal"));
}

#[cfg(unix)]
#[test]
fn quitting_the_picker_restores_terminal_modes() {
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};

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

    fn read_until(master: &mut File, needle: &[u8]) {
        let mut buffer = [0; 1024];
        let mut output = Vec::new();
        let mut readable = libc::pollfd {
            fd: master.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        for _ in 0..8 {
            // SAFETY: poll receives a pointer to one initialized descriptor.
            assert_eq!(unsafe { libc::poll(&mut readable, 1, 1000) }, 1);
            let count = master.read(&mut buffer).unwrap();
            output.extend_from_slice(&buffer[..count]);
            if output.windows(needle.len()).any(|window| window == needle) {
                return;
            }
        }
        panic!(
            "missing {:?} in {:?}",
            String::from_utf8_lossy(needle),
            String::from_utf8_lossy(&output)
        );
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
    let mut process = Command::new(env!("CARGO_BIN_EXE_tetanus"))
        .stdin(slave.try_clone().unwrap())
        .stdout(slave.try_clone().unwrap())
        .spawn()
        .unwrap();

    read_until(&mut master, b"Tetanus custom engine (TODO, unavailable)");
    assert_eq!(terminal_mode(&slave).c_lflag & libc::ICANON, 0);
    master.write_all(b"q").unwrap();
    read_until(&mut master, b"\x1b[?1049l");
    assert!(process.wait().unwrap().success());
    let restored = terminal_mode(&slave);
    assert_eq!(restored.c_lflag, original.c_lflag);
    assert_eq!(restored.c_iflag, original.c_iflag);
    assert_eq!(restored.c_oflag, original.c_oflag);
    assert_eq!(restored.c_cc, original.c_cc);
}
