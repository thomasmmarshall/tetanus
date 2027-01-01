use std::process::Command;

#[test]
fn invalid_arguments_fail_before_gpu_access() {
    for args in [vec![], vec!["unknown"], vec!["doctor", "extra"]] {
        let result = Command::new(env!("CARGO_BIN_EXE_tetanus"))
            .args(args)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("usage: tetanus doctor"));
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
