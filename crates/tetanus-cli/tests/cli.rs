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

#[test]
fn model_inventory_does_not_require_weights_or_an_engine() {
    let output = Command::new(env!("CARGO_BIN_EXE_tetanus"))
        .args(["models", "list"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(output.status.success());
    let list = String::from_utf8(output.stdout).unwrap();
    for row in include_str!("../../../experiments/baseline-models.lock").lines() {
        let id = row.split_whitespace().next().unwrap();
        assert!(list.contains(&format!("{id}\tmodels/{id}.gguf\tmissing")));
    }
}
