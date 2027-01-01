use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::Command;

const USAGE: &str = "usage: tetanus models list | tetanus benchmark <model-id>";

const MODEL_LOCK: &str = include_str!("../../../experiments/baseline-models.lock");

pub(super) struct Model {
    pub(super) id: &'static str,
    pub(super) path: PathBuf,
    pub(super) expected_size: u64,
}

impl Model {
    pub(super) fn check_file(&self) -> Result<(), String> {
        let metadata = fs::metadata(&self.path).map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => "missing".into(),
            _ => error.to_string(),
        })?;
        self.check_metadata(metadata)
    }

    pub(super) fn check_metadata(&self, metadata: fs::Metadata) -> Result<(), String> {
        if !metadata.is_file() {
            return Err("not a file".into());
        }
        if metadata.len() != self.expected_size {
            return Err(format!(
                "expected {} bytes, found {}",
                self.expected_size,
                metadata.len()
            ));
        }
        Ok(())
    }
}

fn models_dir() -> PathBuf {
    std::env::var_os("TETANUS_MODELS_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models"))
}

pub(super) fn locked_models() -> impl Iterator<Item = Result<Model, String>> {
    MODEL_LOCK.lines().enumerate().map(|(index, line)| {
        let invalid_row = || format!("invalid baseline-models.lock row {}", index + 1);
        let mut fields = line.split_whitespace();
        let id = fields.next().ok_or_else(invalid_row)?;
        let expected_size = fields
            .nth(3)
            .and_then(|size| size.parse::<u64>().ok())
            .filter(|&size| size > 0)
            .ok_or_else(invalid_row)?;
        Ok(Model {
            id,
            path: models_dir().join(format!("{id}.gguf")),
            expected_size,
        })
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    match args {
        [command, action] if command == "models" && action == "list" => list_models(),
        [command, id] if command == "benchmark" => benchmark(find_model(id)?),
        _ => Err(USAGE.into()),
    }
}

fn list_models() -> Result<(), String> {
    let mut output = io::stdout().lock();
    for model in locked_models() {
        let model = model?;
        let status = match model.check_file() {
            Ok(()) => "present".into(),
            Err(error) => error,
        };
        writeln!(output, "{}\t{}\t{}", model.id, model.path.display(), status)
            .map_err(|error| format!("writing model list: {error}"))?;
    }
    Ok(())
}

pub(super) fn find_model(id: &str) -> Result<Model, String> {
    for model in locked_models() {
        let model = model?;
        if model.id == id {
            return Ok(model);
        }
    }
    Err(format!("unknown model {id:?}; run 'tetanus models list'"))
}

fn benchmark_command(model: &Model) -> Command {
    let mut command = Command::new("llama-bench");
    command.arg("--model").arg(&model.path);
    if model.id == "muse-glimmer-30b" {
        // The 10.75 GB IQ2 model exceeds 8 GB physical RAM. Never request full offload.
        command.args([
            "--offline",
            "--n-prompt",
            "0",
            "--n-gen",
            "4",
            "--n-depth",
            "0",
            "--repetitions",
            "1",
            "--threads",
            "4",
            "--device",
            "none",
            "--n-gpu-layers",
            "0",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            "on",
            "--repack",
            "0",
            "--no-warmup",
            "--verbose",
            "--output",
            "json",
        ]);
        return command;
    }
    command.args([
        "--offline",
        "--n-prompt",
        "512",
        "--n-gen",
        "128",
        "--n-depth",
        "0",
        "--repetitions",
        "5",
        "--threads",
        "4",
        "--batch-size",
        "2048",
        "--ubatch-size",
        "512",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--n-gpu-layers",
        "-1",
        "--flash-attn",
        "auto",
        "--verbose",
        "--output",
        "json",
    ]);
    command
}

fn benchmark(model: Model) -> Result<(), String> {
    model.check_file().map_err(|error| {
        format!(
            "{}: {error}; provision the pinned GGUF",
            model.path.display()
        )
    })?;

    #[cfg(target_os = "macos")]
    {
        run_monitored(&model)
    }
    #[cfg(not(target_os = "macos"))]
    {
        if model.id == "muse-glimmer-30b" {
            return Err("Muse capacity probe requires macOS memory monitoring".into());
        }
        let status = benchmark_command(&model)
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("llama-bench failed with {status}"));
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn run_monitored(model: &Model) -> Result<(), String> {
    use crate::hardware::swap_outs;
    use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};
    use std::time::{Duration, Instant};

    let muse = model.id == "muse-glimmer-30b";
    let limit = Duration::from_secs(if muse { 120 } else { 300 });
    let initial = swap_outs()?;
    let start = Instant::now();
    let check = || -> Result<(), String> {
        if start.elapsed() >= limit {
            return Err("benchmark time limit reached".into());
        }
        if muse && swap_outs()?.saturating_sub(initial) >= 32768 {
            return Err("Muse swap-out limit reached".into());
        }
        if NSProcessInfo::processInfo().thermalState().0 >= NSProcessInfoThermalState::Serious.0 {
            return Err("thermal warning".into());
        }
        let pressure = Command::new("/usr/sbin/sysctl")
            .args(["-n", "kern.memorystatus_vm_pressure_level"])
            .output()
            .map_err(|error| error.to_string())?;
        if !pressure.status.success() {
            return Err("cannot check macOS memory pressure".into());
        }
        match String::from_utf8_lossy(&pressure.stdout).trim() {
            "1" | "2" => Ok(()),
            "4" => Err("critical memory pressure".into()),
            _ => Err("unknown memory pressure level".into()),
        }
    };
    check()?;
    let mut child = benchmark_command(model)
        .spawn()
        .map_err(|e| format!("cannot start llama-bench: {e}"))?;
    let outcome = wait_for_benchmark(&mut child, check);
    if outcome.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    eprintln!(
        "elapsed_s={:.3} initial_swapouts={initial} final_swapouts={}",
        start.elapsed().as_secs_f64(),
        swap_outs()?
    );
    outcome
}

#[cfg(any(target_os = "macos", test))]
fn wait_for_benchmark(
    child: &mut std::process::Child,
    check: impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return check(),
            Ok(Some(status)) => return Err(format!("llama-bench failed with {status}")),
            Ok(None) => (),
            Err(e) => return Err(e.to_string()),
        }
        check()?;
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn qwen_bytes() -> Result<usize, Box<dyn std::error::Error>> {
    Ok(usize::try_from(find_model("qwen3-1.7b")?.expected_size)?)
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn verified_qwen()
-> Result<(std::fs::File, Vec<u8>, &'static str), Box<dyn std::error::Error>> {
    let mut bytes = vec![0; qwen_bytes()?];
    let (file, digest) = read_verified_qwen(&mut bytes, false)?;
    Ok((file, bytes, digest))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn read_verified_qwen(
    bytes: &mut [u8],
    streaming: bool,
) -> Result<(std::fs::File, &'static str), Box<dyn std::error::Error>> {
    use std::{fs::File, io::Read};
    let invalid = |s: &str| io::Error::new(io::ErrorKind::InvalidData, s.to_string());
    let model = find_model("qwen3-1.7b")?;
    let digest = MODEL_LOCK
        .lines()
        .find_map(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            match fields.as_slice() {
                ["qwen3-1.7b", _, _, _, _, digest] => Some(*digest),
                _ => None,
            }
        })
        .ok_or_else(|| invalid("missing pinned Qwen3 manifest digest"))?;
    let source = File::open(&model.path)?;
    model.check_metadata(source.metadata()?)?;
    if bytes.len() as u64 != model.expected_size {
        return Err(invalid("model buffer size mismatch").into());
    }
    // The CLI already keeps the entire verified image in shared Metal storage.
    // Limit cache pollution during its one sequential read. This fresh file
    // description is private until we return it to the vocabulary helper.
    let cache_hint = |enabled: i32| -> io::Result<()> {
        use std::os::fd::AsRawFd;
        // SAFETY: source owns this open descriptor and F_NOCACHE takes an int.
        if unsafe { libc::fcntl(source.as_raw_fd(), libc::F_NOCACHE, enabled) } == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    };
    if streaming {
        cache_hint(1)?;
    }
    (&source).read_exact(bytes)?;
    if streaming {
        cache_hint(0)?;
    }
    if (&source).read(&mut [0u8; 1])? != 0 {
        return Err(invalid("model grew during read").into());
    }
    // CommonCrypto hashes the exact resident buffer without piping the
    // entire checkpoint to a subprocess while memory pressure is high.
    unsafe extern "C" {
        fn CC_SHA256(data: *const u8, len: u32, out: *mut u8) -> *mut u8;
    }
    let mut sha = [0_u8; 32];
    let len = u32::try_from(bytes.len())?;
    // SAFETY: the input is live for len bytes, the independent output
    // is the 32 bytes required by CommonCrypto's one-shot SHA-256 API.
    let result = unsafe { CC_SHA256(bytes.as_ptr(), len, sha.as_mut_ptr()) };
    if result.is_null() || sha.iter().map(|x| format!("{x:02x}")).collect::<String>() != digest {
        return Err(invalid("decoded bytes do not match pinned SHA-256").into());
    }

    Ok((source, digest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_resource_check_can_reject_a_successful_process() {
        let mut child = Command::new("true").spawn().unwrap();
        assert!(child.wait().unwrap().success());
        let result = wait_for_benchmark(&mut child, || Err("late pressure".into()));
        assert_eq!(result, Err("late pressure".into()));
    }

    #[cfg(unix)]
    #[test]
    fn forwards_non_utf8_paths_without_conversion() {
        use std::os::unix::ffi::OsStringExt;
        let mut model = find_model("granite-4.1-3b").unwrap();
        model.path = std::ffi::OsString::from_vec(vec![b'/', 0xff]).into();
        let command = benchmark_command(&model);
        assert_eq!(command.get_args().nth(1), Some(model.path.as_os_str()));
    }

    #[test]
    fn muse_uses_a_separate_out_of_core_probe() {
        let model = find_model("muse-glimmer-30b").unwrap();
        let command = benchmark_command(&model);
        let args: Vec<_> = command
            .get_args()
            .skip(2)
            .map(|s| s.to_str().unwrap())
            .collect();
        for pair in [
            ["--device", "none"],
            ["--load-mode", "mmap"],
            ["--lazy-mode", "on"],
            ["--n-gen", "4"],
            ["--n-gpu-layers", "0"],
        ] {
            assert!(args.windows(2).any(|a| a == pair));
        }
        assert!(args.contains(&"--no-warmup"));
    }

    #[test]
    fn resolves_only_known_model_ids() {
        assert_eq!(
            find_model("qwen3-4b").unwrap().path,
            models_dir().join("qwen3-4b.gguf")
        );
        assert_eq!(
            find_model("qwen3-1.7b").unwrap().path,
            models_dir().join("qwen3-1.7b.gguf")
        );
        assert_eq!(
            find_model("qwen3.5-0.8b").unwrap().path,
            models_dir().join("qwen3.5-0.8b.gguf")
        );
        assert!(find_model("../qwen3-4b.gguf").is_err());
    }

    #[test]
    fn rejects_wrong_size_before_launching_benchmark() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "tetanus-inference-{}-{nonce}.gguf",
            std::process::id()
        ));
        fs::write(&path, b"GGUF").unwrap();
        let mut model = find_model("qwen3-4b").unwrap();
        model.path = path.clone();
        let expected_size = model.expected_size;
        let error = benchmark(model).unwrap_err();
        fs::remove_file(path).unwrap();
        assert!(error.contains(&format!("expected {expected_size} bytes, found 4")));
    }

    #[test]
    fn rejects_extra_benchmark_arguments() {
        let args = ["benchmark", "qwen3-4b", "--no-warmup"].map(String::from);
        assert_eq!(run(&args), Err(USAGE.into()));
    }
}
