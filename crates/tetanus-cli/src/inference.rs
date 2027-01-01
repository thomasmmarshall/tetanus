use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;

const USAGE: &str = "usage: tetanus models list | tetanus benchmark <model-id>";

const MODEL_LOCK: &str = include_str!("../../../experiments/baseline-models.lock");

pub(super) struct Model {
    pub(super) id: &'static str,
    path: String,
    pub(super) expected_size: u64,
}

impl Model {
    fn check_file(&self) -> Result<(), String> {
        self.check_path(Path::new(&self.path))
    }

    pub(super) fn check_path(&self, path: &Path) -> Result<(), String> {
        let metadata = fs::metadata(path).map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => "missing".into(),
            _ => error.to_string(),
        })?;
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
            path: format!("models/{id}.gguf"),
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
        writeln!(output, "{}\t{}\t{}", model.id, model.path, status)
            .map_err(|error| format!("writing model list: {error}"))?;
    }
    Ok(())
}

fn find_model(id: &str) -> Result<Model, String> {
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
    command.args([
        "--model",
        &model.path,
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
    model
        .check_file()
        .map_err(|error| format!("{}: {error}; provision the pinned GGUF", model.path))?;

    let output = benchmark_command(&model).output().map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            "llama-bench is required on PATH".into()
        } else {
            format!("could not start llama-bench: {error}")
        }
    })?;
    io::stderr()
        .lock()
        .write_all(&output.stderr)
        .map_err(|error| format!("writing llama-bench diagnostics: {error}"))?;
    if !output.status.success() {
        return Err(format!("llama-bench failed with {}", output.status));
    }
    io::stdout()
        .lock()
        .write_all(&output.stdout)
        .map_err(|error| format!("writing llama-bench results: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_only_known_model_ids() {
        assert_eq!(find_model("qwen3-4b").unwrap().path, "models/qwen3-4b.gguf");
        assert_eq!(
            find_model("qwen3-1.7b").unwrap().path,
            "models/qwen3-1.7b.gguf"
        );
        assert_eq!(
            find_model("qwen3.5-0.8b").unwrap().path,
            "models/qwen3.5-0.8b.gguf"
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
        model.path = path.display().to_string();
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
