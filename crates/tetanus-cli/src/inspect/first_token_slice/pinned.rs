use std::fs::{File, OpenOptions};
use std::io::{self, Cursor, Write};
use std::process::{Command, Stdio};

use super::{Tap, invalid, run};

const MANIFEST: &str = include_str!("../../../../../experiments/baseline-models.lock");

#[test]
#[ignore = "requires explicit release and a physical Mac correctness slot"]
fn pinned_first_token() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) || std::env::var("TETANUS_FIRST_TOKEN_RELEASE").as_deref() != Ok("1")
    {
        return Err(
            invalid("pinned first token requires an explicitly released optimized test").into(),
        );
    }

    let path = std::env::var_os("TETANUS_FIRST_TOKEN_TRACE")
        .ok_or_else(|| invalid("missing local trace destination"))?;
    let (bytes, digest) = verified_model()?;
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64)?;
    let mut activations = Vec::new();
    let logits = run(&bytes, &header, |tap| match tap {
        Tap::Residual(index @ (0 | 13 | 27), values) => {
            activations.push((format!("{index:03}.residual"), values.to_vec()));
        }
        Tap::FinalNorm(values) => activations.push(("final_norm".to_string(), values.to_vec())),
        Tap::Residual(_, _) => {}
    })?;
    let mut trace = OpenOptions::new().write(true).create_new(true).open(path)?;
    writeln!(
        trace,
        "{{\"tokens\":[0],\"model_sha256\":\"{digest}\",\"precision\":\"f32-f16-value\",\"activations\":{{"
    )?;
    for (index, (name, row)) in activations.iter().enumerate() {
        let delimiter = if index == 0 { "" } else { "," };
        writeln!(trace, "{delimiter}\"{name}\":[{row:?}]")?;
    }
    writeln!(trace, "}},\"logits\":[{logits:?}]}}")?;
    Ok(())
}

pub(in crate::inspect) fn verified_model()
-> Result<(Vec<u8>, &'static str), Box<dyn std::error::Error>> {
    let model = crate::inference::find_model("qwen3-1.7b")?;
    let digest = MANIFEST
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
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(usize::try_from(model.expected_size)?)?;
    io::copy(
        &mut io::Read::take(source, model.expected_size + 1),
        &mut bytes,
    )?;
    if bytes.len() as u64 != model.expected_size {
        return Err(invalid("opened file length differs from manifest").into());
    }
    let mut hash = Command::new("/usr/bin/shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let input = hash
        .stdin
        .take()
        .ok_or_else(|| invalid("missing SHA-256 subprocess input"))?;
    let write_result = (&input).write_all(&bytes);
    drop(input);
    let result = hash.wait_with_output()?;
    write_result?;
    if !result.status.success()
        || std::str::from_utf8(&result.stdout)?
            .split_whitespace()
            .next()
            != Some(digest)
    {
        return Err(invalid("decoded bytes do not match pinned SHA-256").into());
    }

    Ok((bytes, digest))
}
