use std::fs::OpenOptions;
use std::io::{Cursor, Write};

use super::{Tap, invalid, run};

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
    let (_, bytes, digest) = crate::inference::verified_qwen()?;
    Ok((bytes, digest))
}
