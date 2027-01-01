use std::fs::OpenOptions;
use std::io::{Cursor, Write};

use super::{first_token_slice, metal_zero};

#[test]
#[ignore = "requires explicit release and a physical Mac correctness slot"]
fn pinned_block_zero() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) || std::env::var("TETANUS_BLOCK_ZERO_RELEASE").as_deref() != Ok("1") {
        return Err("requires explicit block release and optimized build".into());
    }
    let path = std::env::var_os("TETANUS_BLOCK_ZERO_TRACE").ok_or("missing trace destination")?;
    let mut trace = OpenOptions::new().write(true).create_new(true).open(path)?;
    let (bytes, _) = first_token_slice::pinned::verified_model()?;
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64)?;
    let cpu = first_token_slice::block_zero(&bytes, &header)?;
    let metal = metal_zero::block_zero(&bytes, &header)?;
    write_pair(&mut trace, cpu, metal)?;
    Ok(())
}

type Taps = Vec<(&'static str, Vec<f32>)>;

fn write_pair(trace: &mut impl Write, cpu: Taps, metal: Taps) -> std::io::Result<()> {
    write!(trace, "{{")?;
    for (prefix, taps) in [("\"cpu\":", cpu), (",\"metal\":", metal)] {
        write!(trace, "{prefix}{{")?;
        for (i, (name, values)) in taps.iter().enumerate() {
            if i != 0 {
                write!(trace, ",")?;
            }
            writeln!(trace, "\"{name}\":{values:?}")?;
        }
        write!(trace, "}}")?;
    }
    writeln!(trace, "}}")?;
    Ok(())
}

#[test]
#[ignore = "requires explicit sequence release and a physical Mac correctness slot"]
fn pinned_block_sequence() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions)
        || std::env::var("TETANUS_BLOCK_SEQUENCE_RELEASE").as_deref() != Ok("1")
    {
        return Err("requires explicit sequence release and optimized build".into());
    }
    let path =
        std::env::var_os("TETANUS_BLOCK_SEQUENCE_TRACE").ok_or("missing trace destination")?;
    let mut trace = OpenOptions::new().write(true).create_new(true).open(path)?;
    let (bytes, _) = first_token_slice::pinned::verified_model()?;
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64)?;
    write!(trace, "{{")?;
    for chunks in [&[3_usize][..], &[1, 1, 1], &[1, 2], &[2, 1]] {
        let name = chunks
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("+");
        if chunks.len() > 1 {
            write!(trace, ",")?;
        }
        write!(trace, "\"{name}\":")?;
        let cpu = first_token_slice::sequence(&bytes, &header, chunks)?;
        let metal = metal_zero::sequence(&bytes, &header, chunks)?;
        write_pair(&mut trace, cpu, metal)?;
    }
    writeln!(trace, "}}")?;
    Ok(())
}
