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

#[test]
#[ignore = "requires explicit full-stack release and a physical Mac correctness slot"]
fn pinned_all_layers() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) || std::env::var("TETANUS_ALL_LAYERS_RELEASE").as_deref() != Ok("1") {
        return Err("requires explicit full-stack release and optimized build".into());
    }
    let path = std::env::var_os("TETANUS_ALL_LAYERS_TRACE").ok_or("missing trace destination")?;
    let mut trace =
        std::io::BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    let (bytes, digest) = first_token_slice::pinned::verified_model()?;
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64)?;
    let rows = metal_zero::all_layers::run(&bytes, &header)?;
    write_layers(&mut trace, digest, &rows)?;
    trace.flush()?;
    Ok(())
}

fn write_layers(
    out: &mut impl Write,
    digest: &str,
    rows: &[(&str, Vec<f32>)],
) -> std::io::Result<()> {
    write_layer_rows(out, digest, rows, &[0])
}

fn write_matrix(out: &mut impl Write, data: &[f32], width: usize) -> std::io::Result<()> {
    write!(out, "[")?;
    for (i, row) in data.chunks(width).enumerate() {
        if i != 0 {
            write!(out, ",")?;
        }
        write!(out, "{row:?}")?;
    }
    write!(out, "]")
}

fn write_layer_rows(
    out: &mut impl Write,
    digest: &str,
    rows: &[(&str, Vec<f32>)],
    tokens: &[u32],
) -> std::io::Result<()> {
    let get = |key: &str, width: usize| {
        rows.iter()
            .find(|(name, _)| *name == key)
            .map(|(_, values)| values)
            .filter(|v| v.len() == width * tokens.len() && v.iter().all(|x| x.is_finite()))
            .ok_or_else(|| std::io::Error::other(format!("invalid layer output {key}")))
    };
    if rows.len() != 5 {
        return Err(std::io::Error::other("expected five layer outputs"));
    }
    write!(
        out,
        "{{\"tokens\":{tokens:?},\"precision\":\"metal-f32-f16-kv\",\"model_sha256\":\"{digest}\",\"activations\":{{"
    )?;
    for (i, name) in ["000.residual", "013.residual", "027.residual", "final_norm"]
        .iter()
        .enumerate()
    {
        let sep = if i == 0 { "" } else { "," };
        write!(out, "{sep}\"{name}\":")?;
        write_matrix(out, get(name, 2048)?, 2048)?;
    }
    write!(out, "}},\"logits\":")?;
    write_matrix(out, get("logits", 151936)?, 151936)?;
    writeln!(out, "}}")
}

#[test]
fn full_stack_writer_requires_every_logit_and_named_residual() {
    let mut rows: Vec<_> = ["000.residual", "013.residual", "027.residual", "final_norm"]
        .into_iter()
        .map(|name| (name, vec![0.; 2048]))
        .collect();
    rows.push(("logits", vec![1.; 151936]));
    write_layers(&mut std::io::sink(), "fixture", &rows).unwrap();
    rows[4].1.pop();
    assert!(write_layers(&mut std::io::sink(), "fixture", &rows).is_err());
    rows[4].1.push(f32::NAN);
    assert!(write_layers(&mut std::io::sink(), "fixture", &rows).is_err());
    rows[4].1[151935] = 1.;
    rows[1].0 = "000.residual";
    assert!(write_layers(&mut std::io::sink(), "fixture", &rows).is_err());
}

#[test]
#[ignore = "requires explicit sequence release and a physical Mac correctness slot"]
fn pinned_layer_sequence() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions)
        || std::env::var("TETANUS_LAYER_SEQUENCE_RELEASE").as_deref() != Ok("1")
    {
        return Err("requires explicit layer sequence release and optimized build".into());
    }
    let path =
        std::env::var_os("TETANUS_LAYER_SEQUENCE_TRACE").ok_or("missing trace destination")?;
    let mut trace =
        std::io::BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    let (bytes, digest) = first_token_slice::pinned::verified_model()?;
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64)?;
    write!(trace, "{{")?;
    for chunks in [&[3_usize][..], &[1, 1, 1], &[1, 2], &[2, 1]] {
        let key = chunks
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("+");
        if chunks.len() > 1 {
            write!(trace, ",")?;
        }
        write!(trace, "\"{key}\":")?;
        let rows = metal_zero::all_layers::run_sequence(&bytes, &header, chunks)?;
        write_layer_rows(&mut trace, digest, &rows, &[0, 42, 42])?;
    }
    writeln!(trace, "}}")?;
    trace.flush()?;
    Ok(())
}

#[test]
fn sequence_matrix_keeps_signed_zero_and_row_boundaries() {
    let mut out = Vec::new();
    write_matrix(&mut out, &[1., -0., 2., 3., 4., 5.], 2).unwrap();
    assert_eq!(out, b"[[1.0, -0.0],[2.0, 3.0],[4.0, 5.0]]");
}

#[test]
#[ignore = "requires a reviewed memory policy and an exclusive physical Mac slot"]
fn observed_layer_sequence() -> Result<(), Box<dyn std::error::Error>> {
    use super::metal_zero::all_layers::{MetalObservation, run_sequence_observed};
    use super::phase_log::PhaseLog;
    if cfg!(debug_assertions) || std::env::var("TETANUS_OBSERVATION_RELEASE").as_deref() != Ok("1")
    {
        return Err("requires explicit observation release and optimized build".into());
    }
    let commit = std::env::var("TETANUS_PHASE_COMMIT")?;
    let log_path = std::env::var_os("TETANUS_PHASE_LOG").ok_or("missing phase log")?;
    let path = std::env::var_os("TETANUS_OBSERVATION_TRACE").ok_or("missing trace destination")?;
    let mut trace =
        std::io::BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    let observer = MetalObservation::new()?;
    let mut log = PhaseLog::new(
        std::path::Path::new(&log_path),
        &commit,
        observer.registry_id(),
    )?;
    let allocated = || observer.allocated_bytes();
    log.record("baseline", None, None, allocated)?;
    let (bytes, digest) = first_token_slice::pinned::verified_model()?;
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64)?;
    log.record("verified_source", None, None, allocated)?;
    write!(trace, "{{")?;
    for (ordinal, chunks) in [&[3_usize][..], &[1, 1, 1], &[1, 2], &[2, 1]]
        .into_iter()
        .enumerate()
    {
        let key = chunks
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("+");
        if ordinal != 0 {
            write!(trace, ",")?;
        }
        write!(trace, "\"{key}\":")?;
        {
            let rows = run_sequence_observed(&bytes, &header, chunks, &observer, |phase, end| {
                log.record(phase, Some(ordinal), end, allocated)
            })?;
            write_layer_rows(&mut trace, digest, &rows, &[0, 42, 42])?;
            trace.flush()?;
        }
        log.record("serialized", Some(ordinal), None, allocated)?;
    }
    writeln!(trace, "}}")?;
    trace.flush()?;
    drop(header);
    drop(bytes);
    log.record("final", None, None, allocated)?;
    Ok(())
}

struct Rollout {
    expected: [u32; 3],
    selected: Vec<u32>,
}

impl Rollout {
    fn new(receipt: &str) -> std::io::Result<Self> {
        let invalid = || std::io::Error::other("expected three frozen vocabulary IDs");
        let expected = receipt
            .split(',')
            .map(|s| {
                let id = s.parse::<u32>().map_err(|_| invalid())?;
                if id >= 151936 || id.to_string() != s {
                    return Err(invalid());
                }
                Ok(id)
            })
            .collect::<std::io::Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| invalid())?;
        Ok(Self {
            expected,
            selected: Vec::with_capacity(3),
        })
    }

    fn select(&mut self, position: usize, logits: &[f32]) -> std::io::Result<u32> {
        if position != self.selected.len() || position >= 3 || logits.len() != 151936 {
            return Err(std::io::Error::other(
                "invalid greedy position or row width",
            ));
        }
        // Compute the winner before consulting the independent stop control.
        let id = tetanus_engine::greedy(logits, tetanus_engine::TokenFilter::ExcludeEog(&[]))
            .map_err(|_| std::io::Error::other("invalid full greedy row"))?;
        if id != self.expected[position] {
            return Err(std::io::Error::other(format!(
                "greedy divergence at position {position}: selected {id}, expected {}",
                self.expected[position]
            )));
        }
        self.selected.push(id);
        Ok(id)
    }

    fn inputs(&self) -> std::io::Result<[u32; 3]> {
        match self.selected.as_slice() {
            &[a, b, _] => Ok([0, a, b]),
            _ => Err(std::io::Error::other("incomplete rollout")),
        }
    }
}

#[test]
fn rollout_uses_only_matching_winners_and_never_feeds_the_last_draw() {
    for bad in ["1,2", "1,2,3,4", "1,2,151936", "1,-2,3", "01,2,3"] {
        assert!(Rollout::new(bad).is_err());
    }
    let mut row = vec![-1.; 151936];
    row[7] = 1.;
    row[9] = 1.;
    let mut controller = Rollout::new("7,7,9").unwrap();
    assert!(controller.select(1, &row).is_err());
    assert!(controller.select(0, &row[..151935]).is_err());
    row[0] = f32::NEG_INFINITY;
    assert!(controller.select(0, &row).is_err());
    row[0] = -1.;
    assert_eq!(controller.select(0, &row).unwrap(), 7);
    assert_eq!(controller.select(1, &row).unwrap(), 7);
    assert!(controller.inputs().is_err());
    row[9] = 2.;
    assert_eq!(controller.select(2, &row).unwrap(), 9);
    assert_eq!(controller.inputs().unwrap(), [0, 7, 7]);
    assert!(controller.select(3, &row).is_err());
    let mut divergent = Rollout::new("7,7,9").unwrap();
    assert!(divergent.select(0, &row).is_err());
    assert!(divergent.selected.is_empty());
}

#[test]
#[ignore = "requires a frozen independent oracle and exclusive physical Mac grant"]
fn observed_greedy_rollout() -> Result<(), Box<dyn std::error::Error>> {
    use super::metal_zero::all_layers::{MetalObservation, run_rollout_observed};
    use super::phase_log::PhaseLog;
    if cfg!(debug_assertions) || std::env::var("TETANUS_ROLLOUT_RELEASE").as_deref() != Ok("1") {
        return Err("requires rollout release and optimized build".into());
    }
    let mut controller = Rollout::new(&std::env::var("TETANUS_ROLLOUT_EXPECTED")?)?;
    let commit = std::env::var("TETANUS_PHASE_COMMIT")?;
    let log_path = std::env::var_os("TETANUS_PHASE_LOG").ok_or("missing phase log")?;
    let path = std::env::var_os("TETANUS_ROLLOUT_TRACE").ok_or("missing trace destination")?;
    let mut trace =
        std::io::BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    let observer = MetalObservation::new()?;
    let mut log = PhaseLog::rollout(
        std::path::Path::new(&log_path),
        &commit,
        observer.registry_id(),
    )?;
    let allocated = || observer.allocated_bytes();
    log.record("baseline", None, None, allocated)?;
    let (bytes, digest) = first_token_slice::pinned::verified_model()?;
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64)?;
    log.record("verified_source", None, None, allocated)?;
    {
        let rows = run_rollout_observed(
            &bytes,
            &header,
            &observer,
            |phase, end| log.record(phase, Some(0), end, allocated),
            |position, logits| controller.select(position, logits),
        )?;
        write!(trace, "{{\"selected\":{:?},\"trace\":", controller.selected)?;
        write_layer_rows(&mut trace, digest, &rows, &controller.inputs()?)?;
        writeln!(trace, "}}")?;
        trace.flush()?;
    }
    log.record("serialized", Some(0), None, allocated)?;
    drop(header);
    drop(bytes);
    log.record("final", None, None, allocated)?;
    Ok(())
}
