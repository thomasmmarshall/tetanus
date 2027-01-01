use std::io::{self, BufWriter, Write};
use std::path::Path;

use tetanus_reference::gguf::{Trace, qwen3_1_7b, qwen3_1_7b_cached};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [
        model,
        tokens_flag,
        tokens,
        layers_flag,
        layers,
        options @ ..,
    ] = args.as_slice()
    else {
        return Err(usage().into());
    };
    if tokens_flag != "--tokens" || layers_flag != "--layers" {
        return Err(usage().into());
    }
    let tokens = parse_ids(tokens)?;
    let layers = parse_ids(layers)?;
    let trace = match options {
        [] => qwen3_1_7b(Path::new(model), &tokens, &layers),
        [flag, chunks] if flag == "--chunks" => {
            qwen3_1_7b_cached(Path::new(model), &tokens, &layers, &parse_ids(chunks)?)
        }
        _ => return Err(usage().into()),
    }
    .map_err(|error| format!("{}: {error}", Path::new(model).display()))?;
    let mut output = BufWriter::new(io::stdout().lock());
    write_trace(&mut output, &trace)?;
    output.flush()?;
    Ok(())
}

fn usage() -> &'static str {
    "usage: qwen3_gguf MODEL --tokens ID[,ID...] --layers INDEX[,INDEX...] [--chunks LENGTH[,LENGTH...]]"
}

fn parse_ids(values: &std::ffi::OsStr) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    Ok(values
        .to_str()
        .ok_or_else(usage)?
        .split(',')
        .map(str::parse::<usize>)
        .collect::<Result<_, _>>()?)
}

fn write_trace(mut output: impl Write, trace: &Trace) -> io::Result<()> {
    // Only internally generated keys and finite numbers reach this writer.
    writeln!(output, "{{\"tokens\":{:?},\"activations\":{{", trace.tokens)?;
    for (index, (key, rows)) in trace.activations.iter().enumerate() {
        if index > 0 {
            writeln!(output, ",")?;
        }
        write!(output, "\"{key}\":{rows:?}")?;
    }
    writeln!(output, "\n}},\"logits\":{:?}}}", trace.logits)
}
