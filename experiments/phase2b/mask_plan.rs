use std::env;
use std::error::Error;
use std::io::{self, BufRead, Write};

const USAGE: &str = "usage: mask-plan <random|magnitude|activation|differential> <layers> <width> <percent> <alignment> [seed]";

#[derive(Clone, Copy)]
enum Method {
    Random(u64),
    Magnitude,
    Activation,
    Differential,
}

struct Options {
    method: Method,
    layers: u32,
    width: u32,
    percent: u32,
    alignment: u32,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let [method, layers, width, percent, alignment, seed @ ..] = args else {
            return Err(USAGE.into());
        };
        let method = match (method.as_str(), seed) {
            ("random", [seed]) => {
                Method::Random(seed.parse().map_err(|_| "invalid unsigned 64-bit seed")?)
            }
            ("magnitude", []) => Method::Magnitude,
            ("activation", []) => Method::Activation,
            ("differential", []) => Method::Differential,
            _ => return Err(USAGE.into()),
        };
        let parse = |arg: &str, name: &str| {
            arg.parse::<u32>()
                .map_err(|_| format!("invalid unsigned 32-bit {name}"))
        };
        let options = Self {
            method,
            layers: parse(layers, "layer count")?,
            width: parse(width, "original width")?,
            percent: parse(percent, "cut percentage")?,
            alignment: parse(alignment, "alignment")?,
        };
        if options.layers == 0 || options.width == 0 || options.percent >= 100 {
            return Err("layer count and width must be positive and cut must be 0–99%".into());
        }
        if options.alignment == 0 || !options.width.is_multiple_of(options.alignment) {
            return Err("alignment must be positive and divide the original width".into());
        }
        Ok(options)
    }

    fn kept_width(&self) -> u32 {
        let target_removals = u64::from(self.width) * u64::from(self.percent) / 100;
        let width_before_alignment = self.width - target_removals as u32;
        width_before_alignment.div_ceil(self.alignment) * self.alignment
    }
}

// SplitMix64 stream for reproducible controls. Reject the incomplete range before reduction.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: u64) -> u64 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = self.0;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            value ^= value >> 31;
            if value >= threshold {
                return value % bound;
            }
        }
    }
}

fn removal_score(method: Method, row: &str, layer: u32, neuron: u32) -> Result<f64, String> {
    let mut fields = row.split('\t');
    let mut next_index = || fields.next().and_then(|value| value.parse::<u32>().ok());
    if next_index() != Some(layer) || next_index() != Some(neuron) {
        return Err(format!("expected layer {layer}, neuron {neuron}"));
    }
    let mut next_score = || {
        fields
            .next()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|score| score.is_finite() && *score >= 0.0)
            .ok_or_else(|| {
                format!("layer {layer}, neuron {neuron}: expected a finite nonnegative score")
            })
    };
    let first = next_score()?;
    let score = match method {
        Method::Magnitude | Method::Activation => -first,
        Method::Differential => first - next_score()?,
        Method::Random(_) => unreachable!("random masks do not use score rows"),
    };
    if fields.next().is_some() {
        return Err(format!(
            "layer {layer}, neuron {neuron}: extra score column"
        ));
    }
    Ok(score)
}

fn plan_masks(options: &Options, input: impl BufRead) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    let mut lines = input.lines();
    let mut random = match options.method {
        Method::Random(seed) => Some(Random(seed)),
        _ => None,
    };
    let remove = (options.width - options.kept_width()) as usize;
    let mut plan = Vec::new();

    for layer in 0..options.layers {
        // Order channels by which to remove first at any cut.
        let mut indices: Vec<_> = (0..options.width).collect();
        if let Some(random) = &mut random {
            for end in (1..indices.len()).rev() {
                let other = random.below(end as u64 + 1) as usize;
                indices.swap(end, other);
            }
        } else {
            let mut scores = Vec::new();
            for neuron in 0..options.width {
                let row = lines.next().ok_or_else(|| {
                    format!("missing scores for layer {layer}, neuron {neuron}")
                })??;
                scores.push(removal_score(options.method, &row, layer, neuron)?);
            }
            indices.sort_unstable_by(|&left, &right| {
                scores[right as usize]
                    .partial_cmp(&scores[left as usize])
                    .expect("removal scores are finite")
                    .then_with(|| left.cmp(&right))
            });
        }
        let mut kept = indices.split_off(remove);
        kept.sort_unstable();
        plan.push(kept);
    }
    if random.is_none() && lines.next().transpose()?.is_some() {
        return Err("unexpected score row after the final layer".into());
    }
    Ok(plan)
}

fn write_plan(output: &mut impl Write, options: &Options, plan: &[Vec<u32>]) -> io::Result<()> {
    let name = match options.method {
        Method::Random(_) => "random",
        Method::Magnitude => "magnitude",
        Method::Activation => "activation",
        Method::Differential => "differential",
    };
    write!(
        output,
        "# mask-plan-v1 method={name} layers={} width={} percent={} alignment={} kept={}",
        options.layers,
        options.width,
        options.percent,
        options.alignment,
        options.kept_width(),
    )?;
    if let Method::Random(seed) = options.method {
        write!(output, " seed={seed}")?;
    }
    writeln!(output)?;
    for (layer, indices) in plan.iter().enumerate() {
        write!(output, "{layer}")?;
        for index in indices {
            write!(output, "\t{index}")?;
        }
        writeln!(output)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let options = Options::parse(&args)?;
    let plan = plan_masks(&options, io::stdin().lock())?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    write_plan(&mut output, &options, &plan)?;
    Ok(output.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUTS: [u32; 5] = [5, 10, 20, 25, 40];

    fn args(command: &str) -> Vec<String> {
        command.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn validates_cli_options_and_rounds_removal_down() {
        let options = Options::parse(&args("random 1 16 40 4 17")).unwrap();
        assert_eq!(options.kept_width(), 12);
        let options = Options::parse(&args("random 1 4294967295 99 1 17")).unwrap();
        assert_eq!(options.kept_width(), 42_949_673);
        for invalid in [
            "random 0 16 40 4 1",
            "random 1 0 40 4 1",
            "random 1 16 40 0 1",
            "random 1 16 40 3 1",
            "random 1 16 100 4 1",
            "random 1 16 40 4",
            "random 1 16 40 4 -1",
            "activation 1 16 40 4 1",
        ] {
            assert!(Options::parse(&args(invalid)).is_err(), "{invalid}");
        }
    }

    #[test]
    fn matches_protocol_widths_at_each_cut() {
        for (width, removals) in [
            (3584, [179, 358, 716, 896, 1433]),
            (9728, [486, 972, 1945, 2432, 3891]),
        ] {
            for (percent, removed) in CUTS.into_iter().zip(removals) {
                let options =
                    Options::parse(&args(&format!("random 1 {width} {percent} 1 17"))).unwrap();
                assert_eq!(options.kept_width(), width - removed);
            }
        }
    }

    #[test]
    fn fixed_seed_produces_canonical_nested_per_layer_masks() {
        let mut options = Options::parse(&args("random 2 40 0 2 17")).unwrap();
        let mut previous = plan_masks(&options, io::empty()).unwrap();
        let identity: Vec<_> = (0..40).collect();
        assert_eq!(previous, [identity.clone(), identity]);
        for percent in CUTS {
            options.percent = percent;
            let plan = plan_masks(&options, io::empty()).unwrap();
            for (old, new) in previous.iter().zip(&plan) {
                assert_eq!(new.len(), options.kept_width() as usize);
                assert!(new.windows(2).all(|ids| ids[0] < ids[1]));
                assert!(new.iter().all(|id| old.binary_search(id).is_ok()));
            }
            previous = plan;
        }
        let mut text = Vec::new();
        let options = Options::parse(&args("random 2 8 25 2 17")).unwrap();
        let plan = plan_masks(&options, io::empty()).unwrap();
        write_plan(&mut text, &options, &plan).unwrap();
        assert_eq!(
            String::from_utf8(text).unwrap(),
            "# mask-plan-v1 method=random layers=2 width=8 percent=25 alignment=2 kept=6 seed=17\n0\t0\t1\t2\t3\t5\t6\n1\t0\t2\t3\t5\t6\t7\n"
        );
    }

    #[test]
    fn magnitude_and_activation_remove_low_scores_and_resolve_ties_by_index() {
        for method in ["magnitude", "activation"] {
            let options = Options::parse(&args(&format!("{method} 1 4 25 1"))).unwrap();
            let scores = "0\t0\t3\n0\t1\t-0.0\n0\t2\t0.0\n0\t3\t2\n";
            assert_eq!(
                plan_masks(&options, scores.as_bytes()).unwrap(),
                [vec![0, 2, 3]]
            );
        }
    }

    #[test]
    fn differential_removes_factual_channels_before_reasoning_channels() {
        let options = Options::parse(&args("differential 1 4 50 1")).unwrap();
        let scores = "0\t0\t4\t0\n0\t1\t8\t8\n0\t2\t5\t8\n0\t3\t5\t1\n";
        assert_eq!(
            plan_masks(&options, scores.as_bytes()).unwrap(),
            [vec![1, 2]]
        );
    }

    #[test]
    fn rejects_incomplete_out_of_order_and_invalid_scores() {
        let options = Options::parse(&args("differential 1 2 0 1")).unwrap();
        for invalid in [
            "0\t0\t1\t1\n",
            "0\t1\t1\t1\n0\t0\t1\t1\n",
            "0\t0\t1\t1\n0\t0\t1\t1\n",
            "0\t0\t1\t1\n1\t0\t1\t1\n",
            "0\t0\tinf\t1\n0\t1\t1\t1\n",
            "0\t0\t1\tNaN\n0\t1\t1\t1\n",
            "0\t0\t1\t-1\n0\t1\t1\t1\n",
            "0\t0\t1\t1\n0\t1\t1\n",
            "0\t0\t1\t1\n0\t1\t1\t1\t1\n",
            "0\t0\t1\t1\n0\t1\t1\t1\n0\t2\t1\t1\n",
        ] {
            assert!(
                plan_masks(&options, invalid.as_bytes()).is_err(),
                "{invalid:?}"
            );
        }
    }

    #[test]
    fn synthetic_activation_and_magnitude_masks_on_held_out_inputs() {
        const WIDTH: usize = 4;
        let gate = [[1.0, 0.0, 0.0, 0.0, 0.0]; WIDTH];
        let up: [[f64; 5]; WIDTH] =
            std::array::from_fn(|channel| std::array::from_fn(|i| f64::from(i == channel + 1)));
        let diagonal = [6.0, 5.0, 2.0, 1.0];
        let project = |row: [f64; WIDTH], kept: &[u32]| -> [f64; WIDTH] {
            let masked = std::array::from_fn::<_, WIDTH, _>(|i| {
                if kept.contains(&(i as u32)) {
                    row[i]
                } else {
                    0.0
                }
            });
            std::array::from_fn(|i| diagonal[i] * masked[i])
        };
        let activate = |tail: [f64; WIDTH]| -> [f64; WIDTH] {
            let input = [1.0, tail[0], tail[1], tail[2], tail[3]];
            let dot =
                |weights: [f64; 5]| weights.iter().zip(input).map(|(w, x)| w * x).sum::<f64>();
            std::array::from_fn(|i| {
                let g = dot(gate[i]);
                (g / (1.0 + (-g).exp())) * dot(up[i])
            })
        };
        let calibration = [[1.0, -2.0, 5.0, -6.0], [-1.0, 2.0, -5.0, 6.0]].map(activate);
        let magnitude = std::array::from_fn(|i: usize| {
            gate[i].iter().chain(&up[i]).map(|w| w * w).sum::<f64>() + diagonal[i] * diagonal[i]
        });
        let activation = std::array::from_fn(|i| {
            calibration.iter().map(|row| row[i].abs()).sum::<f64>() / calibration.len() as f64
        });
        let plan = |method: &str, scores: [f64; WIDTH]| {
            let args = args(&format!("{method} 1 {WIDTH} 50 1"));
            let options = Options::parse(&args).unwrap();
            let scores: String = scores
                .iter()
                .enumerate()
                .map(|(i, s)| format!("0\t{i}\t{s}\n"))
                .collect();
            plan_masks(&options, scores.as_bytes()).unwrap().remove(0)
        };
        let magnitude_mask = plan("magnitude", magnitude);
        let activation_mask = plan("activation", activation);
        assert_eq!(magnitude_mask, [0, 1]);
        assert_eq!(activation_mask, [2, 3]);

        let gain = 1.0 / (1.0 + (-1.0_f64).exp());
        for (inputs, expected) in [
            (
                [[1.0, 1.0, -7.0, -8.0], [-1.0, -1.0, 7.0, 8.0]],
                [520.0, 122.0],
            ),
            (
                [[7.0, -8.0, 1.0, -1.0], [-7.0, 8.0, -1.0, 1.0]],
                [10.0, 6728.0],
            ),
        ] {
            let all = [0, 1, 2, 3];
            for (mask, expected) in [
                (&all[..], 0.0),
                (&magnitude_mask, expected[0]),
                (&activation_mask, expected[1]),
            ] {
                let mut residual = 0.0;
                for row in inputs.map(activate) {
                    let dense = project(row, &all);
                    let masked = project(row, mask);
                    for (i, (dense, masked)) in dense.into_iter().zip(masked).enumerate() {
                        let observed = (dense - masked).powi(2);
                        let predicted = if mask.contains(&(i as u32)) {
                            0.0
                        } else {
                            (diagonal[i] * row[i]).powi(2)
                        };
                        assert_eq!(observed, predicted);
                        residual += observed;
                    }
                }
                assert!((residual / (gain * gain) - expected).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn retained_indices_compact_gate_up_rows_and_down_columns() {
        fn dot(left: &[f64], right: &[f64]) -> f64 {
            left.iter().zip(right).map(|(a, b)| a * b).sum()
        }

        fn activations(gate: &[[f64; 2]], up: &[[f64; 2]], input: &[f64; 2]) -> Vec<f64> {
            gate.iter()
                .zip(up)
                .map(|(g, u)| {
                    let gate = dot(g, input);
                    gate / (1.0 + (-gate).exp()) * dot(u, input)
                })
                .collect()
        }

        let options = Options::parse(&args("differential 1 4 50 1")).unwrap();
        let scores = "0\t0\t0\t4\n0\t1\t8\t0\n0\t2\t5\t3\n0\t3\t1\t5\n";
        let plan = plan_masks(&options, scores.as_bytes()).unwrap();
        assert_eq!(plan, [vec![0, 3]]);
        let kept = [plan[0][0] as usize, plan[0][1] as usize];
        let gate = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
        let up = [[8.0, 6.0], [4.0, 2.0], [1.0, 3.0], [5.0, 7.0]];
        let down = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
        let sliced_gate = kept.map(|index| gate[index]);
        let sliced_up = kept.map(|index| up[index]);
        let sliced_down = down.map(|row| kept.map(|index| row[index]));

        for input in [[1.0, -0.5], [-0.25, 0.75], [0.5, 0.25]] {
            let mut masked = activations(&gate, &up, &input);
            masked[1] = 0.0;
            masked[2] = 0.0;
            let compacted = activations(&sliced_gate, &sliced_up, &input);
            let expected = down.map(|row| dot(&row, &masked));
            let actual = sliced_down.map(|row| dot(&row, &compacted));
            assert_eq!(actual, expected);
        }
    }
}
