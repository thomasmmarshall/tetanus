use std::process::Command;
use tetanus_engine::{Error, TokenFilter::*, greedy};

const EOG: [u32; 2] = [151_643, 151_645];

/// Study 002 selection for the registered vocabulary. An explicit allowed set
/// may include end-of-generation IDs. Unconstrained reasoning excludes both.
fn study_002_greedy(logits: &[f32], allowed: Option<&[u32]>) -> Result<u32, Error> {
    if logits.len() != 151_936 {
        return Err(Error::Shape);
    }
    greedy(
        logits,
        match allowed {
            Some(ids) => Allowed(ids),
            None => ExcludeEog(&EOG),
        },
    )
}

#[test]
fn signed_zero_duplicates_and_neighboring_scores() {
    for zeros in [[-0., 0.], [0., -0.]] {
        assert_eq!(greedy(&zeros, Allowed(&[1, 1, 0])), Ok(0));
        assert_eq!(greedy(&zeros, ExcludeEog(&[])), Ok(0));
        assert_eq!(greedy(&zeros, ExcludeEog(&[0, 0])), Ok(1));
    }
    assert_eq!(greedy(&[1., 1_f32.next_up()], Allowed(&[0, 1])), Ok(1));
    assert_eq!(greedy(&[f32::MIN; 2], ExcludeEog(&[0])), Ok(1));
}

#[test]
fn rejects_invalid_ids_empty_choices_and_nonfinite_eligible_logits() {
    assert_eq!(greedy(&[], ExcludeEog(&[])), Err(Error::Shape));
    for filter in [
        Allowed(&[]),
        Allowed(&[0, 2]),
        ExcludeEog(&[u32::MAX]),
        ExcludeEog(&[1, 0]),
    ] {
        assert_eq!(greedy(&[1., 0.], filter), Err(Error::Mask));
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for filter in [Allowed(&[0, 1]), ExcludeEog(&[])] {
            assert_eq!(greedy(&[0., bad], filter), Err(Error::NonFinite));
        }
        for filter in [Allowed(&[0]), ExcludeEog(&[1])] {
            assert_eq!(greedy(&[0., bad], filter), Ok(0));
        }
    }
}

#[test]
fn study_002_requires_complete_rows_and_exact_reasoning_exclusions() {
    let mut logits = vec![0.; 151_936];
    assert_eq!(
        study_002_greedy(&logits[..151_935], None),
        Err(Error::Shape)
    );
    assert_eq!(study_002_greedy(&logits, Some(&[])), Err(Error::Mask));
    logits[151_643] = f32::NAN;
    logits[151_645] = f32::NEG_INFINITY;
    // Every other ID must remain eligible.
    assert_eq!(study_002_greedy(&logits, None), Ok(0));
    logits[151_935] = f32::NEG_INFINITY;
    assert_eq!(study_002_greedy(&logits, None), Err(Error::NonFinite));
    logits[151_645] = 1.;
    assert_eq!(study_002_greedy(&logits, Some(&[151_645, 0])), Ok(151_645));
    logits.push(0.);
    assert_eq!(study_002_greedy(&logits, None), Err(Error::Shape));
}

#[test]
fn study_002_registered_draws() {
    // Let the standard library decode the shared JSON. Keep the registered
    // winners independent of the engine, without copying the policy machine.
    let rows = Command::new("python3")
        .args([
            "-I",
            "-B",
            "-c",
            r#"
import json, sys, pathlib
with open(sys.argv[1]) as stream:
    fixture = json.load(stream)
probes = json.loads(pathlib.Path(sys.argv[1]).with_name("token-probes.json").read_text())
assert fixture["eog"] == probes["eog"]
assert probes["vocab_size"] == 151936
for case in fixture["cases"]:
    for _, allowed, overrides, winner in case["rows"]:
        ids = fixture["eog"] if allowed is None else allowed
        print("exclude" if allowed is None else "allow", winner, len(ids), *ids,
              *(f"{key}:{value}" for key, value in overrides.items()))
"#,
        ])
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../experiments/002/live/replay.json"
        ))
        .output()
        .unwrap();
    assert!(
        rows.status.success(),
        "{}",
        String::from_utf8_lossy(&rows.stderr)
    );
    let text = String::from_utf8(rows.stdout).unwrap();
    assert_eq!(text.lines().count(), 12);
    let mut logits = vec![-10_f32; 151_936];
    for line in text.lines() {
        logits.fill(-10.);
        let mut fields = line.split_whitespace();
        let mode = fields.next().unwrap();
        let expected = fields.next().unwrap().parse().unwrap();
        let count = fields.next().unwrap().parse().unwrap();
        let ids: Vec<u32> = fields
            .by_ref()
            .take(count)
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(ids.len(), count);
        for assignment in fields {
            let (id, value) = assignment.split_once(':').unwrap();
            logits[id.parse::<usize>().unwrap()] = value.parse().unwrap();
        }
        let allowed = match mode {
            "allow" => Some(ids.as_slice()),
            "exclude" => {
                assert_eq!(ids, EOG);
                None
            }
            _ => panic!("unexpected selection mode"),
        };
        assert_eq!(study_002_greedy(&logits, allowed), Ok(expected), "{line}");
    }
}
