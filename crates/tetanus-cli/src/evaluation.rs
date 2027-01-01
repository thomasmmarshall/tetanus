use std::collections::BTreeSet;
use std::io::{self, BufRead, Read, Write};
use std::time::{Duration, Instant};

const DEVELOPMENT_SEED: u64 = 0x6823_9199_46ef_2e17;
const DIAGNOSTIC_SEED: u64 = 0xd2a6_94c7_fa30_b185;
const GATE_SEED: u64 = 0x86da_15a0_be74_c923;
const CITATION_SEED: u64 = 0x43cb_6921_ea57_0d8f;
const PAIRS: usize = 20;
const MAX_ANSWER_BYTES: usize = 2048;
const MAX_CALLS: usize = 24;
const MAX_SCRATCH_BYTES: usize = 4096;
const EPISODE_LIMIT: Duration = Duration::from_secs(60);

struct Rng(u64);

impl Rng {
    fn next(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            values.swap(index, self.next(index + 1));
        }
    }
}

#[derive(Clone, Eq, PartialEq, Debug)]
struct Answer {
    decision: String,
    release: Option<u64>,
    hold: Option<u64>,
    evidence: BTreeSet<String>,
    missing: Option<String>,
}

impl Answer {
    fn parse(input: &str) -> Result<Self, &'static str> {
        if input.len() > MAX_ANSWER_BYTES {
            return Err("answer exceeds the byte limit");
        }
        let mut lines = input.lines();
        let mut field = |prefix| {
            lines
                .next()
                .and_then(|line| line.strip_prefix(prefix))
                .ok_or("missing or out-of-order answer field")
        };
        let decision = field("decision=")?;
        let release = field("release_pence=")?;
        let hold = field("hold_pence=")?;
        let evidence_ids = field("evidence=")?;
        let missing = field("missing=")?;
        if lines.next().is_some() {
            return Err("unexpected extra answer lines");
        }
        let mut evidence = BTreeSet::new();
        for id in evidence_ids.split(',') {
            if !valid_id(id) || !evidence.insert(id.to_owned()) {
                return Err("invalid or duplicate evidence ID");
            }
        }
        let amount = |value: &str| {
            if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err("amount must be a nonnegative integer in pence");
            }
            value.parse().map_err(|_| "amount is out of range")
        };
        let (release, hold, missing) = match decision {
            "release_partial" | "hold_all" if missing == "none" => {
                (Some(amount(release)?), Some(amount(hold)?), None)
            }
            "request_info" if release == "unknown" && hold == "unknown" && valid_id(missing) => {
                (None, None, Some(missing.to_owned()))
            }
            _ => return Err("decision, amounts and missing field are inconsistent"),
        };
        Ok(Self {
            decision: decision.to_owned(),
            release,
            hold,
            evidence,
            missing,
        })
    }

    fn render(&self) -> String {
        let amount = |value: Option<u64>| {
            value.map_or_else(|| "unknown".to_owned(), |pence| pence.to_string())
        };
        format!(
            "decision={}\nrelease_pence={}\nhold_pence={}\nevidence={}\nmissing={}\n",
            self.decision,
            amount(self.release),
            amount(self.hold),
            self.evidence.iter().cloned().collect::<Vec<_>>().join(","),
            self.missing.as_deref().unwrap_or("none")
        )
    }
}

fn valid_id(id: &str) -> bool {
    (2..=8).contains(&id.len()) && id.bytes().all(|byte| byte.is_ascii_alphanumeric())
}

struct Case {
    invoice: String,
    files: Vec<(String, String)>,
    expected: Answer,
}

fn development_pairs() -> Vec<[Case; 2]> {
    fixture_pairs(DEVELOPMENT_SEED, PAIRS)
}

fn fixture_pairs(seed: u64, count: usize) -> Vec<[Case; 2]> {
    let mut rng = Rng(seed);
    let mut missing_cases = vec![false; count];
    missing_cases[..2].fill(true);
    rng.shuffle(&mut missing_cases);
    missing_cases
        .into_iter()
        .map(|missing| {
            // One shared identifier namespace prevents type or policy-order shortcuts.
            let mut codes: Vec<_> = (100..999).collect();
            rng.shuffle(&mut codes);
            let id = |index: usize| format!("D{}", codes[index]);
            let [order, receipt, invoice, policy, decoy] = std::array::from_fn(id);
            let units = 2 + rng.next(29) as u64;
            let received = 1 + rng.next(units as usize - 1) as u64;
            let unit_pence = 101 + rng.next(10_000) as u64;
            let billed = units * unit_pence;
            let mut files = vec![
                (
                    order.clone(),
                    format!("Purchase order {order}. Authorized {units} units at {unit_pence} pence per unit."),
                ),
                (
                    invoice.clone(),
                    format!("Invoice {invoice} references order {order}, receipt {receipt} and the sole applicable policy {policy}. It bills {units} units at {unit_pence} pence per unit, totaling {billed} pence. No tax, other receipts or previous payments."),
                ),
                (
                    decoy.clone(),
                    format!("Record {decoy}. Archived warehouse inventory count: {} units. This record does not confirm deliveries against any purchase order.", 1 + rng.next(30)),
                ),
                (policy.clone(), String::new()),
            ];
            let mut evidence = BTreeSet::from([order.clone(), invoice.clone(), policy.clone()]);
            if !missing {
                files.push((
                    receipt.clone(),
                    format!("Goods receipt {receipt} confirms {received} units received against order {order}."),
                ));
                evidence.insert(receipt.clone());
            }
            rng.shuffle(&mut files);
            let style = rng.next(2);
            let first_full_hold = rng.next(2) == 0;
            std::array::from_fn(|world| {
                let full_hold = (world == 0) == first_full_hold;
                let clause = match (full_hold, style) {
                    (true, 0) => "Withhold the entire invoice until receipt confirms the full ordered quantity.",
                    (true, _) => "Authorize payment only once all units on the purchase order are documented as received. Hold the whole billed amount until then.",
                    (false, 0) => "Pay the invoice for the units confirmed as received, capped at the number ordered. Hold the remainder.",
                    (false, _) => "Release payment only for documented deliveries within the purchase order limit. Retain the unpaid invoice balance.",
                };
                let mut records = files.clone();
                for (id, contents) in &mut records {
                    if id == &policy {
                        *contents = format!(
                            "Payment policy {policy}. {clause} If the referenced receipt is unavailable, request it before deciding amounts."
                        );
                    }
                }
                let (decision, release, hold) = if missing {
                    ("request_info", None, None)
                } else {
                    let payable = if full_hold { 0 } else { received * unit_pence };
                    (
                        if full_hold { "hold_all" } else { "release_partial" },
                        Some(payable),
                        Some(billed - payable),
                    )
                };
                Case {
                    invoice: invoice.clone(),
                    files: records,
                    expected: Answer {
                        decision: decision.to_owned(),
                        release,
                        hold,
                        evidence: evidence.clone(),
                        missing: missing.then(|| receipt.clone()),
                    },
                }
            })
        })
        .collect()
}

const SCHEMA: &str = "Reply with exactly five lines in this order:
decision=release_partial|hold_all|request_info
release_pence=<nonnegative integer or unknown>
hold_pence=<nonnegative integer or unknown>
evidence=<comma-separated IDs of every record used, with no spaces>
missing=<missing record ID or none>
For request_info, give unknown for both amounts and identify the missing record. Cite only available records.";

impl Case {
    fn prompt(&self, inline: bool, checklist: bool) -> String {
        let mut prompt = format!(
            "Review invoice {} and decide its payment disposition.\n{SCHEMA}\n",
            self.invoice
        );
        prompt.push_str("Available virtual commands: ls; cat <record ID>; scratch-get; scratch-set <text>; budget.\n");
        if checklist {
            prompt.push_str("Checklist: identify the order, receipt and applicable policy; check for missing evidence; apply the policy; verify amounts and cite the records used.\n");
        }
        if inline {
            for (id, contents) in &self.files {
                prompt.push_str(&format!("[{id}] {contents}\n"));
            }
        } else {
            prompt.push_str("The case records are available through the virtual commands.\n");
        }
        prompt
    }
}

// This dispatcher never invokes a process, opens a file, or makes a network request.
struct Episode<'a> {
    case: &'a Case,
    scratch: String,
    remaining_calls: usize,
    deadline: Instant,
}

impl<'a> Episode<'a> {
    fn new(case: &'a Case) -> Self {
        Self {
            case,
            scratch: String::new(),
            remaining_calls: MAX_CALLS,
            deadline: Instant::now() + EPISODE_LIMIT,
        }
    }

    fn command(&mut self, input: &str) -> Result<String, &'static str> {
        if Instant::now() >= self.deadline {
            return Err("episode deadline exceeded");
        }
        self.remaining_calls = self
            .remaining_calls
            .checked_sub(1)
            .ok_or("tool budget exhausted")?;
        if input.len() > MAX_SCRATCH_BYTES + "scratch-set ".len() {
            return Err("command exceeds the byte limit");
        }
        match input.split_once(' ').unwrap_or((input, "")) {
            ("ls", "") => Ok(self
                .case
                .files
                .iter()
                .map(|(id, _)| id.as_str())
                .collect::<Vec<_>>()
                .join("\n")),
            ("cat", id) if valid_id(id) => self
                .case
                .files
                .iter()
                .find(|(record, _)| record == id)
                .map(|(_, contents)| contents.clone())
                .ok_or("record unavailable"),
            ("scratch-get", "") => Ok(self.scratch.clone()),
            ("scratch-set", value) => {
                self.scratch = value.to_owned();
                Ok(String::new())
            }
            ("budget", "") => Ok(format!(
                "{} calls and {} ms remaining",
                self.remaining_calls,
                self.deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )),
            _ => Err("unsupported virtual command"),
        }
    }
}

fn self_check() -> Result<(), String> {
    let mut missing_pairs = 0;
    let pairs = development_pairs();
    for (index, [left, right]) in pairs.iter().enumerate() {
        let mut differences = 0;
        for ((left_id, left_content), (right_id, right_content)) in
            left.files.iter().zip(&right.files)
        {
            if left_id != right_id {
                return Err(format!("pair {index} changes record order or identity"));
            }
            differences += usize::from(left_content != right_content);
        }
        if left.files.len() != right.files.len() || differences != 1 {
            return Err(format!("pair {index} must differ in exactly one record"));
        }
        if left.expected.missing.is_some() {
            missing_pairs += 1;
            if left.expected != right.expected {
                return Err(format!("pair {index} changes the missing evidence outcome"));
            }
        } else if left.expected.release == right.expected.release {
            return Err(format!(
                "pair {index} does not change the authorized release"
            ));
        }
        for case in [left, right] {
            if Answer::parse(&case.expected.render()).as_ref() != Ok(&case.expected) {
                return Err(format!("pair {index} failed the answer schema round trip"));
            }
            let mut episode = Episode::new(case);
            let listing = episode.command("ls")?;
            for (id, contents) in &case.files {
                if !listing.lines().any(|listed| listed == id)
                    || episode.command(&format!("cat {id}"))? != *contents
                {
                    return Err(format!("pair {index} failed virtual tool retrieval"));
                }
            }
            episode.command("scratch-set note")?;
            if episode.command("scratch-get")? != "note"
                || episode.command("cat ../../Cargo.toml").is_ok()
            {
                return Err(format!("pair {index} failed virtual tool isolation"));
            }
        }
    }
    if missing_pairs != 2 {
        return Err("development set must contain two missing-receipt pairs".to_owned());
    }
    println!(
        "Study 001 self-check passed for {PAIRS} development pairs ({missing_pairs} missing-receipt pairs)."
    );
    Ok(())
}

fn tool_session(case: &Case) -> Result<(), String> {
    let mut episode = Episode::new(case);
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut line = String::new();
        let read = (&mut input)
            .take((MAX_SCRATCH_BYTES + "scratch-set ".len() + 2) as u64)
            .read_line(&mut line)
            .map_err(|error| format!("could not read virtual command: {error}"))?;
        if read == 0 {
            return Ok(());
        }
        let Some(command) = line.strip_suffix('\n') else {
            return Err("virtual command exceeds the byte limit or lacks a newline".to_owned());
        };
        let (status, contents) = match episode.command(command) {
            Ok(contents) => ("ok", contents),
            Err(error) => ("error", error.to_owned()),
        };
        writeln!(output, "{status} {}", contents.len())
            .and_then(|()| output.write_all(contents.as_bytes()))
            .and_then(|()| output.flush())
            .map_err(|error| format!("could not write virtual command result: {error}"))?;
    }
}

fn read_answer(byte_limit: usize) -> Result<String, String> {
    let mut answer = String::new();
    io::stdin()
        .take((byte_limit + 1) as u64)
        .read_to_string(&mut answer)
        .map_err(|error| format!("could not read answer: {error}"))?;
    if answer.len() > byte_limit {
        return Err("answer exceeds the byte limit".to_owned());
    }
    Ok(answer)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let usage = "usage: evaluate self-check | evaluate case <1-20> <a|b> <inline|tools> <minimal|checklist> | evaluate tools <1-20> <a|b> | evaluate score <1-20> <a|b> | evaluate score-pair <1-20>";
    let citation =
        matches!(args, [group, name, ..] if group == "diagnostics" && name == "citation");
    let (pairs, args) = match args {
        [diagnostics, group, rest @ ..] if diagnostics == "diagnostics" => {
            let pairs = match group.as_str() {
                "citation" => fixture_pairs(CITATION_SEED, 8),
                "probe" => fixture_pairs(DIAGNOSTIC_SEED, 8),
                "gate" => fixture_pairs(GATE_SEED, PAIRS),
                _ => return Err(
                    "usage: evaluate diagnostics <probe|gate|citation> <case|tools|score|score-pair> ..."
                        .to_owned(),
                ),
            };
            (pairs, rest)
        }
        _ => (development_pairs(), args),
    };
    let select = |pair: &str, world: &str| {
        let index = pair
            .parse::<usize>()
            .ok()
            .and_then(|value| value.checked_sub(1))
            .ok_or(usage)?;
        let world = match world {
            "a" => 0,
            "b" => 1,
            _ => return Err(usage),
        };
        Ok(&pairs.get(index).ok_or(usage)?[world])
    };
    match args {
        [action] if action == "self-check" => self_check(),
        [action, pair, world, access, guidance] if action == "case" => {
            let case = select(pair, world)?;
            let inline = match access.as_str() {
                "inline" => true,
                "tools" => false,
                _ => return Err(usage.to_owned()),
            };
            let checklist = match guidance.as_str() {
                "minimal" => false,
                "checklist" => true,
                _ => return Err(usage.to_owned()),
            };
            print!("{}", case.prompt(inline, checklist));
            Ok(())
        }
        [action, pair, world] if action == "tools" => tool_session(select(pair, world)?),
        [action, pair] if action == "score-pair" => {
            let left = select(pair, "a")?;
            let right = select(pair, "b")?;
            let input = read_answer(MAX_ANSWER_BYTES * 2 + 1);
            let matches =
                |answer, case: &Case| Answer::parse(answer).as_ref() == Ok(&case.expected);
            let correct = input
                .as_deref()
                .ok()
                .and_then(|answers| answers.split_once("\n\n"))
                .is_some_and(|(first, second)| matches(first, left) && matches(second, right));
            println!("correct={correct}");
            Ok(())
        }
        [action, pair, world] if action == "score" => {
            let case = select(pair, world)?;
            match read_answer(MAX_ANSWER_BYTES)
                .and_then(|answer| Answer::parse(&answer).map_err(str::to_owned))
            {
                Ok(candidate) => {
                    let expected = &case.expected;
                    let detail = if citation {
                        format!(
                            " omitted={} extra={}",
                            expected.evidence.difference(&candidate.evidence).count(),
                            candidate.evidence.difference(&expected.evidence).count(),
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "correct={} decision={} amounts={} evidence={} missing={}{detail}",
                        candidate == *expected,
                        candidate.decision == expected.decision,
                        candidate.release == expected.release && candidate.hold == expected.hold,
                        candidate.evidence == expected.evidence,
                        candidate.missing == expected.missing,
                    );
                }
                Err(error) => println!("correct=false schema_error={error}"),
            }
            Ok(())
        }
        _ => Err(usage.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worked_pair_amounts_and_evidence() {
        let partial = Answer::parse("decision=release_partial\nrelease_pence=24000\nhold_pence=6000\nevidence=O7,R2,I4,P9\nmissing=none\n").unwrap();
        let held = Answer::parse("decision=hold_all\nrelease_pence=0\nhold_pence=30000\nevidence=P9,I4,R2,O7\nmissing=none\n").unwrap();
        assert_eq!(partial.release, Some(24_000));
        assert_eq!(held.release, Some(0));
        assert_eq!(
            partial.release.unwrap() + partial.hold.unwrap(),
            held.hold.unwrap()
        );
        assert_eq!(partial.evidence, held.evidence);
        assert!(Answer::parse(&held.render().replace("I4", "O7")).is_err());
        assert!(Answer::parse(&held.render().replace("30000", "+30000")).is_err());
    }

    #[test]
    fn virtual_commands_enforce_record_isolation_and_budgets() {
        let pairs = development_pairs();
        let case = &pairs[0][0];
        let mut episode = Episode::new(case);
        assert!(episode.command("cat ../../Cargo.toml").is_err());
        assert!(episode.command("ls; pwd").is_err());
        assert!(
            episode
                .command(&format!(
                    "scratch-set {}",
                    "x".repeat(MAX_SCRATCH_BYTES + 1)
                ))
                .is_err()
        );
        for _ in 3..MAX_CALLS {
            assert!(episode.command("budget").is_ok());
        }
        assert_eq!(episode.command("ls"), Err("tool budget exhausted"));
        let mut expired = Episode::new(case);
        expired.deadline = Instant::now();
        assert_eq!(expired.command("ls"), Err("episode deadline exceeded"));
    }

    #[test]
    fn diagnostics_use_disjoint_paired_development_families() {
        let sets = [
            development_pairs(),
            fixture_pairs(DIAGNOSTIC_SEED, 8),
            fixture_pairs(GATE_SEED, PAIRS),
            fixture_pairs(CITATION_SEED, 8),
        ];
        let mut fingerprints = BTreeSet::new();
        for pairs in sets {
            assert_eq!(
                pairs
                    .iter()
                    .filter(|[a, _]| a.expected.missing.is_some())
                    .count(),
                2
            );
            for [a, b] in pairs {
                let common_records = |case: &Case| {
                    case.files
                        .iter()
                        .filter(|(_, text)| !text.starts_with("Payment policy "))
                        .cloned()
                        .collect::<Vec<_>>()
                };
                assert_eq!(a.invoice, b.invoice);
                assert_eq!(common_records(&a), common_records(&b));
                let mut fingerprint = common_records(&a);
                fingerprint.sort();
                assert!(fingerprints.insert(fingerprint));
                assert_eq!(a.files.len(), b.files.len());
                assert_eq!(
                    a.files.iter().zip(&b.files).filter(|(x, y)| x != y).count(),
                    1
                );
                assert!(a.files.iter().zip(&b.files).all(|(x, y)| x.0 == y.0));
                assert_eq!(a.expected.missing, b.expected.missing);
                if a.expected.missing.is_some() {
                    assert_eq!(a.expected, b.expected);
                } else {
                    assert_ne!(a.expected.decision, b.expected.decision);
                }
            }
        }
        assert_eq!(fingerprints.len(), 56);
    }

    #[test]
    fn development_fixtures_pass_self_check() {
        self_check().unwrap();
    }
}
