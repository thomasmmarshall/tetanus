mod oracle;

use oracle::{Depths, Literal, Rule};
use std::collections::BTreeMap;
use std::process::ExitCode;

const INSTRUCTIONS: &str = "Use only the assertions and rules below. An exclamation mark means explicit negation. In a rule, question-mark variables can be any names, and repeated variables must have the same name throughout that rule application. All premises separated by & must hold to derive the assertion after ->. Keep both signs if both are supported. Return exactly one label relative to the query: YES if only the query is supported, NO if only its opposite is supported, BOTH if both are supported, UNKNOWN if neither is supported.";

struct Family {
    id: &'static str,
    capability: &'static str,
    depth: usize,
    facts: &'static [&'static str],
    rules: &'static [&'static str],
    query: &'static str,
    decisive: Edit,
    distractors: &'static [&'static str],
    // Hand-worked (query depth, opposite depth), before and after the decisive edit.
    expected: [Depths; 2],
}

enum Edit {
    Fact(usize, &'static str),
    Rule(usize, &'static str),
}

const CALIBRATION: &[Family] = &[
    Family {
        id: "direct-tag",
        capability: "direct-support",
        depth: 0,
        facts: &["vusk(iri)"],
        rules: &[],
        query: "vusk(iri)",
        decisive: Edit::Fact(0, "!vusk(iri)"),
        distractors: &["vusk(ulo)", "!vusk(efa)"],
        expected: [(Some(0), None), (None, Some(0))],
    },
    Family {
        id: "negative-mark",
        capability: "direct-absence",
        depth: 0,
        facts: &["hob(ari)", "!jub(eko)"],
        rules: &[],
        query: "!jub(ari)",
        decisive: Edit::Fact(1, "!jub(ari)"),
        distractors: &["jub(oma)", "!jub(ula)"],
        expected: [(None, None), (Some(0), None)],
    },
];

const DEVELOPMENT: &[Family] = &[
    Family {
        id: "single-step",
        capability: "deduction",
        depth: 1,
        facts: &["drel(ona)", "dral(ina)"],
        rules: &["drel(?x) -> shen(?x)", "dral(?x) -> !shen(?x)"],
        query: "shen(ona)",
        decisive: Edit::Fact(0, "dral(ona)"),
        distractors: &["shen(ina)", "drel(ora)"],
        expected: [(Some(1), None), (None, Some(1))],
    },
    Family {
        id: "directed-chain",
        capability: "transitivity",
        depth: 2,
        facts: &["menk(ira,ova)", "menk(ova,uma)", "menk(uma,elo)"],
        rules: &["menk(?x,?y) & menk(?y,?z) -> menk(?x,?z)"],
        query: "menk(ira,elo)",
        decisive: Edit::Fact(1, "menk(uma,ova)"),
        distractors: &["menk(elo,ira)", "menk(iva,elo)"],
        expected: [(Some(2), None), (None, None)],
    },
    Family {
        id: "shared-witness",
        capability: "variable-binding",
        depth: 1,
        facts: &["sel(nia,ebi)", "vam(abi,sio)", "vam(ebi,lio)"],
        rules: &["sel(?x,?y) & vam(?y,?z) -> lem(?x,?z)"],
        query: "lem(nia,sio)",
        decisive: Edit::Fact(1, "vam(ebi,sio)"),
        distractors: &["lem(nia,tio)", "!lem(tia,sio)"],
        expected: [(None, None), (Some(1), None)],
    },
    Family {
        id: "branch-join",
        capability: "compositional-depth",
        depth: 3,
        facts: &["gir(tel)", "sol(tel)", "gir(ven)"],
        rules: &[
            "gir(?x) -> jix(?x)",
            "jix(?x) -> lon(?x)",
            "sol(?x) -> dux(?x)",
            "lon(?x) & dux(?x) -> fel(?x)",
        ],
        query: "fel(tel)",
        decisive: Edit::Fact(1, "sol(ven)"),
        distractors: &["fel(vin)", "!fel(vun)"],
        expected: [(Some(3), None), (None, None)],
    },
    Family {
        id: "local-conflict",
        capability: "contradiction",
        depth: 2,
        facts: &["rusk(ido)", "gath(ido)", "rusk(obu)", "gath(abu)"],
        rules: &[
            "rusk(?x) -> xal(?x)",
            "gath(?x) -> teir(?x)",
            "teir(?x) -> !xal(?x)",
        ],
        query: "xal(ido)",
        decisive: Edit::Fact(1, "gath(obu)"),
        distractors: &["!xal(iru)", "xal(iru)"],
        expected: [(Some(1), Some(2)), (Some(1), None)],
    },
    Family {
        id: "absent-premise",
        capability: "missing-information",
        depth: 1,
        facts: &["bot(ita)", "zad(ito)", "nef(itu)"],
        rules: &["bot(?x) & zad(?x) -> !fip(?x)", "nef(?x) -> fip(?x)"],
        query: "fip(ita)",
        decisive: Edit::Rule(0, "bot(?x) -> !fip(?x)"),
        distractors: &["fip(eta)", "!fip(etu)"],
        expected: [(None, None), (None, Some(1))],
    },
];

#[derive(Clone, Copy, Debug)]
enum Variant {
    Original,
    Decisive,
    Irrelevant,
    Distractor,
}

const VARIANTS: [Variant; 4] = [
    Variant::Original,
    Variant::Decisive,
    Variant::Irrelevant,
    Variant::Distractor,
];

impl Variant {
    fn name(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Decisive => "decisive",
            Self::Irrelevant => "irrelevant",
            Self::Distractor => "distractor",
        }
    }
}

struct Item {
    id: String,
    facts: Vec<&'static str>,
    rules: Vec<&'static str>,
    variant: Variant,
}

impl Item {
    fn new(family: &Family, variant: Variant) -> Self {
        let mut facts = family.facts.to_vec();
        let mut rules = family.rules.to_vec();
        facts.push(if matches!(variant, Variant::Irrelevant) {
            "kor(opo)"
        } else {
            "kor(ape)"
        });
        rules.push("kor(?x) -> mer(?x)");
        match variant {
            Variant::Decisive => match family.decisive {
                Edit::Fact(index, replacement) => facts[index] = replacement,
                Edit::Rule(index, replacement) => rules[index] = replacement,
            },
            Variant::Distractor => facts.extend_from_slice(family.distractors),
            Variant::Original | Variant::Irrelevant => {}
        }
        Self {
            id: format!("{}-{}", family.id, variant.name()),
            facts,
            rules,
            variant,
        }
    }

    fn prompt(&self, query: &str) -> String {
        format!(
            "{INSTRUCTIONS}\n\nAssertions:\n{}\n\nRules:\n{}\n\nQuery: {query}",
            self.facts.join("\n"),
            self.rules.join("\n"),
        )
    }

    fn solve(&self, query: &Literal) -> Depths {
        let facts = self.facts.iter().map(|fact| Literal::parse(fact));
        let rules = self
            .rules
            .iter()
            .map(|rule| Rule::parse(rule))
            .collect::<Vec<_>>();
        oracle::depths(facts, &rules, query)
    }
}

fn label(depths: Depths) -> &'static str {
    match depths {
        (Some(_), None) => "YES",
        (None, Some(_)) => "NO",
        (Some(_), Some(_)) => "BOTH",
        (None, None) => "UNKNOWN",
    }
}

fn depth_cell(depths: Depths) -> String {
    let show = |value: Option<usize>| value.map_or("-".into(), |depth| depth.to_string());
    format!("{}\t{}", show(depths.0), show(depths.1))
}

fn direct_label(facts: &[&str], query: &Literal) -> &'static str {
    let has = |target: &Literal| facts.iter().any(|fact| Literal::parse(fact) == *target);
    label((has(query).then_some(0), has(&query.opposite()).then_some(0)))
}

fn overlap_label(item: &Item, query: &Literal) -> &'static str {
    let has = |target: &Literal| {
        item.facts
            .iter()
            .chain(&item.rules)
            .flat_map(|line| line.split(" -> ").flat_map(|part| part.split(" & ")))
            .map(Literal::parse)
            .any(|literal| literal.same_signed_predicate(target))
    };
    label((has(query).then_some(0), has(&query.opposite()).then_some(0)))
}

fn run(mode: &str, families: &[Family]) {
    let header = match mode {
        "prompts" => "id\tfamily\tcapability\tvariant\tdepth\tprompt",
        "keys" => "id\tlabel",
        "proof-depths" => "id\tquery_depth\topposite_depth",
        "baselines" => "baseline\tvariant\tcorrect\ttotal",
        _ => unreachable!(),
    };
    println!("{header}");
    let mut counts = BTreeMap::<(&str, &str), (usize, usize)>::new();
    for family in families {
        let query = Literal::parse(family.query);
        let mut original_correct = BTreeMap::new();
        for variant in VARIANTS {
            let item = Item::new(family, variant);
            let depths = item.solve(&query);
            let hand = family.expected[usize::from(matches!(variant, Variant::Decisive))];
            assert_eq!(
                depths, hand,
                "oracle disagrees with hand key for {}",
                item.id
            );
            let prompt = item.prompt(family.query);
            assert!(!prompt.contains(['\t', '\r', '\\']));
            match mode {
                "prompts" => println!(
                    "{}\t{}\t{}\t{}\t{}\t{}",
                    item.id,
                    family.id,
                    family.capability,
                    item.variant.name(),
                    family.depth,
                    prompt.replace('\n', "\\n"),
                ),
                "keys" => println!("{}\t{}", item.id, label(depths)),
                "proof-depths" => println!("{}\t{}", item.id, depth_cell(depths)),
                "baselines" => {
                    for (name, guess) in [
                        ("always-yes", "YES"),
                        ("always-no", "NO"),
                        ("always-both", "BOTH"),
                        ("always-unknown", "UNKNOWN"),
                        ("direct-fact", direct_label(&item.facts, &query)),
                        ("predicate-overlap", overlap_label(&item, &query)),
                    ] {
                        let correct = guess == label(depths);
                        for cell in [variant.name(), "all"] {
                            let count = counts.entry((name, cell)).or_default();
                            count.0 += usize::from(correct);
                            count.1 += 1;
                        }
                        let pair = match variant {
                            Variant::Original => {
                                original_correct.insert(name, correct);
                                continue;
                            }
                            Variant::Decisive => "decisive-pair",
                            Variant::Irrelevant => "irrelevant-pair",
                            Variant::Distractor => "distractor-pair",
                        };
                        let count = counts.entry((name, pair)).or_default();
                        count.0 += usize::from(original_correct[name] && correct);
                        count.1 += 1;
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    for ((baseline, variant), (correct, total)) in counts {
        println!("{baseline}\t{variant}\t{correct}\t{total}");
    }
}

fn main() -> ExitCode {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let failure = || {
        eprintln!(
            "usage: deduction <prompts|keys|proof-depths|baselines> <calibration|development>"
        );
        ExitCode::FAILURE
    };
    let [mode, split] = args.as_slice() else {
        return failure();
    };
    let families = match split.as_str() {
        "calibration" => CALIBRATION,
        "development" => DEVELOPMENT,
        _ => return failure(),
    };
    if !matches!(
        mode.as_str(),
        "prompts" | "keys" | "proof-depths" | "baselines"
    ) {
        return failure();
    }
    run(mode, families);
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn hand_keys_cover_every_public_variant() {
        let mut ids = BTreeSet::new();
        let mut queries = BTreeSet::new();
        let mut development_labels = BTreeSet::new();
        for family in CALIBRATION.iter().chain(DEVELOPMENT) {
            assert!(queries.insert(family.query));
            let query = Literal::parse(family.query);
            let original = Item::new(family, Variant::Original);
            for variant in VARIANTS {
                let item = Item::new(family, variant);
                assert!(ids.insert(item.id.clone()));
                let depths = item.solve(&query);
                assert_eq!(
                    depths,
                    family.expected[usize::from(matches!(variant, Variant::Decisive))],
                    "{}",
                    item.id
                );
                let changed_facts = original
                    .facts
                    .iter()
                    .zip(&item.facts)
                    .filter(|(a, b)| a != b)
                    .count();
                let changed_rules = original
                    .rules
                    .iter()
                    .zip(&item.rules)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(item.rules.len(), original.rules.len());
                match variant {
                    Variant::Original => assert_eq!(changed_facts + changed_rules, 0),
                    Variant::Decisive | Variant::Irrelevant => {
                        assert_eq!(changed_facts + changed_rules, 1);
                        assert_eq!(item.facts.len(), original.facts.len());
                    }
                    Variant::Distractor => {
                        assert_eq!(changed_facts + changed_rules, 0);
                        assert_eq!(
                            item.facts.len(),
                            original.facts.len() + family.distractors.len()
                        );
                    }
                }
                assert!(!item.prompt(family.query).contains(['\t', '\r', '\\']));
                if DEVELOPMENT.iter().any(|entry| entry.id == family.id) {
                    development_labels.insert(label(depths));
                }
            }
            assert_ne!(label(family.expected[0]), label(family.expected[1]));
        }
        assert_eq!(
            development_labels,
            BTreeSet::from(["YES", "NO", "BOTH", "UNKNOWN"])
        );
    }

    #[test]
    fn shallowest_support_survives_cycles_and_longer_paths() {
        let facts = ["a(rom)", "!z(rom)"].into_iter().map(Literal::parse);
        let rules = [
            "a(?x) -> b(?x)",
            "b(?x) -> c(?x)",
            "c(?x) -> z(?x)",
            "z(?x) -> a(?x)",
            "a(?x) -> z(?x)",
            "!z(?x) & z(?x) -> q(?x)",
        ]
        .map(Rule::parse);
        assert_eq!(
            oracle::depths(facts.clone(), &rules, &Literal::parse("z(rom)")),
            (Some(1), Some(0))
        );
        assert_eq!(
            oracle::depths(facts.clone(), &rules, &Literal::parse("q(rom)")),
            (Some(2), None)
        );
        assert_eq!(
            oracle::depths(facts, &rules, &Literal::parse("c(vim)")),
            (None, None)
        );
    }

    #[test]
    fn fixed_shortcuts_cannot_pass_a_decisive_pair() {
        for family in DEVELOPMENT {
            let query = Literal::parse(family.query);
            let original = Item::new(family, Variant::Original);
            let decisive = Item::new(family, Variant::Decisive);
            assert_eq!(
                direct_label(&original.facts, &query),
                direct_label(&decisive.facts, &query),
                "{}",
                family.id
            );
            assert_eq!(
                overlap_label(&original, &query),
                overlap_label(&decisive, &query),
                "{}",
                family.id
            );
        }
    }
}
