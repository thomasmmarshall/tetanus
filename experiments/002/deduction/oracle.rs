//! Saturate positive and explicitly negated literals independently.
use std::collections::BTreeMap;

pub type Depths = (Option<usize>, Option<usize>);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Literal<'a> {
    negated: bool,
    predicate: &'a str,
    args: Vec<&'a str>,
}

impl<'a> Literal<'a> {
    pub fn parse(text: &'a str) -> Self {
        let bare = text.strip_prefix('!').unwrap_or(text);
        let (predicate, args) = bare.strip_suffix(')').unwrap().split_once('(').unwrap();
        let args = args.split(',').collect::<Vec<_>>();
        assert!(name(predicate));
        assert!(
            args.iter()
                .all(|arg| name(arg.strip_prefix('?').unwrap_or(arg)))
        );
        Self {
            negated: bare != text,
            predicate,
            args,
        }
    }

    pub fn opposite(&self) -> Self {
        Self {
            negated: !self.negated,
            ..self.clone()
        }
    }

    pub fn same_signed_predicate(&self, other: &Self) -> bool {
        self.negated == other.negated && self.predicate == other.predicate
    }

    fn is_ground(&self) -> bool {
        self.args.iter().all(|arg| !arg.starts_with('?'))
    }

    fn bind(&self, fact: &Self, bindings: &mut BTreeMap<&'a str, &'a str>) -> bool {
        self.same_signed_predicate(fact)
            && self.args.len() == fact.args.len()
            && self.args.iter().zip(&fact.args).all(|(&term, &constant)| {
                if term.starts_with('?') {
                    *bindings.entry(term).or_insert(constant) == constant
                } else {
                    term == constant
                }
            })
    }
}

fn name(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_lowercase())
}

pub struct Rule<'a> {
    premises: Vec<Literal<'a>>,
    conclusion: Literal<'a>,
}

impl<'a> Rule<'a> {
    pub fn parse(text: &'a str) -> Self {
        let (premises, conclusion) = text.split_once(" -> ").unwrap();
        let premises = premises
            .split(" & ")
            .map(Literal::parse)
            .collect::<Vec<_>>();
        let conclusion = Literal::parse(conclusion);
        assert!(
            conclusion
                .args
                .iter()
                .filter(|term| term.starts_with('?'))
                .all(|term| { premises.iter().any(|premise| premise.args.contains(term)) })
        );
        Self {
            premises,
            conclusion,
        }
    }

    fn applications(&self, known: &BTreeMap<Literal<'a>, usize>) -> Vec<(Literal<'a>, usize)> {
        let mut states = vec![(BTreeMap::new(), 0)];
        for premise in &self.premises {
            let mut next = Vec::new();
            for (bindings, max_depth) in states {
                for (fact, &depth) in known {
                    let mut extended = bindings.clone();
                    if premise.bind(fact, &mut extended) {
                        next.push((extended, max_depth.max(depth)));
                    }
                }
            }
            states = next;
        }
        states
            .into_iter()
            .map(|(bindings, depth)| {
                let mut fact = self.conclusion.clone();
                for term in &mut fact.args {
                    if term.starts_with('?') {
                        *term = bindings[term];
                    }
                }
                (fact, depth + 1)
            })
            .collect()
    }
}

pub fn depths<'a>(
    facts: impl Iterator<Item = Literal<'a>>,
    rules: &[Rule<'a>],
    query: &Literal<'a>,
) -> Depths {
    assert!(query.is_ground());
    let mut known = facts
        .map(|fact| {
            assert!(fact.is_ground());
            (fact, 0)
        })
        .collect::<BTreeMap<_, _>>();
    loop {
        let additions = rules
            .iter()
            .flat_map(|rule| rule.applications(&known))
            .collect::<Vec<_>>();
        let mut changed = false;
        for (fact, depth) in additions {
            let best = known.entry(fact).or_insert(usize::MAX);
            if depth < *best {
                *best = depth;
                changed = true;
            }
        }
        if !changed {
            return (
                known.get(query).copied(),
                known.get(&query.opposite()).copied(),
            );
        }
    }
}
