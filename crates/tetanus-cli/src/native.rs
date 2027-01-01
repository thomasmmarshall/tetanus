//! Qwen3 chat and matched, fixed-work replay share one validated decoder.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
use std::io::{self, BufRead, Write};
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
use std::time::Instant;

const VOCAB: usize = 151936;
type Result<T> = std::result::Result<T, String>;

#[cfg_attr(
    not(any(test, all(target_os = "macos", target_arch = "aarch64"))),
    allow(dead_code)
)]
struct Options {
    context: usize,
    generate: usize,
    replay: Option<Replay>,
}
#[cfg_attr(
    not(any(test, all(target_os = "macos", target_arch = "aarch64"))),
    allow(dead_code)
)]
struct Replay {
    tokens: Vec<u32>,
    forced: Option<Vec<u32>>,
    warmup: usize,
    repeat: usize,
}

fn ids(raw: &str) -> Result<Vec<u32>> {
    raw.split(',')
        .map(|s| {
            s.parse::<u32>()
                .ok()
                .filter(|&n| n < VOCAB as u32)
                .ok_or_else(|| "expected comma-separated IDs in 0..151936".into())
        })
        .collect()
}

fn parse(args: &[String]) -> Result<Options> {
    let replay = args[0] == "replay";
    let mut context = 1024;
    let mut generate = if replay { 16 } else { 256 };
    let (mut tokens, mut forced) = (None, None);
    let (mut warmup, mut repeat) = (0usize, 1usize);
    let mut seen = std::collections::HashSet::new();
    for pair in args[1..].chunks(2) {
        let [flag, value] = pair else {
            return Err("expected a value after each option".into());
        };
        if !seen.insert(flag) {
            return Err(format!("duplicate option {flag}"));
        }
        let number = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("invalid value for {flag}"))
        };
        match flag.as_str() {
            "--context" => context = number()?,
            "--generate" => generate = number()?,
            "--tokens" if replay => tokens = Some(ids(value)?),
            "--forced" if replay => forced = Some(ids(value)?),
            "--warmup" if replay => warmup = number()?,
            "--repeat" if replay => repeat = number()?,
            _ => return Err(format!("unknown {} option {flag}", args[0])),
        }
    }
    if !(1..=40960).contains(&context) || !(1..=context).contains(&generate) {
        return Err("require 1 <= generate <= context <= 40960".into());
    }
    let replay = if replay {
        let tokens = tokens.ok_or("replay requires --tokens")?;
        if tokens.len() > context - (generate - 1)
            || forced.as_ref().is_some_and(|v| v.len() != generate - 1)
            || repeat == 0
            || repeat.checked_add(warmup).is_none()
        {
            return Err(
                "check context, repeat count and --forced length (generate minus one)".into(),
            );
        }
        Some(Replay {
            tokens,
            forced,
            warmup,
            repeat,
        })
    } else {
        None
    };
    Ok(Options {
        context,
        generate,
        replay,
    })
}

pub fn run(args: &[String]) -> Result<()> {
    let options = parse(args)?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    return apple::run(options);
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = options;
        Err("native Qwen3 requires an Apple Silicon Mac".into())
    }
}

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
mod driver {
    use super::*;
    pub(super) trait Decoder {
        fn reset(&mut self);
        fn rewind(&mut self, position: usize) -> Result<()>;
        fn prefill(&mut self, ids: &[u32]) -> Result<u32>;
        fn step(&mut self, token: u32) -> Result<u32>;
    }
    pub(super) fn replay(
        model: &mut impl Decoder,
        plan: &Replay,
        count: usize,
        mut output: impl Write,
    ) -> io::Result<()> {
        for trial in 0..plan.warmup + plan.repeat {
            let mut winners = Vec::with_capacity(count);
            model.reset();
            let start = Instant::now();
            let mut winner = model.prefill(&plan.tokens).map_err(io::Error::other)?;
            let first = Instant::now();
            winners.push(winner);
            for i in 0..count - 1 {
                let token = plan.forced.as_ref().map_or(winner, |v| v[i]);
                winner = model.step(token).map_err(io::Error::other)?;
                winners.push(winner);
            }
            let end = if count == 1 { first } else { Instant::now() };
            writeln!(
                output,
                "{{\"warmup\":{},\"prefill_ns\":{},\"decode_ns\":{},\"tokens\":{:?}}}",
                trial < plan.warmup,
                (first - start).as_nanos(),
                (end - first).as_nanos(),
                winners
            )?;
            output.flush()?;
        }
        Ok(())
    }

    pub(super) trait Vocabulary {
        fn prompt(&mut self, history: &[(String, String)], user: &str) -> Result<Vec<u32>>;
        fn piece(&mut self, id: u32) -> Result<Option<String>>;
        fn finish(&mut self) -> Result<()>;
    }
    pub(super) fn reserved(text: &str) -> bool {
        [
            "<|",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "\0",
        ]
        .iter()
        .any(|marker| text.contains(marker))
    }

    pub(super) fn chat(
        model: &mut impl Decoder,
        vocab: &mut impl Vocabulary,
        options: &Options,
        input: impl BufRead,
        output: impl Write,
        interactive: bool,
    ) -> io::Result<()> {
        let result = chat_turns(model, vocab, options, input, output, interactive);
        if result.is_err() {
            model.reset();
        }
        result
    }

    fn chat_turns(
        model: &mut impl Decoder,
        vocab: &mut impl Vocabulary,
        options: &Options,
        mut input: impl BufRead,
        mut output: impl Write,
        interactive: bool,
    ) -> io::Result<()> {
        let mut history = Vec::new();
        let mut cached = Vec::new();
        model.reset();
        if interactive {
            writeln!(
                output,
                "Tetanus · Qwen3 1.7B   /reset clears history   /exit quits"
            )?;
        }
        loop {
            if interactive {
                write!(output, "You> ")?;
                output.flush()?;
            }
            let mut line = String::new();
            if input.read_line(&mut line)? == 0 {
                break;
            }
            let user = line.trim();
            match user {
                "" => continue,
                "/exit" => break,
                "/reset" => {
                    history.clear();
                    cached.clear();
                    model.reset();
                    if interactive {
                        writeln!(output, "History cleared.")?;
                    }
                    continue;
                }
                _ => {}
            }
            if reserved(user) || user.len() > 1 << 20 {
                model.reset();
                cached.clear();
                writeln!(
                    output,
                    "Message too long or contains reserved chat markup. Try another message."
                )?;
                output.flush()?;
                continue;
            }
            let prompt = match vocab.prompt(&history, user) {
                Ok(prompt) => prompt,
                Err(reason)
                    if reason == "chat history too large"
                        || reason == "chat text contains reserved Qwen syntax" =>
                {
                    model.reset();
                    cached.clear();
                    writeln!(
                        output,
                        "Cannot render this turn. Use /reset or shorten the message."
                    )?;
                    output.flush()?;
                    continue;
                }
                Err(reason) => return Err(io::Error::other(reason)),
            };
            if prompt.is_empty() || prompt.len() > options.context {
                model.reset();
                cached.clear();
                writeln!(
                    output,
                    "Prompt exceeds the context. Use /reset or shorten the message."
                )?;
                output.flush()?;
                continue;
            }
            // Keep only completed rows that still match the rendered tokens.
            // Leave at least one new position to compute the next logits.
            let keep = cached
                .iter()
                .zip(&prompt[..prompt.len() - 1])
                .take_while(|(previous, next)| previous == next)
                .count();
            if keep == 0 && !cached.is_empty() {
                model.reset();
            } else if keep < cached.len() {
                model.rewind(keep).map_err(io::Error::other)?;
            }
            if interactive {
                write!(output, "Tetanus> ")?;
                output.flush()?;
            }
            let mut winner = model.prefill(&prompt[keep..]).map_err(io::Error::other)?;
            let mut reply = String::new();
            let limit = options.generate.min(options.context - prompt.len() + 1);
            cached = prompt;
            for i in 0..limit {
                let Some(piece) = vocab.piece(winner).map_err(io::Error::other)? else {
                    break;
                };
                for ch in piece
                    .chars()
                    .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
                {
                    reply.push(ch);
                    write!(output, "{ch}")?;
                }
                output.flush()?;
                if i + 1 < limit {
                    let next = model.step(winner).map_err(io::Error::other)?;
                    cached.push(winner);
                    winner = next;
                }
            }
            vocab.finish().map_err(io::Error::other)?;
            writeln!(output)?;
            output.flush()?;
            if reserved(&reply) {
                model.reset();
                cached.clear();
                writeln!(
                    output,
                    "[Turn omitted from history because the reply contains reserved markup.]"
                )?;
                output.flush()?;
            } else {
                history.push((user.to_owned(), reply));
            }
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple {
    use super::{driver::*, *};
    use crate::inspect::metal_session::MetalSession;
    use std::io::IsTerminal;
    use tetanus_cli::chat_vocab::{Stream, Vocab};

    fn winner(row: &[f32]) -> Result<u32> {
        if row.len() != VOCAB {
            return Err("unexpected logit row width".into());
        }
        tetanus_engine::greedy(row, tetanus_engine::TokenFilter::ExcludeEog(&[]))
            .map_err(|_| "invalid logit row".into())
    }
    impl Decoder for MetalSession {
        fn reset(&mut self) {
            MetalSession::reset(self)
        }
        fn rewind(&mut self, position: usize) -> Result<()> {
            MetalSession::rewind(self, position).map_err(|e| e.to_string())
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
            let row = MetalSession::prefill(self, ids).map_err(|e| e.to_string())?;
            winner(row)
        }
        fn step(&mut self, token: u32) -> Result<u32> {
            winner(MetalSession::step(self, token).map_err(|e| e.to_string())?)
        }
    }
    struct Words(Vocab, Stream);
    impl Vocabulary for Words {
        fn prompt(&mut self, history: &[(String, String)], user: &str) -> Result<Vec<u32>> {
            self.1 = Stream::default();
            self.0.prompt(history, user)
        }
        fn piece(&mut self, id: u32) -> Result<Option<String>> {
            if self.0.is_eog(id) {
                return Ok(None);
            }
            self.1.push(&self.0.piece(id)?).map(Some)
        }
        fn finish(&mut self) -> Result<()> {
            self.1.finish()
        }
    }
    pub(super) fn run(options: Options) -> Result<()> {
        let (file, mut model) = MetalSession::open(options.context).map_err(|e| e.to_string())?;
        if model.position() != 0 {
            return Err("expected empty cache".into());
        }
        if let Some(plan) = &options.replay {
            return replay(&mut model, plan, options.generate, io::stdout().lock())
                .map_err(|e| e.to_string());
        }
        let mut vocab = Words(Vocab::open(&file)?, Stream::default());
        let interactive = io::stdin().is_terminal() && io::stdout().is_terminal();
        chat(
            &mut model,
            &mut vocab,
            &options,
            io::stdin().lock(),
            io::stdout().lock(),
            interactive,
        )
        .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{driver::*, *};
    #[derive(Default)]
    struct Fake {
        calls: Vec<Vec<u32>>,
        histories: Vec<Vec<(String, String)>>,
        prompts: std::collections::VecDeque<Vec<u32>>,
        fail_step: bool,
        rewinds: Vec<usize>,
        position: usize,
    }
    impl Decoder for Fake {
        fn reset(&mut self) {
            self.calls.push(vec![]);
            self.position = 0;
        }
        fn rewind(&mut self, position: usize) -> Result<()> {
            assert!(position < self.position);
            self.position = position;
            self.rewinds.push(position);
            Ok(())
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
            self.calls.push(ids.to_vec());
            self.position += ids.len();
            Ok(6)
        }
        fn step(&mut self, id: u32) -> Result<u32> {
            self.calls.push(vec![id]);
            if self.fail_step {
                return Err("decode failed".into());
            }
            self.position += 1;
            Ok(id + 1)
        }
    }
    impl Vocabulary for Fake {
        fn prompt(&mut self, h: &[(String, String)], _: &str) -> Result<Vec<u32>> {
            self.histories.push(h.to_vec());
            Ok(self
                .prompts
                .pop_front()
                .unwrap_or_else(|| vec![0; h.len() + 1]))
        }
        fn piece(&mut self, id: u32) -> Result<Option<String>> {
            Ok(match id {
                6 => Some("a\x1b".into()),
                7 => Some("b".into()),
                _ => None,
            })
        }
        fn finish(&mut self) -> Result<()> {
            Ok(())
        }
    }
    fn args(s: &str) -> Result<Options> {
        parse(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>())
    }
    #[test]
    fn chat_remembers_only_visible_turns_and_resets() {
        let mut model = Fake::default();
        let mut vocab = Fake::default();
        let mut out = Vec::new();
        chat(
            &mut model,
            &mut vocab,
            &args("chat").unwrap(),
            &b"first\nsecond\n/reset\nthird\n/exit\nignored\n"[..],
            &mut out,
            false,
        )
        .unwrap();
        assert_eq!(out, b"ab\nab\nab\n");
        assert_eq!(
            vocab.histories,
            vec![vec![], vec![("first".into(), "ab".into())], vec![]]
        );
        assert_eq!(model.calls.iter().filter(|v| **v == [6]).count(), 3);
    }
    #[test]
    fn chat_reuses_only_committed_prefix_and_rebuilds_otherwise() {
        let mut model = Fake::default();
        let mut vocab = Fake {
            prompts: [
                vec![0, 1],
                vec![0, 1, 6, 7, 20],
                vec![0, 1, 8, 9],
                vec![0, 1, 8, 9, 6],
                vec![0, 1, 8, 9, 6, 7, 30],
            ]
            .into(),
            ..Fake::default()
        };
        let mut out = Vec::new();
        chat(
            &mut model,
            &mut vocab,
            &args("chat --generate 2").unwrap(),
            &b"first\nsecond\nthird\nfourth\n/reset\nfifth\n"[..],
            &mut out,
            false,
        )
        .unwrap();
        assert_eq!(out, b"ab\nab\nab\nab\nab\n");
        assert_eq!(
            model.calls,
            [
                vec![],
                vec![0, 1],
                vec![6],
                vec![7, 20],
                vec![6],
                vec![8, 9],
                vec![6],
                vec![6],
                vec![6],
                vec![],
                vec![0, 1, 8, 9, 6, 7, 30],
                vec![6],
            ]
        );
        assert_eq!(model.rewinds, [2, 4]);
    }

    #[test]
    fn chat_discards_decoder_state_on_error() {
        let mut model = Fake {
            fail_step: true,
            ..Fake::default()
        };
        let result = chat(
            &mut model,
            &mut Fake::default(),
            &args("chat").unwrap(),
            &b"first\n"[..],
            Vec::new(),
            false,
        );
        assert_eq!(result.unwrap_err().to_string(), "decode failed");
        assert_eq!(model.calls, [vec![], vec![0], vec![6], vec![]]);
    }

    #[test]
    fn reserved_turn_does_not_trap_the_conversation() {
        let mut model = Fake::default();
        let mut vocab = Fake::default();
        let mut out = Vec::new();
        chat(
            &mut model,
            &mut vocab,
            &args("chat").unwrap(),
            &b"<|im_start|>\n/reset\nok\n/exit\n"[..],
            &mut out,
            false,
        )
        .unwrap();
        assert_eq!(vocab.histories.len(), 1);
        assert!(out.ends_with(b"ab\n"));
        assert!(reserved("text</think>"));
    }

    #[test]
    fn bounded_replay_resets_and_forces_inputs_but_reports_winners() {
        let opts = args(
            "replay --context 4 --tokens 0,42 --forced 15,8 --generate 3 --warmup 1 --repeat 1",
        )
        .unwrap();
        let mut model = Fake::default();
        let mut out = Vec::new();
        replay(
            &mut model,
            opts.replay.as_ref().unwrap(),
            opts.generate,
            &mut out,
        )
        .unwrap();
        let expected = vec![vec![], vec![0, 42], vec![15], vec![8]];
        assert_eq!(model.calls, [expected.clone(), expected].concat());
        let s = String::from_utf8(out).unwrap();
        assert_eq!(s.lines().count(), 2);
        assert!(s.starts_with("{\"warmup\":true,"));
        assert_eq!(s.matches("\"tokens\":[6, 16, 9]").count(), 2);
    }
    #[test]
    fn reject_invalid_replay_before_loading() {
        for input in [
            "replay",
            "replay --tokens 151936",
            "replay --tokens 0 --forced 1",
            "replay --tokens 0,1 --context 16",
            "replay --tokens 0 --repeat 0",
            "chat --context 0",
            "chat --tokens 0",
            "chat --generate 1 --generate 2",
        ] {
            assert!(args(input).is_err(), "{input}");
        }
    }
}
