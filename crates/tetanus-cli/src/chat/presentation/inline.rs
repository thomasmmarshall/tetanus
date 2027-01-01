use super::{RESET, Style};
use pulldown_cmark::{Event, Options, Parser, Tag};

const BOLD: u8 = 1;
const ITALIC: u8 = 2;
const STRIKE: u8 = 4;
const LINK: u8 = 8;
const CODE: u8 = 16;
const MARKER: u8 = 32;

// Retain already printed context for escapes and intraword underscores.
// Only output the pending suffix. Never reprint a terminal line.
#[derive(Default)]
pub(super) struct Line {
    text: String,
    printed: usize,
}

impl Line {
    pub(super) fn push(
        &mut self,
        text: &str,
        style: Style,
        output: &mut String,
        active: &mut &'static str,
    ) {
        self.text.push_str(text);
        // Resume streaming after a completed span at a word boundary.
        // Bound lookahead even for an unterminated delimiter.
        if self.text.len() >= 1024
            || (text == " " && !matches!(style, Style::Code) && self.completed_span())
        {
            self.finish(style, output, active);
            return;
        }
        if self.printed + text.len() == self.text.len()
            && !matches!(style, Style::Code)
            && !text.contains(['*', '_', '~', '`', '[', '<', '|', '!'])
        {
            super::set_style(output, active, style.ansi());
            output.push_str(text);
            self.printed = self.text.len();
        }
    }

    fn completed_span(&self) -> bool {
        let end = self.text.len() - 1;
        if self.printed >= end || !self.text[..end].ends_with(['*', '_', '~', '`', ')', '>']) {
            return false;
        }
        Parser::new_ext(&self.text, Options::ENABLE_STRIKETHROUGH)
            .into_offset_iter()
            .any(|(event, range)| {
                range.start <= self.printed
                    && range.end == end
                    && matches!(
                        event,
                        Event::Code(_)
                            | Event::Start(
                                Tag::Strong | Tag::Emphasis | Tag::Strikethrough | Tag::Link { .. }
                            )
                    )
            })
    }

    pub(super) fn finish(&mut self, style: Style, output: &mut String, active: &mut &'static str) {
        if self.printed < self.text.len() {
            super::set_style(output, active, "");
            let mut flags = vec![0; self.text.len()];
            if matches!(style, Style::Code) {
                highlight(&self.text, &mut flags);
            } else {
                markdown(&self.text, &mut flags);
            }
            let mut start = self.printed;
            while start < flags.len() {
                let bits = flags[start];
                let end = start + flags[start..].iter().take_while(|&&b| b == bits).count();
                let base = style.ansi();
                output.push_str(base);
                for (bit, ansi) in [
                    (BOLD, "\x1b[1m"),
                    (ITALIC, "\x1b[3m"),
                    (STRIKE, "\x1b[9m"),
                    (LINK, "\x1b[4;34m"),
                    (CODE, "\x1b[32m"),
                    (MARKER, "\x1b[1;33m"),
                ] {
                    if bits & bit != 0 {
                        output.push_str(ansi);
                    }
                }
                output.push_str(&self.text[start..end]);
                if bits != 0 || !base.is_empty() {
                    output.push_str(RESET);
                }
                start = end;
            }
        }
        self.text.clear();
        self.printed = 0;
    }
}

fn markdown(text: &str, flags: &mut [u8]) {
    // Use source ranges only. Do not emit decoded entities, HTML or OSC links.
    for (event, range) in Parser::new_ext(text, Options::ENABLE_STRIKETHROUGH).into_offset_iter() {
        let bit = match event {
            Event::Start(Tag::Strong) => BOLD,
            Event::Start(Tag::Emphasis) => ITALIC,
            Event::Start(Tag::Strikethrough) => STRIKE,
            Event::Start(Tag::Link { .. } | Tag::Image { .. }) => LINK,
            Event::Code(_) => CODE,
            Event::Rule => MARKER,
            _ => continue,
        };
        for flag in &mut flags[range] {
            *flag |= bit;
        }
    }
    if ["[ ]", "[x]", "[X]"].iter().any(|s| text.starts_with(s)) {
        flags[..3].fill(MARKER);
    }
    if text.contains('|') && text.contains("---") && text.bytes().all(|b| b"-:| \t".contains(&b)) {
        flags.fill(MARKER);
    } else if text.matches('|').count() >= 2 {
        for (i, _) in text.match_indices('|') {
            if flags[i] == 0 && !text[..i].ends_with('\\') {
                flags[i] = MARKER;
            }
        }
    }
}

// Lightweight lexical accents for common code examples. Keep all source bytes.
fn highlight(text: &str, flags: &mut [u8]) {
    let mut chars = text.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        if ch == '"' || ch == '\'' {
            while let Some((_, next)) = chars.next() {
                if next == '\\' {
                    chars.next();
                } else if next == ch {
                    break;
                }
            }
            let end = chars.peek().map_or(text.len(), |p| p.0);
            flags[start..end].fill(CODE);
        } else if ch.is_alphanumeric() || ch == '_' {
            while chars
                .next_if(|(_, c)| c.is_alphanumeric() || *c == '_')
                .is_some()
            {}
            let end = chars.peek().map_or(text.len(), |p| p.0);
            if matches!(
                &text[start..end],
                "fn" | "let"
                    | "mut"
                    | "pub"
                    | "struct"
                    | "enum"
                    | "impl"
                    | "use"
                    | "match"
                    | "def"
                    | "import"
                    | "from"
                    | "class"
                    | "function"
                    | "var"
                    | "const"
                    | "async"
                    | "await"
                    | "return"
                    | "if"
                    | "else"
                    | "for"
                    | "in"
                    | "while"
                    | "true"
                    | "false"
                    | "null"
                    | "None"
                    | "True"
                    | "False"
            ) {
                flags[start..end].fill(MARKER);
            }
        }
    }
}
