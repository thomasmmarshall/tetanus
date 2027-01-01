use std::ffi::OsStr;
use std::io::{self, Read, Write};

const RESET: &str = "\x1b[0m";
const TURN_TIMINGS: &str = "[ Prompt: ";

pub(super) fn use_style(no_color: Option<&OsStr>, term: Option<&OsStr>) -> bool {
    no_color.is_none_or(OsStr::is_empty)
        && term.is_some_and(|term| !term.is_empty() && term != "dumb")
}

pub(super) fn stream(mut input: impl Read, mut output: impl Write, styled: bool) -> io::Result<()> {
    let mut renderer = Renderer::default();
    let mut buffer = [0u8; 4096];
    let mut pending = 0;
    loop {
        let size = match input.read(&mut buffer[pending..]) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        let mut start = 0;
        let end = pending + size;
        while start < end {
            match std::str::from_utf8(&buffer[start..end]) {
                Ok(text) => {
                    renderer.write(text, styled, &mut output)?;
                    start = end;
                }
                Err(error) => {
                    let valid_end = start + error.valid_up_to();
                    let text = std::str::from_utf8(&buffer[start..valid_end]).unwrap();
                    renderer.write(text, styled, &mut output)?;
                    if let Some(invalid_size) = error.error_len() {
                        renderer.write("�", styled, &mut output)?;
                        start = valid_end + invalid_size;
                    } else {
                        start = valid_end;
                        break;
                    }
                }
            }
        }
        if size == 0 {
            if start < end {
                renderer.write("�", styled, &mut output)?;
            }
            output.write_all(renderer.prefix.as_bytes())?;
            return output.flush();
        }
        buffer.copy_within(start..end, 0);
        pending = end - start;
        output.flush()?;
    }
}

#[derive(Clone, Copy)]
enum Style {
    Heading,
    Marker,
    Code,
    Plain,
}

impl Style {
    fn ansi(self) -> &'static str {
        match self {
            Self::Heading => "\x1b[1;36m",
            Self::Marker => "\x1b[1;33m",
            Self::Code => "\x1b[36m",
            Self::Plain => "",
        }
    }
}

#[derive(Default)]
struct Renderer {
    prefix: String,
    style: Option<Style>,
    fence: Option<Fence>,
    fence_line: Option<FenceLine>,
}

#[derive(Clone, Copy)]
struct Fence {
    marker: char,
    length: usize,
}

struct FenceLine {
    fence: Fence,
    suffix: bool,
    whitespace_only: bool,
}

impl FenceLine {
    fn push(&mut self, character: char) {
        if !self.suffix && character == self.fence.marker {
            self.fence.length += 1;
        } else {
            self.suffix = true;
            self.whitespace_only &= matches!(character, ' ' | '\t');
        }
    }
}

impl Renderer {
    fn write(&mut self, text: &str, styled: bool, output: &mut impl Write) -> io::Result<()> {
        let mut rendered = String::new();
        let mut active_style = "";
        for character in text.chars() {
            // Permit line breaks and indentation. The renderer owns all escapes.
            if character.is_control() && character != '\n' && character != '\t' {
                continue;
            }
            if !styled {
                rendered.push(character);
                continue;
            }
            if character == '\n' {
                set_style(&mut rendered, &mut active_style, "");
                rendered.push_str(&self.prefix);
                rendered.push(character);
                if let Some(line) = self.fence_line.take() {
                    match self.fence {
                        None => self.fence = Some(line.fence),
                        Some(fence)
                            if line.whitespace_only && line.fence.length >= fence.length =>
                        {
                            self.fence = None;
                        }
                        _ => {}
                    }
                }
                self.prefix.clear();
                self.style = None;
                continue;
            }
            if let Some(style) = self.style {
                if let Some(line) = &mut self.fence_line {
                    line.push(character);
                }
                set_style(&mut rendered, &mut active_style, style.ansi());
                rendered.push(character);
                continue;
            }

            self.prefix.push(character);
            if let Some(style) = self.classify_prefix() {
                set_style(&mut rendered, &mut active_style, style.ansi());
                rendered.push_str(&self.prefix);
                // The terminal echoes the user's input separately from stdout.
                // llama-cli can start a reply immediately after its "> " prompt
                // in the pipe. Quotes can contain Markdown block markers too.
                self.style = if self.prefix == "> " && matches!(style, Style::Marker) {
                    None
                } else {
                    Some(match style {
                        Style::Marker => Style::Plain,
                        style => style,
                    })
                };
                self.prefix.clear();
            }
        }
        set_style(&mut rendered, &mut active_style, "");
        output.write_all(rendered.as_bytes())
    }

    fn classify_prefix(&mut self) -> Option<Style> {
        // llama-cli prints timings on a fresh line between the reply and the
        // next prompt, including after an interrupted or length-limited reply.
        if TURN_TIMINGS.starts_with(&self.prefix) {
            if self.prefix == TURN_TIMINGS {
                self.fence = None;
                return Some(Style::Plain);
            }
            return None;
        }
        let prefix = self.prefix.trim_start_matches(' ');
        if self.prefix.len() - prefix.len() >= 4 || prefix.starts_with('\t') {
            return Some(if self.fence.is_some() {
                Style::Code
            } else {
                Style::Plain
            });
        }
        let first = prefix.chars().next()?;
        if first == '`' || first == '~' {
            if prefix.len() == 3 && prefix.chars().all(|c| c == first) {
                if self.fence.is_some_and(|fence| fence.marker != first) {
                    return Some(Style::Code);
                }
                self.fence_line = Some(FenceLine {
                    fence: Fence {
                        marker: first,
                        length: 3,
                    },
                    suffix: false,
                    whitespace_only: true,
                });
                return Some(Style::Marker);
            }
            if prefix.len() < 3 && prefix.chars().all(|c| c == first) {
                return None;
            }
        }
        if self.fence.is_some() {
            return Some(Style::Code);
        }
        if first == '#' {
            let hashes = prefix.bytes().take_while(|&byte| byte == b'#').count();
            if hashes <= 6 {
                if prefix.len() == hashes {
                    return None;
                }
                if prefix.as_bytes()[hashes] == b' ' {
                    return Some(Style::Heading);
                }
            }
        }
        if matches!(first, '>' | '-' | '*' | '+') {
            if prefix.len() == 1 {
                return None;
            }
            if prefix.as_bytes()[1] == b' ' {
                return Some(Style::Marker);
            }
        }
        if first.is_ascii_digit() {
            let digits = prefix.bytes().take_while(u8::is_ascii_digit).count();
            if digits <= 9 {
                match &prefix.as_bytes()[digits..] {
                    [] | [b'.' | b')'] => return None,
                    [b'.' | b')', b' '] => return Some(Style::Marker),
                    _ => {}
                }
            }
        }
        Some(Style::Plain)
    }
}

fn set_style(output: &mut String, current: &mut &'static str, style: &'static str) {
    if *current != style {
        output.push_str(if style.is_empty() { RESET } else { style });
        *current = style;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(input: &[u8], styled: bool) -> String {
        let mut output = Vec::new();
        stream(input, &mut output, styled).unwrap();
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn styles_markdown_without_changing_its_visible_text() {
        let input = b"## Heading\n- Bullet\n12. Ordered\n> Quote\n```rust\n    let x = 1;\n# Code\n```\n\n> ";
        let styled = render(input, true);
        assert!(styled.contains("\x1b[1;36m## Heading\x1b[0m"));
        assert!(styled.contains("\x1b[1;33m- \x1b[0mBullet"));
        assert!(styled.contains("\x1b[1;33m12. \x1b[0mOrdered"));
        assert!(styled.contains("\x1b[1;33m> \x1b[0mQuote"));
        assert!(styled.contains("\x1b[36m    let x = 1;\x1b[0m"));
        assert!(styled.contains("\x1b[36m# Code\x1b[0m"));
        assert_eq!(
            styled
                .replace("\x1b[1;36m", "")
                .replace("\x1b[1;33m", "")
                .replace("\x1b[36m", "")
                .replace(RESET, ""),
            String::from_utf8_lossy(input)
        );
    }

    #[test]
    fn recognizes_first_heading_after_a_backend_prompt() {
        let styled = render(b"\n> # Heading\n", true);
        assert!(styled.contains("\x1b[1;36m# Heading\x1b[0m"));
    }

    #[test]
    fn an_unclosed_fence_ends_before_the_next_turn() {
        let styled = render(
            b"> ```rust\n    example\n\n[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]\n\n> # Heading\n",
            true,
        );
        assert!(styled.contains("\x1b[36m    example\x1b[0m"));
        assert!(styled.contains("\x1b[1;36m# Heading\x1b[0m"));
    }

    #[test]
    fn a_long_fence_requires_a_long_enough_closer_without_a_suffix() {
        let styled = render(
            b"````markdown\n```\n# Short\n```` trailing\n# Suffix\n````` \t\n# Heading\n",
            true,
        );
        assert!(styled.contains("\x1b[36m# Short\x1b[0m"));
        assert!(styled.contains("\x1b[36m# Suffix\x1b[0m"));
        assert!(styled.contains("\x1b[1;36m# Heading\x1b[0m"));
    }

    #[test]
    fn backend_control_bytes_are_inert_with_or_without_color() {
        let input = b"literal\x1b]52;copy\x07\x08\r\xc2\x9b\xff\n\tindent";
        for styled in [false, true] {
            assert_eq!(render(input, styled), "literal]52;copy�\n\tindent");
        }
    }

    #[test]
    fn streams_partial_lines_and_keeps_split_unicode() {
        use std::cell::RefCell;
        let output = RefCell::new(Vec::new());
        let mut chunks = [b"live \xc3".as_slice(), b"\xa9", b"\n> ", b""].into_iter();
        let mut reads = 0;
        let reader = TestReader(|buffer: &mut [u8]| {
            match reads {
                1 => assert_eq!(*output.borrow(), b"live "),
                2 => assert_eq!(*output.borrow(), "live é".as_bytes()),
                3 => assert!(output.borrow().ends_with(b"> \x1b[0m")),
                _ => {}
            }
            reads += 1;
            let chunk = chunks.next().unwrap();
            buffer[..chunk.len()].copy_from_slice(chunk);
            Ok(chunk.len())
        });
        stream(reader, Output(&output), true).unwrap();
        assert_eq!(reads, 4);
    }

    struct TestReader<F>(F);

    impl<F: FnMut(&mut [u8]) -> io::Result<usize>> Read for TestReader<F> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            (self.0)(buffer)
        }
    }

    struct Output<'a>(&'a std::cell::RefCell<Vec<u8>>);

    impl Write for Output<'_> {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.0.borrow_mut().write(buffer)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn no_color_and_dumb_term_disable_styles() {
        assert!(use_style(None, Some(OsStr::new("xterm-256color"))));
        assert!(!use_style(Some(OsStr::new("1")), Some(OsStr::new("xterm"))));
        assert!(!use_style(None, Some(OsStr::new("dumb"))));
        assert!(!use_style(None, None));
    }
}
