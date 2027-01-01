//! Token feedback for the fixed three-position Qwen3 rollout.

use std::io;

const POSITIONS: usize = 3;
const VOCABULARY: u32 = 151_936;

#[derive(Default)]
pub struct Feedback {
    next_position: usize,
    next_input: u32,
}

impl Feedback {
    /// Start at position zero with the registered seed token 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read the seed or the selection from the preceding position.
    pub fn input(&self, position: usize) -> io::Result<u32> {
        self.check_position(position)?;
        Ok(self.next_input)
    }

    /// Record a selection produced by the caller's decoder.
    pub fn selected(&mut self, position: usize, id: u32) -> io::Result<()> {
        self.check_position(position)?;
        if id >= VOCABULARY {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("rollout token ID {id} is outside vocabulary 0..{VOCABULARY}"),
            ));
        }
        self.next_position += 1;
        if self.next_position < POSITIONS {
            self.next_input = id;
        }
        Ok(())
    }

    pub fn finish(&self) -> io::Result<()> {
        if self.next_position != POSITIONS {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "rollout is missing a selection at position {}",
                    self.next_position
                ),
            ));
        }
        Ok(())
    }

    fn check_position(&self, position: usize) -> io::Result<()> {
        if position >= POSITIONS || position != self.next_position {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "rollout position {position} is not pending ({} of {POSITIONS} selections recorded)",
                    self.next_position
                ),
            ));
        }
        Ok(())
    }
}
