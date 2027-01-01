//! Primitives for the experimental inference engine.

pub mod metal_rope;

pub mod metal_attention;
pub mod metal_decode;
pub mod metal_pointwise;
pub mod metal_prompt;

pub mod metal_norm;

#[cfg(unix)]
pub mod chat_vocab;
