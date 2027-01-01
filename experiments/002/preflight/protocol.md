# Study 002 fixed-mode checkpoint and token preflight

The hypothesis is that each registered development prompt can be represented by
the native checkpoint template, and every registered answer fits the shared final
budget after reserving the full reasoning and closure budgets. The preflight
returns a token plan without decoding any model tokens.

## Controls and stop condition

The optional Darwin verification mode uses descriptor-local `F_NOCACHE` for
the complete SHA-256 read. It restores normal caching on the same descriptor
before handing the rewound stream to the loader. A cache-control failure stops
verification. The hypothesis is that this reduces page-cache residency during
verification. Mocked synthetic controls exercise the descriptor lifecycle and
failure paths. Actual residency and swap effects require a separate authorized
physical preflight.

- Verify each locked artifact's exact length and SHA-256 on an open regular file.
  The caller loads the model from that verified stream. Keep the local weights
  directory under the operator's control during verification and loading.
- Verify the loaded template bytes against the converter's public
  `gguf.chat_template` metadata at the matching revision. The template check
  expects UTF-8 bytes and applies no normalization. Render the registered
  single-user branch with no system turn, assistant history, tools or
  `enable_thinking` override. Thinking appends `<think>\n` to the assistant
  prefix. Instruct ends after the assistant prefix and newline. Reject template
  markers in user content.
- Preserve exact prompt text through tokenization and detokenization. Require
  ChatML IDs 151644 and 151645 and thought IDs 151667 and 151668, each a
  singleton under special parsing. The thought delimiters are ordinary added
  tokens in Qwen's tokenizer configuration. Require ChatML end to be an
  end-of-generation token and the other three to be non-EOG.
- Use each choice's canonical standalone token sequence as a path in the final
  answer trie. There is no BOS, prefix whitespace, or trailing whitespace.
  The common answer terminator is a separate EOG token and counts against the
  final budget. Prefix labels can terminate or continue along a longer path.
- Report the input length, exact IDs, label paths and required context per
  arm and case. The reserve is prompt length plus the full reasoning cap,
  one closure token for Thinking, and the full final cap including EOG. Natural
  closure uses the same token as forced closure.
- Stop on the first artifact, template, token, grammar or capacity mismatch
  before generation. A later authorized preflight must instantiate a native
  context and validate its usable capacity, run the full public development
  roster through these checks, and retain its results privately. Fake-runtime
  tests verify the checks without loading weights. No sealed cases are included.

## Template sources

The converter references are pinned by [candidates.lock](../candidates.lock).
The [Thinking converter API](https://huggingface.co/api/models/unsloth/Qwen3-4B-Thinking-2507-GGUF/revision/f40adb104d4d44aee52f398b60597c5866a973a3)
and [Instruct converter API](https://huggingface.co/api/models/unsloth/Qwen3-4B-Instruct-2507-GGUF/revision/a06e946bb6b655725eafa393f4a9745d460374c9)
supply the JSON string in `gguf.chat_template`. The hash covers its raw UTF-8
value after JSON decoding. These hashes remain subject to verification against
the specific local artifacts in the authorized preflight. Qwen publishes the
token definitions for
[Thinking](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/768f209d9ea81521153ed38c47d515654e938aea/tokenizer_config.json)
and [Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer_config.json).
