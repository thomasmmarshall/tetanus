# Study 001 development fixtures

The deterministic fixture generator uses seed `0x6823919946ef2e17` and emits 20 development families. Eighteen change payment disposition when the policy clause changes. Two lack the referenced receipt and require the same request for information in both worlds. Each family fixes its document contents, IDs and display order across worlds except for the applicable policy text. Clause phrasing, world assignment, amounts, record IDs, file order and the missing-receipt families vary under the fixed seed.

## Exercise the harness

```sh
cargo run --locked -- evaluate self-check
cargo run --locked -- evaluate case 1 a inline minimal
cargo run --locked -- evaluate case 1 a tools checklist
cargo run --locked -- evaluate tools 1 a
```

The two access modes use the same virtual tool interface. The tool server reads one UTF-8 command per line and sends a header of `ok BYTES` or `error BYTES`, followed by exactly that many UTF-8 bytes. The supported commands are `ls`, `cat ID`, `scratch-get`, `scratch-set TEXT` and `budget`. Case records are read-only, scratch lasts for one server process and commands never execute on a host shell. Each fresh session permits 24 tool calls and 4,096 scratch bytes. The dispatcher rejects commands after its provisional 60-second limit. The [development pilot](pilot.md) enforces the end-to-end deadline, including model generation and time spent waiting on I/O.

Run `evaluate score 1 a` with one answer on standard input to get an exact success flag and separate schema, decision, amount, evidence and missing-record diagnostics. Run `evaluate score-pair 1` with world A's answer, a blank line and world B's answer on standard input for the family outcome. An empty or invalid answer fails. Pair evaluation requires both worlds to succeed. Scoring tolerates evidence order and rejects duplicates. A missing receipt requires its exact ID as the missing prerequisite and citations to the available order, invoice and policy. The scoring commands belong to the evaluator. A model process receives only its prompt and the command interface of its own world.

The self-check validates shared records, policy variation, retrieval, scratch and parser round trips. The test suite also exercises the protocol's authored worked example and command restrictions. Fixture tests provide implementation checks only. See the [pilot log](pilot.md) for model runs. Calibration and sealed evaluation remain separate.
