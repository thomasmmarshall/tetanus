# Study 002 exact development token inventory

The hypothesis is that one or both candidate context capacities can hold the
complete registered development roster and each arm's full generation reserve.
The inventory reports exact prompt length and required capacity for all 324
cells, alongside counts above 1024 and 1536 per arm. Required capacity is the
rendered prompt plus the registered reasoning cap, closure token for Thinking,
and 16 final tokens. The Thinking-512 reserve is 512 + 1 + 16 = 529 tokens,
leaving 495 and 1007 prompt tokens at the candidate capacities.

Use the original 2048 rendering and identical token validation and fingerprint
logic from the live preflight. The parent sends only public requests and verifies
the full roster independently. Each checkpoint runs in a separate worker using
full uncached verification and the same open descriptor in a vocabulary-only
loader. The worker never allocates a context, runs a forward pass, or receives
scoring keys. Its output is neither an approval nor a generation receipt.

A dedicated physical Mac grant and reviewed commit are prerequisites. The
supervisor uses one 180-second deadline covering verification, vocabulary load,
tokenization and worker teardown for both checkpoints. Check pressure and swap
before and after the full inventory and each checkpoint, and after its vocabulary
opens. Abort on the first bad sample, invalid proof, timeout or worker failure.
Only a complete clean run emits the cell inventory and aggregate. Keep raw
events and process diagnostics in the private, ignored output directory. Use the
registered exact model paths and a trusted checkout and toolchain.

After a separate grant, from the clean released checkout:

```sh
python3 -B experiments/002/inventory.py --protocol vocabulary-inventory-v1 \
  --models /absolute/path/to/models --released-commit FULL_REVIEWED_SHA --mac-slot-granted
```

The command creates a new run directory and rejects an existing one. Building the
shim and validating the frozen export precede the 180-second inventory. Report
the full roster's measured lengths before proposing any change to context or
study controls. An arithmetic fit does not establish physical memory fit.
