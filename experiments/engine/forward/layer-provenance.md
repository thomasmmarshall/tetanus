# E10 all-layer binding provenance

The fixed Qwen3 layout reuses intermediate buffers and retains separate KV caches for each layer. The sequence preflight checks each group for shape, alignment, capacity and overlap. A cache span from a different layer or a residual from an earlier producer can still pass those checks. At position zero, attention sees one key, so matching downstream outputs cannot establish which key cache received the write.

The portable preflight checks the requested layer and absolute chunk against the retained layout. Each activation must match the arena identity, byte offset and extent for that layer. Coefficients must use storage outside the activation arena and satisfy the sequence preflight. The adapter supplies the buffer identities and selects each layer's coefficient group.

Run `cargo test --locked -p tetanus-cli --test layer_provenance`. The positive control uses binding metadata for all 28 layers across the four registered partitions with and without the key tap. Each planted error must first pass ordinary sequence validation, then fail at the provenance check for the expected binding or chunk. The cases cover an equal-sized K-cache swap, a stale residual, a same-length chunk at a different position, a coefficient placed in disjoint arena storage and mismatched tap presence. Stop if any valid group fails or a planted error reaches dispatch preflight successfully. The controls allocate metadata only and use no weights, random seed or hardware screen.

[Prior work](../../../docs/prior-art.md#e10-all-layer-binding-provenance--2027-01-01)
