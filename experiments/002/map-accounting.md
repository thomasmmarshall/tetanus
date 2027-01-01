# Study 002 · File-backed map accounting

Hypothesis. An interval ledger can distinguish multiple logical views from covered backing bytes without estimating RSS. Compare an endpoint sweep with independently enumerated byte and page sets on invented rows. Include identical, nested, partially overlapping, adjacent and disjoint intervals, triple coverage, distinct backing IDs, independent copies and invalid bounds. Require exact equality for all counters. Stop at the first disagreement or accepted invalid input. No model, host probe, timing or sealed evaluation is involved.

One input describes a synchronized snapshot. Each row identifies a single logical view, its consumer and an authoritative backing object with known file size and half-open offsets. Logical bytes sum view lengths. Unique bytes are the union per backing object. Shared bytes count coverage by at least two distinct consumers once. The duplicated sum is logical bytes minus unique bytes and can include multiple aliases by one consumer. Page-rounded union counts touched file-offset pages per backing object, including final-page rounding. Uncovered file bytes can be gaps or unreferenced edges. Independent copies require separate allocation evidence and a separate counter. A report with unknown backing identity or offsets cannot populate the exact interval ledger. None of these counters measures physical residency.

The historical loaded arm reported CPU_Mapped 304.28 MiB and MTL0_Mapped 2,375.91 MiB against a 2,497,281,120-byte file. **If** each displayed total represents its consumer's internally deduplicated file-backed span on that one file, inclusion–exclusion gives the bounds below. If the totals instead include overlapping rows within one consumer, padding outside the exact file length, independent storage or different backing identities, they cannot supply these cross-consumer bounds. The display values are treated as rounded to two decimals, conservatively including both endpoints.

- File length is exact. Convert each displayed total to a closed byte envelope using ±0.005 MiB, then ceil its lower endpoint and floor its upper endpoint.
- Intersection lies between max(0, lower CPU + lower Metal − file length) and min(upper CPU, upper Metal). Union lies between max(lower CPU, lower Metal) and min(file length, upper CPU + upper Metal).
- The tied Q6_K tensor shape implies 2,100 bytes per row and 319,065,600 bytes for 151,936 rows. Shape and request order alone do not establish its offset, its intersection with the Metal wrapper, or physical memory reclaimable by omitting a view.

A directory can establish tensor offsets, layout, whether a separate output tensor is listed and an exact union for identified tensor ranges. It cannot establish live wrapper spans, copies or release points. A backing-aware mapping report could establish actual logical wrapper overlap if it records exact offsets and object identity. Neither supplies a residency or headroom measurement. Keep the existing load hold. Even a proven shared wrapper would leave open whether a changed loader improves load pressure or reaches context allocation. See the [allocation record](allocation.md).

## Offline results

| Quantity | Lower bytes | Upper bytes |
| --- | ---: | ---: |
| CPU_Mapped envelope | 319,055,463 | 319,065,948 |
| MTL0_Mapped envelope | 2,491,316,962 | 2,491,327,447 |
| Conditional intersection | 313,091,305 | 319,065,948 |
| Conditional union | 2,491,316,962 | 2,497,281,120 |

Under the same assumptions, CPU-exclusive coverage is at most 5,964,158 bytes, from file size minus the Metal lower bound. This is an exclusive **file-offset** bound. It is not an estimate of bytes saved by removing a CPU view. Exact page-rounded coverage cannot be recovered without offsets.

The three controls passed with Python 3.9.6 on arm64 macOS, no extra flags besides `-B`, and the sources in this change based on `6844495998cb2f773b5af095e6abaea40ad21cb4`. The independent byte and page enumeration agreed across 24 input orders. No seed or model revision was used for the synthetic control. The historical arm is pinned in the allocation record. Reproduce with `python3 -B experiments/002/test_map_accounting.py`.
