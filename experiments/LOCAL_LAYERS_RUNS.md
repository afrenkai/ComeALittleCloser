# Local native layer acquisition — 2026-12-12

Plan `experiments/local-layers-v1.json` was written before acquisition runs.
This is native feature extraction only, not a new held-out evaluation or a
rerun of the frozen historical probe study. See `docs/LOCAL_LAYERS.md`.

Official GeoNames sources downloaded in session `6636` (exit 0). Acquisition
checksums are fixed in the plan; files live under `data/raw/local-layers-v1`.
The current snapshot can overlap old held-out cities. No geographic score will
be computed for this acquisition sample under this plan.

Protocol: seed 20261212, 10,000 places with unique city-country text, two
unprefixed text conditions, native model pooling, MPS float32 forward passes,
float16 all-layer storage, batch 32, chunk 256. Model order: Qwen3-0.6B, E5-base,
BGE-M3, sequentially. Model runs are manually advanced at boundaries.

The pause/resume check starts Qwen for one chunk, requests a global pause,
checks that a normal run does no work, then resumes and verifies reuse of the
original committed chunk. Live event records and process IDs are retained in
`outputs/local-layers-v1/events.jsonl`. All failures and cancellations also go
there if they occur after the progress manifest is opened; record preflight
failures below.

Plan SHA-256: `056c869a618379f15e33221c176026e179e23189ba4ec5724282da252eba4668`.

- Session `97843`: initial checks; 12 existing extractor tests passed. Ruff
  reported a long status line, corrected before any extraction run.
- Session `8959`: Black/Ruff passed; Qwen extracted one chunk and paused by
  `--chunk-limit 1` (exit 0).
- Session `72813`: global pause created; a normal Qwen run did no work; status
  showed one saved chunk. Original chunk SHA-256
  `52a790a7cb047a092b0f933e69db90ce780e9ccc1ece4417ea60965e7dd498d1`.
- Session `87551`: resume committed chunk 2 and paused (exit 0). The original
  chunk checksum was unchanged, demonstrating reuse.
- Session `17023`: live Qwen resumed; an external `PAUSE` file stopped it at
  the next chunk boundary with 32 chunks saved, exit 0.
- Session `15825`: E5 preflight encountered the global pause and did no work,
  exit 0. This alone is not evidence of concurrent-lock exclusion.
- Session `29219`: Qwen resumed from its 32 committed chunks.
- Session `10741`: deliberately attempted E5 while Qwen was active; the global
  lock refused it before model loading (expected preflight exit 1). No E5
  features were produced by this exclusion check.
- Session `29219` completed Qwen, exit 0, 80 chunks and 20,000 text rows.
  Sample: 10,000 places across 199 country codes, from 34,275 source entries;
  32,406 entries had known countries and unique city-country text before
  sampling. This distribution is not country-balanced.
- Session `58323`: E5-base completed, exit 0, 80 chunks and 20,000 text rows.
- Session `12197`: BGE-M3 native extraction started after E5 completed.
- Session `12197` completed, exit 0, 80 chunks and 20,000 text rows.
- Final Black/Ruff and `git diff --check` passed. No new test files were added.
- Session `32885`: verification-only resumes of the three completed models;
  exit 0. Each verified its saved identity, checksums and shapes, then skipped
  extraction. Final status confirmed all three complete and no pause pending.

## Completed acquisition

| Model | Native pooling | Outputs incl. input | Text rows | Saved chunks | Forward/pooling/copy time | Feature bytes | Minimum stored-final/native cosine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-Embedding-0.6B | last token | 29 | 20,000 | 80 | 28.21 s | 1,187,850,240 | 0.9999999719 |
| multilingual E5-base | attention-mask mean | 13 | 20,000 | 80 | 8.65 s | 399,370,240 | 0.9999999721 |
| BGE-M3 | CLS | 25 | 20,000 | 80 | 15.83 s | 1,024,010,240 | 0.9999999711 |

Times sum actual committed-chunk extraction calls, including GPU synchronization
and CPU copies, but exclude loading, storage, hashing, restart overhead and
independent agreement checks. They are not end-to-end study runtimes. All
features were finite; no inputs were truncated (maximum 20/21/21 tokens).
Total feature payload including NPY headers: 2,611,230,720 bytes (~2.43 GiB).
All models used exactly the same ordered places and ran sequentially on MPS.

The feature-acquisition stage is complete. It makes no finding about where
geographic information is lost. The subsequent probe/cosine-neighbor stage
needs a separately documented safe evaluation cohort; this current snapshot
has not been certified disjoint from historical held-out cities.
