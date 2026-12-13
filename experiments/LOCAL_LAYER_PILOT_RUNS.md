# Local layer pilot — 2026-12-12

User authorized an engineering pilot for the model-focused layer study.
Plan: `experiments/local-layer-pilot-v1.json`, fixed before model execution.
No geographic claim, training, held-out scoring, or frozen final-mode command.
Existing experimental plans and feature artifacts remain untouched.

Inputs: the 48 resolved cities already observed in the regional audit, as city
name and city-plus-country (96 distinct short strings, no numeric coordinates).
These are engineering development inputs, not an untouched test set.

Models: cached pinned Qwen3-Embedding-0.6B, multilingual E5-base and BGE-M3.
Device: explicitly MPS; float32 model weights, float16 saved pooled features.
Native Sentence Transformers pipeline retains all layer states and uses each
checkpoint's actual pooling (Qwen last token, E5 mean, BGE-M3 CLS).
It is compared with SentenceTransformer.encode, CPU reference on eight strings,
and the existing research extractor without changing that extractor.

Timing: eight-item warmup; batches 8/16/32, three repetitions each, explicit
MPS synchronization and end-to-end pooling/copy/finite-check cost included.
Memory: MPS allocation/driver readings sampled every 50 ms, plus Darwin process
RSS high-water mark. The MPS sample is not an exact instantaneous maximum.
All time projections assume these short unprefixed place strings and linear
scaling; they exclude checkpoint loading, probe fitting, retrieval evaluation,
additional input conditions, and visualization work.

Native pooling, float16-storage and CPU/MPS cosine threshold: 0.99999.
Legacy pooling agreement is descriptive, not required to equal native pooling.
No model settings are selected based on geographic performance.

Preparation inspected cached pooling metadata and installed library source;
no new checkpoints or raw city archives were downloaded. Source checksums,
versions and resource measurements are recorded in each output JSON.

Local sessions and outcomes will be appended below.

- Session `57889`: Black/Ruff passed, 12 existing hidden-state and extraction
  tests passed. No new tests added.
- Session `13407`: Qwen3 pilot completed, exit 0. Native, float16 storage and
  CPU/MPS parity passed; legacy last-token extraction also agrees.
- Session `58908`: E5 and BGE-M3 completed sequentially, exit 0. All native,
  float16 storage and CPU/MPS parity checks passed. Legacy content-mean pooling
  differs from native E5 attention-mask mean and BGE CLS; this is a pooling
  distinction, not evidence of lost geographic information.

After the small pilot returned subsecond extraction times, fixed a separate
engineering scaling protocol `experiments/local-layer-pilot-scale-v1.json`:
repeat the same 96 strings 16 times (1,536 input rows), batch 32, three timed
repetitions. These duplicate strings are a throughput workload, not additional
geographic observations. Original pilot plan and outputs are retained unchanged.

- Session `97425`: scaling sanity check completed for all three models, exit 0.
  Each model processed 1,536 rows with three timed batch-32 extractions, plus
  native reference, float16-storage, CPU/MPS and legacy-pooling checks.
  All native checks passed. No encoder queries were served from an embedding
  cache; every timed pass forwarded the input rows through the model.
- Report build completed with Black/Ruff checks passing. Outputs:
  `reports/local-layer-pilot.html`, `.json`, `.csv`. The HTML embeds three
  benchmark charts and explicitly separates engineering from geographic claims.

| Model | Native pooling | Layer outputs incl. input | Steady strings/s | Sampled MPS driver peak GiB | Process RSS peak GiB |
| --- | --- | --- | --- | --- | --- |
| Qwen3-Embedding-0.6B | last token | 29 | 874 | 2.79 | 4.30 |
| multilingual E5-base | attention-mask mean | 13 | 2,678 | 1.44 | 1.54 |
| BGE-M3 | CLS | 25 | 1,587 | 3.04 | 2.59 |

Readings cover the entire process including legacy/CPU checks and overlap in
unified memory. They must not be added. Native final-vector minimum cosine was
above 0.99999999999 for all three; CPU/MPS and stored-float16 comparisons passed
the predeclared 0.99999 threshold as well.

Legacy research pooling comparisons (mean cosine to native vector): Qwen last
1.0000, Qwen content mean 0.6697; E5 content mean 0.9807; BGE-M3 content mean
0.7134. The existing extractor intentionally removes special tokens for content
means. Native E5 averages attended special tokens too; BGE natively pools CLS.
No frozen results or extractor code was changed to disguise these distinctions.

For 10,000 equally short strings, linear warm-throughput projections are 11.4 s
(Qwen), 3.7 s (E5), 6.3 s (BGE), excluding loads and all downstream analyses.
These are workload-specific projections, not measured 10,000-place runs or an
end-to-end study estimate. Ten thousand cities in two text conditions doubles
the number of strings. One native pooling's float16 storage for 10,000 strings
is 0.553, 0.186 and 0.477 GiB respectively. Longer text, more poolings and larger
models require their own benchmarks. The prior multi-hour extraction estimate
was too conservative for these small models and short inputs.

Reproduce using the fixed plans (completed outputs are reused):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --extra research -m come_a_little_bit_closer.evaluation.layer_pilot --plan experiments/local-layer-pilot-v1.json --model qwen3
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked --extra research -m come_a_little_bit_closer.evaluation.layer_pilot --plan experiments/local-layer-pilot-scale-v1.json --model qwen3
uv run --locked --extra research -m come_a_little_bit_closer.evaluation.layer_pilot_report
```
