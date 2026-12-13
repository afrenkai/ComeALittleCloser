# Three-model layer analysis

The completed acquisition is followed by `experiments/local-depth-v1.json`.
The extension to larger checkpoints and base-model pairs is deferred.

## Run, pause and resume

From `~/Documents/ComeALittleCloser`:

```sh
./ops/local-depth status
./ops/local-depth pause
./ops/local-depth resume --model qwen3
```

Use `e5` or `bge-m3` for the other models. `Ctrl+C` finishes and saves the
active layer/split cell, then stops. For an immediate pause without launching
Python, use `touch outputs/local-depth-v1/PAUSE`. Each cell usually takes less
than a second on the benchmarked Mac; checkpoint verification/loading can
take longer. A resume verifies code/plan/source identities, completed JSON
and per-place outcome hashes, then skips those cells. Completed models do no
new fitting or scoring. A global lock refuses simultaneous model analysis.

For a bounded session:

```sh
./ops/local-depth resume --model qwen3 --cell-limit 1
```

Analysis has its own pause flag, separate from acquisition's
`outputs/local-layers-v1/PAUSE`. Fresh feature acquisition uses:

```sh
./ops/local-layers resume --plan experiments/local-fresh-extract-v1.json --model qwen3
```

It has the pause flag `outputs/local-fresh-v1/PAUSE`. All three acquisition
jobs and all three analysis jobs run sequentially, with no automatic queue.

## Cohort and protocol

- Training: the existing 10,000 city-feature sample, training labels only.
- Fresh places: 6,000 seeded ordinary P/PPL settlements of 501–999 residents,
  unchanged since at least 2026-10-31. Exclude IDs and normalized names in the
  1000/5000/15000 reference archives and the training sample; retain globally
  unique names in cities500. This band/status is outside the old studies'
  eligibility under GeoNames' modification-date/selection contract. Original
  cluster snapshots/split manifests were unavailable for a direct join.
- Shared tuning/audit partition prevents a place used for audit in one regime
  from entering tuning in the other. Name and name-country forms stay paired.
- New places: train on all larger cities; tune/audit on eligible fresh places.
- New blocks: exclude complete 10° blocks from training and tuning; further
  restrict the shared fresh tuning/audit memberships to the matching blocks.
- A country needs ten training candidates. Report coverage/exclusions. The
  blocked regime has only 128 tuning and 593 audit places in 20 blocks / 16
  countries. It is a limited generalization check, not a globally complete test.
- Normalize native pooled states at every layer. Fit sphere and country-
  residual ridge probes and within-country shuffled residual controls; select
  penalties on tuning-block mean error, never audit error.
- Retrieve ten same-country training candidates by cosine and by train-mean-
  centered cosine. Average tied cutoff candidates rather than use ID order.
  Compare distance with random candidates and the true nearest-neighbor ceiling.
- Score equal-weight geographic blocks. Frozen primary comparisons use 5,000
  block-bootstrap replicates, jointly covering all layer scores and all
  tuning-selected-peak contrasts, with Bonferroni over 24 primary families.
  Other controls and text/model differences are descriptive.

This is study-new data, not necessarily absent from model pretraining. It tests
transfer from larger places to smaller settlements. It does not identify a
causal effect of retrieval training or prove information erasure.

## Artifacts and report

`outputs/local-depth-v1/<model>/` contains immutable per-cell JSON, compressed
per-place gains/baseline errors and audit row IDs, plus `progress.json`.
`events.jsonl` records starts, commits, pauses and failures. Both source
feature manifests, the fixed split and relevant numerical code are fingerprinted.
Raw features remain in `outputs/local-layers-v1/` and `outputs/local-fresh-v1/`.

Report generation reads saved results; it does not refit or rescore places:

```sh
uv run --locked --extra research -m come_a_little_bit_closer.evaluation.local_depth.report
```

Open `reports/local-depth-analysis.html`. It embeds six figures with analysis;
PDF/SVG/PNG versions are together in `reports/local-depth/figures/`. Raw summary
JSON and layer/comparison CSVs are in `reports/local-depth/`. Run log:
`experiments/LOCAL_DEPTH_RUNS.md`. Formal definitions:
`formal/ComeCloser/LayerDepth.lean`, checked with `lake build ComeCloser`.

Historical frozen plans and final-mode outputs are unchanged. Never delete a
completed audit cell to try a new setting. An interrupted uncommitted cell can
resume only under its identical numerical identity; parameter/method changes
need a new plan and an appropriate untouched evaluation cohort.
