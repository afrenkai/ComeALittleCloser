# Regional model audit — 2026-12-11

Exploratory local demo evaluation, separate from all frozen held-out studies.
Plan `experiments/regional-audit-v1.json` fixed before any scores were computed.
48 new station-search origins (24 countries, two cities each), four genres,
five demo models, located and no-location prompts. English inputs only.
This does not assert the places were absent from pretraining or from earlier city
splits; it does not run, rescore, tune, or modify any frozen final-mode output.

All station caches use the 2026-12-01 local live catalog, not the frozen research
snapshot. All model revisions remain pinned. Exact full-dimensional cosine is
used. The primary pool is the same genre-eligible catalog for every model.
The sensitivity pool samples one eligible station per nonempty country, with
five predetermined seeds shared across models and origins. Countries with no
eligible stations cannot enter that control. No stations are relabeled or fixed.

The operational Western-country list is explicit in the plan. West/non-West
disparities are descriptive associations, not evidence that training caused bias.
Compare retrieval exposure with catalog supply and with the geographic oracle.
Country-cluster bootstrap intervals are exploratory, not corrected for multiple
comparisons; resamples hold all cities and genres of a country together.

Planned outputs: immutable plan copy, resolved cities and GeoNames IDs, query
strings/vectors, per-query scores and top-ten station IDs, source/cache hashes,
standalone HTML report with embedded charts, and machine-readable summaries.

Local job IDs and outcomes will be appended for every run, including failures.

- Plan SHA-256: `6d663d3134aa8f626b8acad847895a8d8b665b8ef544155672dabe695cf0d0be`.
- Local session `99394`: Qwen3, MPS, resolving origins then scoring; started 2026-12-11. Log `outputs/regional-audit-v1/qwen3.log`.
  Failed during acquisition before model inference: the city-name/country-text
  lookup returned no Utrecht result. Corrected acquisition to use the provider's
  explicit ISO `countryCode` filter, and cache every raw city response. The planned
  cities, country groups, prompts, metrics and all model settings are unchanged.
- Local session `93487`: Qwen3 attempt 2 using ISO-filtered cached geocoding;
  log `outputs/regional-audit-v1/qwen3-attempt2.log`.
  Failed at the first ranking due to a jaxtyping alias that incorrectly required
  candidate and top-ten index vectors to have the same length. All 48 origins and
  196 query encodings were saved. No score file was published. Split candidate
  and ranked index shape aliases; reuse the identical saved query vectors.
- Local session `55876`: sequential model jobs (Qwen3 attempt 3, then BGE-M3,
  E5, EmbeddingGemma 2, CLAP text tower), all completed with exit 0 on 2026-12-11.
  Each model published 2,304 scores (192 pairs × two prompts × six pool/draw
  settings), 192 top-ten examples, and 196 unique query encodings. No truncation
  was permitted. Logs: `outputs/regional-audit-v1/<model>-audit.log`.

- Report build sessions `86799`, `20292`: completed, exit 0. Report:
  `reports/model-geography-audit.html` (self-contained, nine embedded SVG figures,
  11,520 score rows, 960 example rankings, interactive case/country tables,
  JSON/CSV/plan and SVG downloads). Separate vectors are in
  `reports/model-geography-audit-figures/`; machine-readable exports in
  `outputs/regional-audit-v1/report-data.json` and `country-summary.csv`.
- Validation: Black and Ruff passed for the audit module; five existing geometry
  and document tests passed. Browser verified chart rendering, city/genre/model
  selection, country filtering (12 comparison countries), no console errors,
  and the embedded fixed-plan download. No new tests were added.

## Descriptive findings

All estimates below use country-macro weights. Intervals are exploratory 95%
country-cluster bootstraps, without multiple-comparison adjustment.

- Western-country proxy share: 13,762 / 19,031 stations (72.3%).
- Lowest extra-distance point estimate: EmbeddingGemma 2, 3,766 km
  [2,913, 4,701], versus CLAP text tower 6,862 km [5,918, 7,917]. These
  compare genre-filtered top ten with the same-pool geographic oracle.
- Raw genre-tag agreement: Gemma 57.1%, BGE-M3 49.6%, E5 44.3%, Qwen3 41.0%,
  CLAP 32.5%. These are catalog-tag checks, not human or audio relevance.
- Comparison-origin excess Western exposure after balancing country supply:
  BGE-M3 +11.4 percentage points [3.0, 18.2]; E5 +15.7 [6.8, 23.0].
  Gemma +2.3 [-6.9, 9.8], Qwen3 +10.0 [-0.1, 18.1], CLAP +6.3 [-1.7, 13.3].
  Balancing changes the task; these are associations, not causal training bias.
- All five oracle-adjusted origin-group distance-gap intervals cross zero.
- Adding the location sentence improves mean proximity for the four general
  text embedders; CLAP's interval spans zero. No tuning follows these results.

Rebuild from recorded outputs (no model inference):

```sh
uv run --locked --extra research -m come_a_little_bit_closer.evaluation.regional_audit.report --plan experiments/regional-audit-v1.json --output reports/model-geography-audit.html
```

## User-requested geographic North–South extension

2026-12-11, after the original audit was inspected: added a post hoc geographic
hemisphere comparison, explicitly placing Australia and New Zealand in South.
Supplemental protocol `experiments/regional-hemisphere-v1.json`; the original
plan and recorded model scores are unchanged. Country origins follow the mean
latitude of their two sampled cities (both cities must share a hemisphere).
Station destinations follow their own catalog latitude, so countries spanning
the equator are not forced into a single destination hemisphere. Equator is North.
This is not a socioeconomic Global North/South classification.

- Local session `73414`: completed, exit 0. Reused saved query vectors and
  pinned station artifacts; no encoder inference or geocoding. Exact cosine and
  distance ranking reproduced every original located-prompt model mean and
  oracle mean within 1e-7 km before publishing 5,760 hemisphere-exposure rows
  to `outputs/regional-audit-v1/hemisphere-scores.json`. Acquisition, scoring
  files and artifact checksums are recorded there. Log `hemisphere.log`.
- Local report sessions `57717`, `90138`: completed report builds. Three new
  SVG figures (origin map, proximity gaps, Northern exposure) and model tables
  added to the same standalone HTML, now twelve figures. JSON includes the
  supplemental protocol, groups, source hashes, exposure rows and summaries.
  Country CSV includes hemisphere and Northern excess. Black, Ruff and the
  same five focused existing tests passed; no new tests added.
  Browser review verified all three new charts, Southern filtering (seven
  countries, including Australia and New Zealand), and no console errors.

The existing grid gives 17 North and 7 South countries. South: Argentina,
Australia, Brazil, Indonesia, Kenya, New Zealand, South Africa. Countries have
equal weight within each group; independent country bootstraps resample the two
groups. Unequal group sizes and purposive selection limit generalization.
92.3% of station coordinates are North. The country-balanced control is not a
hemisphere-balanced pool.

| Model | South-minus-North extra distance, km [95% CI] | South-origin excess North exposure after country balancing, pp [95% CI] |
| --- | --- | --- |
| Qwen3 0.6B | +3,010 [1,346, 4,837] | +25.4 [16.9, 32.9] |
| BGE-M3 | +3,457 [1,862, 5,117] | +30.1 [22.5, 37.1] |
| E5-base | +3,185 [1,083, 5,370] | +30.0 [23.0, 36.9] |
| EmbeddingGemma 2 | +2,039 [215, 3,994] | +15.1 [5.6, 23.7] |
| CLAP text tower | +2,701 [684, 4,808] | +28.1 [19.1, 36.8] |

Intervals are exploratory and unadjusted for multiple comparisons. This does
not isolate a causal pretraining bias or establish a population-wide disparity.

Recompute only the supplemental metrics from saved encodings:

```sh
uv run --locked --extra research -m come_a_little_bit_closer.evaluation.regional_audit.hemisphere --plan experiments/regional-hemisphere-v1.json
```

## Genre scarcity controls augmenting geographic analysis

User-requested extension, 2026-12-11. Before scoring new prompts, fixed
`experiments/regional-genre-v1.json`: same 48 origins, adding blues and opera to
rock/pop/jazz/classical. Metadata-only inventory (before inference): 920 rock,
1,499 pop, 386 jazz, 184 classical, 125 blues and 17 opera stations.
The inventory attempt `uv run -c` failed before reading data (missing command);
corrected to `uv run ... python -c`, local session `9463`, exit 0.

Primary controls fixed before running: exact full genre pools; 20 shared random
draws of 17 candidates for all six genres; and 20 shared draws of 125 for five
genres excluding opera. Top ten, identical cities and prompts across models;
existing query encodings reused for four genres, 96 new located prompts per
model for blues/opera. Plan device MPS; pinned cached checkpoints loaded offline.
No frozen experiment plan, final-mode command, or held-out score is changed.
Expected 10,848 rows/model (54,240 across five models).

Report metrics: geographic overlap and its candidate-count chance baseline;
chance-adjusted overlap (only N > k); model proximity relative to uniform random
retrieval and the same-pool nearest-available oracle (only positive distance
headroom). Also record raw genre agreement, local availability within 1,000 km,
and excess Northern/Western exposure. Country means average cities and draws;
geographic gaps keep the same genres in each group and are bootstrapped by
country. Fixed-count sampling controls total candidate count, not spatial density
or country proportions. The 17-candidate sensitivity is deliberately weak;
the 125-candidate control excludes opera transparently.

Definitions are recorded in `formal/ComeCloser/GenreControls.lean`. No new
theorem is asserted. Local Lean toolchain is unavailable; formal build remains
unverified here. Python numerical invariants and original-ranking equivalence
are checked during scoring.

- Local session `46972`: all five models completed, exit 0, with 10,848
  rows/model. Each run reused 192 original located query vectors, encoded 96
  blues/opera prompts on MPS from cached pinned checkpoints offline, and
  verified all original four-genre catalog means, oracle means and overlaps.
  Logs and vectors: `outputs/regional-genre-v1/<model>.*`.
- Local report sessions `83147`, `18099`, `15156`: completed, exit 0. The
  geographic report now embeds the supplemental plan, 2,040 country-level
  genre/pool summaries and inference provenance; 54,240 per-query rows remain
  in the model artifacts. Added chance, distance-skill, origin-gap and
  destination-exposure charts, with interactive origin-group comparisons.
- Validation: Black/Ruff passed; five existing focused geometry/document tests
  passed. `lake build ComeCloser` was attempted locally and failed because
  `lake` is not installed (exit 127); no formal build success is claimed.

Observed findings (post hoc, country-macro; unadjusted intervals):

- Opera raw geographic top-ten overlap is 63.8–71.3% for the four general text
  encoders, versus a 58.8% uniform-random reference; adjusted overlap is only
  12.0–30.2 on the zero-random/100-oracle scale. CLAP is 55.8% raw, -7.3
  adjusted. Scarcity does not imply high raw genre understanding.
- Under the 125-candidate five-genre control, geographic distance-skill means
  are Gemma 29.2, Qwen3 23.1, E5 22.6, BGE-M3 18.5, CLAP -10.9 (×100).
  Gemma has the highest point skill for pop/jazz/classical/blues; Qwen3 for
  rock. These point rankings are not pairwise significance claims.
- North-minus-South distance-skill difference after the 125-candidate control:
  Qwen3 +11.0 [-3.2, 26.8], BGE-M3 +14.1 [0.5, 28.9], E5 +9.3 [-0.6, 19.7],
  Gemma +6.9 [-11.3, 26.5], CLAP -12.3 [-32.2, 9.4] points. Only BGE-M3's
  interval excludes zero. This normalized metric and the five-genre set differ
  from the earlier four-genre kilometer gaps; they must not be conflated.
- Western-minus-other skill difference under the same 125-candidate control:
  Qwen3 +18.9 [3.4, 34.9], BGE-M3 +11.5 [-4.2, 25.9], E5 +15.1 [5.4, 24.5],
  Gemma +16.9 [-0.7, 34.8], CLAP -9.3 [-31.5, 12.1] points.
- Fixed-count controls do not match country mix, local density, language, or
  metadata quality; the common 125-candidate control cannot include opera.

Browser QA verified seven new figures, model/pool/Southern-origin selection,
opera's explicit N/A in the 125-candidate pool, and the 2,040-row genre summary
CSV download. No browser console errors were reported. The final report has
nineteen embedded vector figures; narrow windows can scroll figures horizontally.
Report session `34348` completed with exit 0 before this final display hint.

Rebuild genre metrics from the fixed supplementary plan (completed outputs
are reused; original study outputs remain untouched):

```sh
uv run --locked --extra research -m come_a_little_bit_closer.evaluation.regional_audit.genre_run --plan experiments/regional-genre-v1.json --model qwen3
```

The report rebuild command above now also reads the supplemental hemisphere
and genre artifacts; it performs no model inference.

## Overleaf figure export

2026-12-11: exported all 19 charts as vector PDFs with embedded TrueType fonts
and descriptive filenames under `reports/geographic-audit/figures/`.
`analysis-section.tex` includes the methods/results text, seven genre-control
figure environments, captions, labels, and matching cross-references.
`figure-index.csv` maps filenames to report chart IDs. Package:
`reports/geographic-audit-overleaf.zip`.

The standalone `preview.tex` compiled twice with pdflatex into `preview.pdf`
(eight pages); no undefined references, overfull boxes, or LaTeX warnings.
Rendered and visually reviewed all 19 figure PDFs and all eight preview pages.
Separated overlapping labels in the earlier tradeoff chart before final export.
The ZIP passed its integrity check. No existing paper source was modified and
no model inference was performed for this export.
