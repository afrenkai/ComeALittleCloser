# Local layer analysis — 2026-12-12

Scope: Qwen3-Embedding-0.6B, multilingual E5-base, BGE-M3 only. Larger models,
base-model pairs and instruction/pooling extensions are deferred.

## Fixed before performance scoring

- `local-cohort-v1.json`: ordinary P/PPL settlements with 501–999 residents,
  modified no later than 2026-10-31. Exclude reference-archive IDs and normalized
  names and all training-sample IDs/names; require globally unique names in
  cities500. Population/status stability before the old experiments places
  them outside all previously evaluated population bands and administrative
  exceptions, under the GeoNames modification-date contract. Original cluster
  snapshots/manifests were unavailable for a direct historical identity join.
- Session `68995`: prepared the cohort successfully, no scores read. 31,157
  eligible of 237,787 source rows; seeded sample 6,000, 102 country codes.
  Evidence, IDs, record dates, source hashes and exact selector source are
  preserved in `outputs/local-fresh-v1/` (`cohort-source.py` matches the
  preparation hash even if the working source is later formatted).
- `local-fresh-extract-v1.json`: same native MPS extraction implementation as
  the completed engineering stage; 12,000 rows per model, two text conditions.
- `local-depth-v1.json`: fixed one partition seed, two regimes, two conditions,
  native pooling at EVERY layer, both probe targets, within-country shuffled
  residual control, cosine and train-centered cosine neighbors, and true
  geographic-neighbor ceiling. Penalties/layer peaks use tuning places only.
  The existing 10k larger-city set is training only, never newly scored.

No score is interpreted as information erasure. Primary claims concern measured
declines from the tuning-selected layer to later layers/final output. Use
simultaneous max-deviation spatial-block-bootstrap intervals with Bonferroni
over 24 model/condition/regime/primary-metric families; report three consecutive
later layers as a sustained detected decline only if the corrected lower
bounds are positive and the tuning-selected peak itself improves on baseline.
Other targets and centered-cosine checks are descriptive.

Raw snapshots and native features remain outside Git. Historic frozen plans,
outputs and final-mode modules are untouched. Every completed analysis cell is
immutable, checksum-verified, and reused on resume; pauses occur between cells.

## Acquisition / implementation sessions

- `30601`, `84507`, `95479`: official GeoNames cities500/1000/5000 downloads.
- `68043`, `43788`: official Lean 4.19.0 toolchain download/extraction to `/tmp`.
- `46544`: pinned Mathlib cache setup for formal checks.
- `46544`: cache executable failed with a macOS linker/dyld error (exit 134).
  `49838` ran the same cache source through Lean's interpreter and succeeded.
- `40112`: `lake build ComeCloser` passed, including `LayerDepth.lean`.
- `32830`: fresh Qwen feature extraction completed, 48 chunks / 12,000 rows.
- `35206`: Ruff/Black passed; 15 focused tests passed (12 existing + 3 checks
  for tie-averaged neighbors, synthetic oracle recovery and equal block weight).

Final pre-scoring plan hashes:

- Cohort: `d503ea73d0f61a60ff51021dc765e8efec2246a9d838894f9b4717649b5a12ec`.
- Fresh extraction: `bed6b164e80aa581e8b22578d9eca5bda168e7a678c1319a25da7bc06f877b6c`.
- Scoring: `38a1a8aa5f02f70cb49fbee813f62b40881a07c3f4d52d6d7919369a30ee1e6d`.

All layer cells (Qwen 29, E5 13, BGE 25 outputs, times two text conditions and
two regimes) are frozen here BEFORE audit scoring: 116 + 52 + 100 = 268 cells.
The fresh tuning/audit place membership is shared across regimes; the blocked
regime further intersects those memberships with disjoint block assignments.
No audit place is used for tuning in either regime. Complete neighbor ties are
averaged rather than broken by geographically structured GeoNames ID order.

- Session `21259`: first frozen Qwen cell completed, then a bounded pause,
  exit 0. Coverage frozen by `splits.json` before scoring:
  - New places: 10,000 training cities, 2,318 tuning / 3,489 audit villages,
    112 audit blocks, 62 audit countries (82/111 country-ineligible excluded).
  - New blocks: 5,394 training cities, 128 tuning / 593 audit villages,
    20 audit blocks, 16 audit countries (352/730 ineligible excluded).
  Spatial coverage is narrow and tuning is small; keep the fixed split and
  report this limitation rather than choose a better seed after seeing data.
- Session `74104`: Qwen analysis resumed, reused cell 1, committed cell 2 and
  paused at the requested bound (exit 0).
- Session `72724`: Qwen analysis completed, exit 0, 116 immutable cells.
- Session `38447`: E5 fresh native extraction completed, 48 chunks / 12k rows.
- Session `64323`: E5 analysis completed, exit 0, 52 cells.
- Session `51619`: BGE-M3 fresh native extraction completed, 48 chunks / 12k rows.
- Session `23388`: BGE-M3 analysis started after E5 completed.
- Session `20062`: full Lean build passed with joint curve-deviation and
  bootstrap/Bonferroni definitions included.
- Session `23388` completed BGE-M3 analysis, exit 0, 100 cells. All 268 frozen
  cells across the three models are complete; no larger model was started.
- Session `6353`: verification-only resumes passed for all three models,
  checking every saved cell and per-place file; no fitting/scoring repeated.
- Session `47071`: independent metadata checks passed: train/fresh IDs and
  normalized names are disjoint; no audit place enters tuning in either regime;
  blocked training/tuning/audit regions are disjoint. The initial inline CLI
  syntax was corrected before running this verification; no research job ran
  from that failed preflight invocation.
- Sessions `9105`, `9709`: generated and refined the static report from saved
  outcomes only; six figures in PDF/SVG/PNG plus JSON and two CSV exports.
  Figure scales/layout and explanation were refined; numerical outcomes,
  thresholds, bootstrap protocol and frozen scoring code were unchanged.
- Browser review verified the final report, model cards, conclusions, embedded
  figures and export links. Temporary QA server stopped after inspection.

## Results

No corrected final decline in 24 prespecified primary comparisons; no detected
three-layer decline runs. Every corrected peak-minus-final interval includes
zero. This does not establish preservation or absence of geographic information.

City-country text, new-place regime, final native outputs:

| Model | Residual-probe gain over country centroid | Cosine-neighbor distance reduction | Tuning-selected cosine peak |
| --- | --- | --- | --- |
| Qwen3-Embedding-0.6B | −4.49 km | 4.01% | layer 27 of 28 blocks |
| multilingual E5-base | −0.07 km | 4.14% | input layer 0 of 12 blocks |
| BGE-M3 | +0.34 km | 4.56% | layer 11 of 24 blocks |

These are point estimates; corrected bands do not establish that every final
embedding beats the baseline. The true same-country nearest-neighbor ceiling
is 69.47% for new places. Native probes remain near the country-centroid and
within-country shuffled-label controls on this smaller-place transfer task.
The experiment therefore cannot locate a reliably measured late loss layer.

Artifacts: `reports/local-depth-analysis.html`, raw tables in
`reports/local-depth/`, six vector/bitmap figures in
`reports/local-depth/figures/`. Reproducibility and pause/resume instructions:
`docs/LOCAL_DEPTH.md`. Historic final-mode outputs and the paper are untouched.
