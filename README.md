# Come A Little Bit Closer

A radio explorer and research codebase comparing geographic and embedding neighborhoods. FastAPI and DuckDB back an HTMX explorer with an interactive globe and a three-dimensional PCA view. The five text baselines are Qwen3, BGE-M3, multilingual E5, EmbeddingGemma 2, and CLAP's text tower.

**Team progress (2026-11-04):** see [docs/PROGRESS.md](docs/PROGRESS.md) for a plain-language summary of the layer-wise probe, reflected-geography and fix results (each frozen and tested once on held-out cities), the fix's baselines, the fresh-towns test (frozen and tested once on 32,148 new towns), figures, and next steps.

## Run the demo on a new machine

### Start with the globe and coordinate control

Install Git and uv. The commands fetch Python 3.12 and a live station catalog. The coordinate control runs on a CPU and needs no model weights. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/afrenkai/ComeALittleCloser.git
cd ComeALittleCloser
uv python install 3.12
uv sync --locked --no-group cpu
uv run --locked --no-group cpu -m come_a_little_bit_closer.data.radio_browser
uv run --locked --no-group cpu uvicorn come_a_little_bit_closer.web.app:create_app --factory --host 127.0.0.1 --port 8765
```

Open the local explorer. In the bottom search dock, enter `New York` for **City of Origin** and `rock` for **Genre**, select **Spherical coordinates · control**, and click **Explore**. The results compare both rankings and their geographic distances by rank. **Neighbors** sets how many stations to rank, and the header button switches between light and dark. [Open the demo](http://127.0.0.1:8765/)

**Explore** or Enter resolves the city, centers the globe, and preserves your zoom. When several places match, select the intended one above the dock and submit again. You can add a region, for example `Springfield, Massachusetts`. New city lookups require internet access from the server, which caches recent searches. [Open-Meteo geocoding](https://open-meteo.com/en/docs/geocoding-api)

Ranked stations have numbered markers on the globe. Click a crowded group to choose a station by name and rank. Hover or focus a choice to highlight its station across the plot and rankings. Select a station to stream audio from its provider. **Aa** toggles the top station names.

After a search, drag the **Geography–Embedding** slider from either view, or press **Play** to animate stations from their real locations into PCA space with motion trails for the top results. Press **Play** again to return to the globe. The transition follows the current globe orientation and zoom, and colored arcs trace routes from the origin to ranked stations at the geography endpoint. The morph uses Three.js, WebGL 2, and bundled Natural Earth boundaries. In **Embedding**, orbit the point cloud or use **Info** to isolate a cluster.

Open **Trade-offs** to see geographic distance and cosine similarity for every eligible station. Look toward the upper right for distant stations the model considers similar. The marked points and dashed guides connect the scatter plot to the two top-k lists. Hover over a point to inspect its scores and ranks, or click it to listen.

Open **Rank changes** in the results drawer to see how stations move between the geographic and embedding rankings. Hover over a line or use the arrow keys to highlight its station across views. Click the line or press Enter to listen.

Open **Findings** from the title area for interactive plots of the paper’s layer probes, cosine neighbors, and station search results. The charts use bundled values from the recorded experiments and include links to their source tables and validation figures.

For a shared demo catalog, copy `data/processed/stations.duckdb` from a collaborator and skip the live fetch. A standalone snapshot at `data/raw/radio-browser-geolocated.json` also works. The server builds the database on startup when needed. The fetch command saves metadata and a checksum next to the snapshot and backs up an existing snapshot under `data/raw/snapshots/`. These files are outside Git.

### Generate learned station embeddings

Run these commands from the project root after fetching or restoring the station catalog above. The default uv environment includes CPU inference. The first build downloads the pinned model checkpoint and encodes each station's metadata.

```bash
uv sync --locked
uv run --locked -m come_a_little_bit_closer.models.batch --model qwen3
uv run --locked -m come_a_little_bit_closer.models.inspect
```

The build writes `data/processed/embeddings/qwen3.npz` and prints the number of stations reused and embedded. The inspection command lists the caches it finds, with their station counts and checkpoint revisions. To build a different cache, use `--model bge-m3`, `--model e5`, `--model embeddinggemma`, or `--model clap`. Each writes `data/processed/embeddings/<model>.npz`. Use `--all` to build all five. A full CPU build can take a long time. [Ampere batch setup](ops/README.md)

You can also copy a matching `<model>.npz` from a collaborator into `data/processed/embeddings/`. The first learned query downloads the pinned checkpoint if it is missing locally. When you update the catalog, run the batch command again. It reuses vectors by station ID and document hash. Use `--no-trust-legacy` to re-embed legacy caches that lack document hashes.

### Start the learned demo

Stop any running instance with Ctrl+C. Install DuckDB VSS to enable HNSW, then start the server with the default CPU environment.

```bash
uv run --locked python -c "import duckdb; duckdb.install_extension('vss')"
uv run --locked uvicorn come_a_little_bit_closer.web.app:create_app --factory --host 127.0.0.1 --port 8765
```

Try `Houston` and `jazz` with **Qwen3-Embedding · 0.6B** or the model you built. Selecting Houston, Texas, United States generates “I am currently in Houston, Texas, United States. Give me the closest radio station playing jazz.” using the model's native prompt. The full location label comes from the selected city-match dropdown. Geographic ranking uses the city's coordinates. The main embedding list uses exact cosine over genre-eligible stations, and **Before genre filtering** shows the unfiltered ranking. The first learned search per model builds the read-only HNSW index in memory from cached vectors for stations in the current catalog. The process reuses the index on subsequent searches. If VSS is unavailable, the server uses exact cosine. Set `CLOSER_USE_HNSW=false` when launching to select exact cosine explicitly. Restart the server after refreshing the catalog or embedding caches. The results show coverage for partial caches. [DuckDB VSS](https://duckdb.org/docs/current/core_extensions/vss)

The live demo catalog changes over time. Restore the recorded snapshot and outputs when reproducing a frozen experiment.

## Genre and distance

The query matcher resolves genres against the recorded MusicBrainz vocabulary. Both spatial rankings use the same genre-eligible stations, using exact catalog tags after case, spacing, hyphen, and ampersand normalization. Longer genre names take precedence over their substrings. API queries with multiple detected genres require an explicit genre. A contradictory genre is rejected. Results show the resolved genre for each query.

The main lists compare Haversine and full-dimensional cosine on that shared candidate pool. Mean distance, excess mean distance, and top-k overlap measure spatial ranking. **Unfiltered genre match** measures the fraction of the model's raw top-k stations with matching catalog tags. Its raw neighbors are available under **Before genre filtering**.

An unrecognized genre is shown as **All stations · no genre detected**. A recognized genre with no candidates produces empty spatial rankings. Matching is lexical; it does not infer taxonomy parents, synonyms, negation, or complex intent. The coordinate control uses unit-coordinate vectors rather than a learned encoder.

PCA and deterministic spherical k-means use the full embedded corpus for the selected model, or the full catalog for the coordinate control. The projection frame and cluster colors remain fixed across queries. Cosine retrieval uses original vectors, not projected distances. The globe always displays the full catalog independently of genre eligibility. Natural Earth geometry is unmodified; map colors are schematic.

## Embeddings and hardware

The CPU environment supports all five text encoders. [Generate a cache on CPU](#generate-learned-station-embeddings).

GPU use requires the Ampere dependency selection and the explicit `--ampere` command flag:

```bash
UV_PROJECT_ENVIRONMENT=.venv-ampere uv run --locked --no-group cpu --extra ampere -m come_a_little_bit_closer.models.batch --model qwen3 --ampere
```

The Ampere extra selects CUDA 12.9 wheels on Linux, matching the other projects. The CPU path selects CPU-only wheels. GPU jobs use a separate `.venv-ampere` so synchronization cannot replace the running CPU application's dependencies. Environment synchronization remains enabled on every run. Cached checkpoints are pinned in `models/catalog.py`; query encoders reuse the cache's revision and native prompts. Gemma checkpoint access may require the model's access grant.

Artifacts include station IDs, unit vectors, source checksum, checkpoint revision, document format, tokenizer limit, and encoder settings. Qwen/BGE use 1,024 dimensions, E5/Gemma 768, and CLAP 512. Loading rejects incompatible provenance. CLAP audio embeddings, audio-derived genre labels, and human annotation remain pending.

## Experiments

The primary frozen plan is [location-v2](experiments/location-v2.json): five models, 45 genres, twelve origins, and three geographic-block splits. The original six-tag pilot is retained.

- [Protocol](experiments/LOCATION_PROTOCOL.md): probes, controls, counterfactuals, and evaluation.
- [Expanded plan notes](experiments/LOCATION_V2.md): genre coverage and native-query amendment.
- [Findings](experiments/LOCATION_FINDINGS.md) and [run record](experiments/LOCATION_RUNS.md).
- [Explorer development record](experiments/EXPLORER_RUNS.md).
- [Remaining work](TODO.md).

Frozen final-embedding probes, country/global centroid controls, permutations, random features, origin counterfactuals, tokenizer audits, and retrieval evaluation are complete. Audio, human labels, buffered/family splits, and internal-layer probes are pending. Linear recovery does not establish causal use. The new web genre matcher and hardware defaults postdate the recorded experiment; they do not replace its frozen candidate pools or results.

Regenerate the report after restoring its frozen inputs and output files:

```bash
uv run --locked --extra research -m come_a_little_bit_closer.evaluation.location_report --config experiments/location-v2.json
```

Acquisition metadata is in `data/manifest.json`; exact experiment checksums remain in the frozen plans. The live API is not an archive. [Batch execution](ops/README.md) describes the compute-only remote boundary and Ampere commands.

## Development

`static/ui.css` ships with the app. When editing Jinja components or Tailwind classes, regenerate it from the project root with Node.js and npm.

```bash
npm ci
npm run build:css
```

The Jinja templates use shadcn-htmx components with the existing HTMX endpoints. The running demo serves local CSS and JavaScript assets. [Component source and license](src/come_a_little_bit_closer/web/static/vendor/ASSETS.md).

```bash
uv run --locked ruff check src tests
uv run --locked black --check src tests
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q
node --check src/come_a_little_bit_closer/web/static/explorer.js
uv build --no-sources
```

GitHub checks use CPU workers. Spatial checks validate H3 round trips, antimeridian candidates, exact-distance reranking on a tiny fixture, and both GeoJSON files' checksums, coordinate ranges, and ring closure. The model check constructs a one-layer, 16-dimensional random BERT locally and exercises the production tokenizer, encoder, normalization, and artifact round trip without downloading weights. It is an infrastructure fixture, not a semantic baseline.

The repository uses `master` as its base branch. Create feature branches with `git checkout -b feature-name`. API documentation is served at `/docs`. [Frontend contract](src/come_a_little_bit_closer/web/UI_CONTRACT.md), [vendored assets](src/come_a_little_bit_closer/web/static/vendor/ASSETS.md).

The findings plots display recorded values from `tab:h1-h3`, `tab:r1`, and `tab:search2`. The browser reads them from a bundled JSON file. [Paper results](paper/results.tex), [chart data](src/come_a_little_bit_closer/web/static/findings-data.json).

## Paper and formalization

`paper/final.tex` is the full paper draft (sections in `abstract.tex` through `discussion.tex`); `paper/proposal_extended.tex` is the eight-page TMLR proposal; `paper/basic_math.tex` records the mathematical setup. Compile from `paper/` with `pdflatex -interaction=nonstopmode -output-directory=build final.tex`, then `bibtex build/final`, then `pdflatex` twice (latexmk is not installed on BC Andromeda; locally, `latexmk -pdf -outdir=build final.tex` also works).

The Lean 4.19.0 / Mathlib v4.19.0 project formalizes geometry, ranking, losses, projection, eligibility, and evaluation definitions. From `formal/`, run `lake build ComeCloser`; a fresh checkout first needs `lake update` and `lake exe cache get`. These proofs do not verify the numerical solver, learned encoders, or H3 implementation.
