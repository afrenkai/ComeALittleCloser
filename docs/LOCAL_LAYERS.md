# Local model-by-model layer extraction

The next stage after the MPS pilot is **feature acquisition**, under
`experiments/local-layers-v1.json`: 10,000 sampled GeoNames places, each as a
name and as `name, country`, for Qwen3-Embedding-0.6B, multilingual E5-base,
and BGE-M3. One model runs at a time; no automatic model queue is started.
The models use their native pooling, no instruction or query/document prefix,
and no numeric coordinate input. Layer 0 is the initial embedding output.

Run these commands from the repository (each uses the locked uv environment):

```sh
./ops/local-layers status
./ops/local-layers pause
./ops/local-layers resume --model qwen3
```

Replace `qwen3` with `e5` or `bge-m3` to run that model. `run --model ...` starts
or continues a model unless a global pause is pending; `resume` clears that
pause. Run in a terminal that stays open until the model completes. No daemon,
remote service, or SSH tunnel is needed.

`Ctrl+C` requests a graceful stop after committing the active 256-string chunk.
The `pause` command does the same from a second terminal or this chat. A hard
termination can lose only the uncommitted chunk; rerunning `resume` verifies
and reuses committed chunks. The current Python forward pass cannot be paused
mid-operation, so a pause takes effect at the next chunk boundary.

For an immediate file-based pause without starting Python:

```sh
touch outputs/local-layers-v1/PAUSE
```

For a bounded session (one additional chunk), use:

```sh
./ops/local-layers resume --model qwen3 --chunk-limit 1
```

Completed models are checksum-verified and skipped when resumed. A global
nonblocking lock refuses a second simultaneous model. Status shows the last
recorded state; a power loss may leave it marked `running`, in which case
`resume` checks the chunks and continues after acquiring the lock.

## Checkpoints and provenance

- `outputs/local-layers-v1/places.json`: ordered IDs, text fields, coordinates
  (labels only), sample size and source count. Duplicate city-country text is
  excluded before seeded sampling; repeated name-only strings remain, because
  removing the country intentionally leaves ambiguity.
- `outputs/local-layers-v1/<model>/progress.json`: plan, sample and code hashes,
  pinned checkpoint revision, package versions, native pooling, per-chunk
  shape/checksum/timing/token count/final-vector storage agreement.
- `outputs/local-layers-v1/<model>/<condition>-<start>-<stop>.npy`:
  float16 arrays in `[layer, place, hidden]` order. Place positions are the
  half-open range in the filename; both conditions share the sample order.
- `outputs/local-layers-v1/events.jsonl`: append-only starts, resumes,
  chunk commits, pauses, failures and completions, with process IDs and UTC times.
- `outputs/local-layers-v1/plan.json`: exact plan copy.

Resume refuses changes to the plan, data, relevant code, checkpoint revision,
or recorded package versions; use a new plan/output directory for changes.
Atomic chunk replacement precedes the manifest commit. A chunk left by a crash
before its manifest commit is recomputed on resume. Source and feature files
stay outside Git; acquisition hashes remain in the plan.

## Research boundary

This is not a new held-out geographic evaluation. The downloaded snapshot can
overlap cities already used by the frozen historical experiments. Extraction
does not read or produce geographic test scores. The next scoring plan must
identify historical development-only places or obtain genuinely fresh places
and exclude all previously used held-out IDs/texts before defining new claims.
Do not send this entire sample through final-mode probes. No old frozen plan,
test result, or feature cache is modified.

Any future split must also group identical name-only inputs and keep both text
forms of a place in the same partition, to prevent text or paired-place leakage.

The CPU/MPS and independent native-encode checks were completed in the pilot.
Each new chunk additionally checks its stored final-layer vector against the
native forward output, and refuses truncation or nonfinite features. This does
not repeat the independent CPU check on all 20,000 strings.
