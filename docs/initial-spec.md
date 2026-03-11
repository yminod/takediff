# Initial Spec

## Scope

The first milestone ships a CLI-oriented vertical slice:

- FFmpeg-based audio normalization to mono 16 kHz WAV
- log-mel feature extraction
- coarse monotonic alignment between old/new content
- frame-wise distance scoring and smoothing
- segment labeling into `same`, `changed`, `uncertain`
- JSON and HTML output
- sample evaluation using v2-ground-truth projected into the v4 timeline via the inferred alignment

## Acceptance Criterion

For the bundled sample pair, the following five `v2`-timeline ground-truth intervals must each overlap at least one output segment labeled `changed` after projection into the `v4` timeline:

1. `0:32:57-0:33:03`
2. `0:38:44-0:38:49`
3. `0:55:03-0:55:15`
4. `0:55:57-0:56:06`
5. `1:51:41-1:52:23`

No extra precision/recall constraint is imposed in this milestone.

## Timeline Semantics

- Internal alignment keeps both old/new times.
- Human-facing reports use the new file timeline by default.
- `uncertain` includes both:
  - `distance_uncertain`
  - `alignment_uncertain`

## Initial Defaults

- Resample: 16 kHz mono
- Frame length: 25 ms
- Hop length: 10 ms
- Mel bins: 64
- Coarse alignment window: 4.0 s
- Coarse alignment hop: 2.0 s
- Decision hop: 0.5 s
- Decision window: 1.0 s
- Smoothing width: 1.5 s
- Minimum segment duration: 0.5 s
- Thresholds:
  - `same_threshold = 0.18`
  - `changed_threshold = 0.32`

These defaults are tuned for narration-first material and are expected to change with empirical testing.

## Outputs

- `summary.json`
- `segments.json`
- `alignment_path.json`
- `evaluation.json` when ground-truth is available
- `report.html`

## CLI

```bash
takediff OLD_FILE NEW_FILE --out ./out
```

Optional flags allow overriding thresholds and time-resolution parameters.
`--evaluate-sample` enables the built-in five-interval acceptance check for the bundled sample pair.
