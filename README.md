# takediff

Audio diff tool for long-form narration edits. The first milestone is a Python CLI that:

- aligns two related audio files even when local insertions/deletions shift timing,
- classifies timeline regions as `same`, `changed`, or `uncertain`,
- exports JSON logs and an HTML report,
- can evaluate the included sample against the five required changed regions.

See [docs/initial-spec.md](docs/initial-spec.md) for the current implementation contract.
