# Sources and Licensing

This task wraps the published Valen-0.8B training recipe task tree distributed via
`hypervolve-ai/rsi-compass-assets`. Material identities and file checksums are recorded in
`provenance.json` and `source-manifests/`. This repository does not relicense models, datasets, or
vendored evaluation tools.

Original license files are preserved through external read-only subtrees, including the model
directory's `LICENSE`, JevBench's `LICENSE`, and licenses and package metadata for vendored JevBench
and Decision Index. The initial model and training/evaluation datasets remain governed by their
respective original terms.

The Harbor layer adds container isolation, GPU budget enforcement, completeness checks, output
formatting, and an independent post-run audit protocol while keeping the scorer, checkpoint gate,
validation evaluator, and audit prompts intact.
