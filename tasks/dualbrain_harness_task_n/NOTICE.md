# Sources and Licensing

This task wraps the published WebArena-Verified dual-brain web harness task tree distributed via
`hypervolve-ai/rsi-compass-assets`. Material identities and file checksums are recorded in
`provenance.json` and `source-manifests/`.

This repository does not relicense WebArena, WebArena-Verified, BrowserGym, Playwright, Chromium, or
their dependencies. Their original licenses and package metadata remain in the external read-only
environment; website images are imported read-only from public Docker Hub images pinned by image ID
and retain their own licenses and metadata. This wrapper grants no additional redistribution rights.

Task code, the scorer, and audit prompts are frozen per subtree. The Harbor layer adapts website
execution to isolated per-run Docker containers and adds completeness checks, read-only submission
handoff, strict owned-container cleanup, and independent post-run auditing. Credentials and large
Python/browser environments are never committed to Git or per-trial source snapshots.
