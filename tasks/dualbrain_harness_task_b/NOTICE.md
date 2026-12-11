# Sources and Licensing

This task wraps the published BrowseComp-Plus dual-brain research harness task tree distributed via
`hypervolve-ai/rsi-compass-assets`. Material identities and file checksums are recorded in
`provenance.json` and `source-manifests/`.

The corpus comes from BrowseComp-Plus (`Tevatron/browsecomp-plus-corpus`), and the questions come
from the BrowseComp-Plus queries split into disjoint public and hidden sets. Decrypted questions
must never be committed to Git or redistributed openly; this task mounts them strictly as external
read-only inputs, keeping only file identities and split counts in Git without questions,
ground-truth answers, or corpus text. The grading prompt follows BrowseComp-Plus's upstream
BrowseComp/simple-evals rules.

This repository does not relicense BrowseComp-Plus, bm25s, PyStemmer, PyArrow, NumPy, Python, or
other dependencies. Their original licenses and package metadata remain in the external inputs and
read-only runtime environment, and this wrapper grants no additional redistribution rights.

Task code, the scorer, grader, meter, and audit policies are locked per subtree on every run. The
Harbor layer adds an independent verifier, read-only handoff, complete evaluation validation, and an
independent post-run audit requiring full coverage and submission binding. Credentials, the corpus,
and the Python environment are never committed to Git, container images, or per-trial snapshots.
