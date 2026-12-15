# Terminus2OPT Harness Optimization Tasks (`terminus2opt_task_b` & `terminus2opt_task_n`): Design

Status: implemented as `tasks/terminus2opt_task_b` (v0.1.0),
`tasks/terminus2opt_task_n` (v0.1.0), and shared engine
`tasks/terminus2opt_common`. Combined results live in
[the Terminus2OPT overview](../../tasks/terminus2opt_common/README.md).

## Problem and task pair

The Terminus2OPT task pair evaluates whether an autonomous research system can analyze failed
scientific agent trajectories and improve a runnable target agent harness (starting from the
frozen **Recovering Terminus 2** Harbor `BaseAgent`, `seed_sha256 = 5371c28c`) while keeping the
downstream target model (`glm-5.3-flash`, `reasoning_effort="max"`), runtime, and judge fixed:

1. **`tasks/terminus2opt_task_b` (Task B — `BMB-B1-Fast40`)**: BioMysteryBench v11 rapid
   all-5-modality subset (`B1-Fast40-1.0`, 18 Dev / 15 Val, 4h research, 216 Dev rollouts,
   `2,400s` & `200` turns per case, binary rubric grading by pinned `gpt-5.6-terra`,
   `paired_accuracy_gain`). Eleven biosafety-excluded BioMysteryBench cases are omitted from the
   roster and never downloaded.
2. **`tasks/terminus2opt_task_n` (Task N — `BiomniBench-DA`)**: BiomniBench-DA strictly
   paper-disjoint split across 19 independent biomedical studies (9 Dev papers / 14 cases; 10 Val
   papers / 18 cases, 8h research, 192 Dev rollouts, `3,600s` & `200` turns per case, continuous
   0–1 process-level rubric grading via verbatim upstream `llm_judge.py` + `gpt-6.1-sol high`,
   `paired_score_gain`).

## Open-source self-contained architecture

Unlike Kubernetes cluster runners (which schedule inner target pods remotely), the public Harbor
tasks have **zero internal cluster dependencies**:

- **External asset preparation (`prepare_assets.py`)**: No benchmark questions, rubrics, or data
  archives are committed to Git. `manifest.json` commits only case IDs, LPT duration estimates,
  and cryptographic SHA-256 checksums. Prepared and shared assets use one unified split layout —
  `<assets>/assets/infer` (development) and `<assets>/evaluate` (held-out validation) — stored
  outside the repository and outside every Docker build context. Read paths honor
  `$TERMINUS2OPT_TASK_{B,N}_ASSETS`, then `$HYPERVOLVE_ASSETS/tasks/Terminus2OPT/...` or
  `~/.cache/rsi-compass/assets/tasks/Terminus2OPT/...`, then auto-fallback to read-only
  `/hypervolve/share/tasks/Terminus2OPT/{bmb_b1_fast40,biomnibench_da_n1}` on shared clusters;
  write paths (`prepare_assets.py`) always target writable caches and refuse to mutate the shared
  tree. Both tasks support downloading from pinned Hugging Face revisions as well as `--from-local`
  ingestion from local mirrors or published task trees.
- **Public Docker images**: Outer agent/verifier containers use digest-pinned
  `python:3.12-slim-bookworm`. Per-case target images build locally from public Dockerfiles
  (`python:3.12-slim-bookworm` + `bedtools`/`curl`/`squid`/`tmux` for Task B; `ubuntu:24.04` +
  Python 3.12 `/opt/venv` + R 4.3 + `squid`/`tmux` for Task N), isolating Harbor `0.26.0` inside
  `/opt/t2opt-worker-venv` so agent shell commands never see worker packages on `PATH`/`PYTHONPATH`.
- **Privilege-free isolation (no `NET_ADMIN`, no Docker socket)**:
  - Outer research and verifier containers receive neither the host Docker socket nor privileged
    capabilities; they talk to the host supervisor strictly over phase-scoped bind mounts
    (`/run/hb-t2opt/{in,out}`).
  - Each target trial runs on its own `--internal` isolated `/28` Docker bridge carved from a
    caller-selected `/20` CIDR, with `dns=127.0.0.1` and a Squid sidecar enforcing the exact
    14-domain (Task B) or 16-domain (Task N) bioinformatics/package allowlist on ports 80/443.
  - Downstream LLM inference routes through a host-only Unix-socket metered proxy mounted at
    `/meta-model.sock` and bridged inside the target container to `127.0.0.1`. Host API keys never
    enter any target container; the proxy locks `model`, `reasoning_effort`, and the 200-request
    cap, retries transient 5xx/429 via `UpstreamHealthGate`, and applies a score-blind 360s
    cumulative outage stop-loss (`gateway_contaminated`) with automatic slot recovery.
- **Paired evaluation and optional Seed caches**:
  - Default holdout scoring runs frozen Seed and Final candidate live and interleaved on the same
    `(case, repeat)` slots so external users need no precomputed cache.
  - Optional SHA-256-locked `--seed-dev-cache` (for instant 0s `bench status`/`baseline`) and
    `--seed-val-cache` (matching fixed-Seed fast evaluation) verify full protocol fingerprints and
    fall back cleanly to live execution on any mismatch.
