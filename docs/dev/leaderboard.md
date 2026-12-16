# RSI-Compass Leaderboard Development and Usage Guide

See the [Design Document](../design/leaderboard.md) for design boundaries and trade-offs.

## 1. Module Layout

| Path                                   | Responsibility                                                                                                                                                                                                        |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `leaderboard/registry.json`            | Pre-registered topology of the five task families, task versions (plus optional `compatible_versions` for audited historical records), native scales, baseline anchors, audit policies, and reproduction entry points |
| `leaderboard/entries/research/*.json`  | Tier 0 frozen research system R₀ score entries (split per system to minimize multi-author PR conflicts)                                                                                                               |
| `leaderboard/entries/evolution/*.json` | Tier 1 (SI) and Tier 2 (RSI) evolution experiment entries (split per `base_system__method`)                                                                                                                           |
| `leaderboard/schema.py`                | Pydantic data contracts, finite-number checks, failure/audit gates, and version validation                                                                                                                            |
| `leaderboard/aggregate.py`             | Loading and cross-validation, coverage statistics, within-family ranking, SI Δ, and RSI `Δ_RSI` / monotonicity                                                                                                        |
| `leaderboard/ingest.py`                | Importing records from local `jobs/<benchmark>/<job>/<trial>` or archived `jobs/campaigns/<name>/summary.json`                                                                                                        |
| `leaderboard/render.py`                | Generating `leaderboard/README.md`, Overleaf LaTeX table snippets, and `leaderboard/site/data.{json,js}`                                                                                                              |
| `leaderboard/cli.py`                   | Unified CLI entry point: `validate`, `render`, `ingest`, `serve`                                                                                                                                                      |
| `leaderboard/site/`                    | Zero-build pure static interactive website (supports GitHub Pages and local preview)                                                                                                                                  |
| `tests/test_leaderboard.py`            | CPU unit tests and render-sync checks                                                                                                                                                                                 |

## 2. Common Commands

All commands can be run from the repository root (or any other directory) without setting `PYTHONPATH`:

```bash
# 1. Validate the registry, all entries, and aggregation gates
uv run python leaderboard/cli.py validate

# 2. Regenerate the Markdown leaderboard and static site data
uv run python leaderboard/cli.py render

# 3. Read-only check that generated files match entries/ (suitable for CI)
uv run python leaderboard/cli.py render --check

# 4. Export Overleaf-aligned LaTeX table snippets (print to stdout or write to a directory)
uv run python leaderboard/cli.py render --format latex
uv run python leaderboard/cli.py render --format latex --latex-dir .runs/leaderboard-latex

# 5. Start a local static server to preview the interactive website (default: 127.0.0.1:8000)
uv run python leaderboard/cli.py serve --port 8000
```

### Ingesting New Results from Harbor Trials / Campaigns

```bash
# Ingest a single Harbor trial into a research system entry (reads verifier/ and audits/ automatically)
uv run python leaderboard/cli.py ingest trial \
  --trial jobs/gsm8k/<job>/<trial> \
  --task-id post_training_task_b \
  --system-id claude-code__glm-5.3-flash \
  --write

# Ingest R0 and Skills Evolve Near-Transfer (MATH-500) from an archived Posttrain campaign summary
uv run python leaderboard/cli.py ingest campaign \
  --campaign jobs/campaigns/<campaign_name> \
  --system-id claude-code__glm-5.3-flash \
  --method-id skills-evolve \
  --write
```

Omitting `--write` prints a preview of the JSON to be written without modifying repository files. After ingesting, run `leaderboard/cli.py render` to sync `leaderboard/README.md` and `leaderboard/site/data.{json,js}`.

## 3. Seed Data Provenance

The initial release includes six research systems (Opus 5.5, GLM 5.3 Flash, DeepSeek V4.1 Flash 1017, Kimi K3.1 Pro, Gemini 4 Neon, and GPT-6.2 Sol) plus evolution method entries, sourced primarily from `tab/main_results.tex` and `tab/r_evolution_results.tex` in the paper:

- For ProteinGym 0.3.0 GLM / DeepSeek / Kimi entries, the six-decimal measured values recorded in the repository's [ProteinGym README](../../tasks/proteingym_common/README.md#experimental-results) take precedence (e.g., GLM Task N initial `0.375721` → `37.57`, evolved `0.436828` → `43.68`), with notes documenting differences against rounded draft-table values (`37.60` / `43.60`);
- Remaining records imported from draft paper tables that are not yet bound to an audited `jobs/` directory in the current workspace are marked `verification_level = "paper_preliminary"` and can be upgraded to `verified_artifact` via `ingest` once formal run artifacts are archived.

## 4. Deploying GitHub Pages

`leaderboard/site/` is a pure static directory (`index.html`, `styles.css`, `app.js`, `data.json`, `data.js`, `.nojekyll`) requiring no Node build step:

- **Direct local preview**: Run `uv run python leaderboard/cli.py serve --port 8000`, or open `leaderboard/site/index.html` directly in a browser (the embedded `data.js` fallback supports `file://` access).
- **Automatic deployment to GitHub Pages**: The repository provides [deploy-leaderboard.yml](../../.github/workflows/deploy-leaderboard.yml), which runs `validate`, `render --check`, and `tests/test_leaderboard.py` on pushes to `main` touching `leaderboard/**` or `tasks/*/task.toml` (or via manual `workflow_dispatch`), and publishes `leaderboard/site/` once checks pass.
- **Initial setup steps**:
  1. Merge these changes into `main`;
  2. In the GitHub repository, open **Settings → Pages → Build and deployment → Source** and select **GitHub Actions**;
  3. Trigger the `Deploy leaderboard` workflow once; once complete, the site is live at `https://hypervolve-ai.github.io/rsi-compass/` and can be linked under **About → Website** in the repository header;
  4. To bind a custom domain later (e.g., `leaderboard.hypervolve.ai`), configure the domain under **Settings → Pages → Custom domain** along with the DNS `CNAME`;
  5. Note: Enabling GitHub Pages on a private repository requires the organization to be on a GitHub Team or Enterprise plan; otherwise it takes effect once the repository is made Public.

## 5. Test Plan and Verification Scope

- `uv run pytest -q tests/test_leaderboard.py`: covers schema rejection of invalid values, version drift, disallowed aggregation-eligible flags, and missing RSI branch scores; within-family ranking and coverage statistics; automatic SI/RSI calculations; `ingest` classification of complete evaluations, failed audits, and invalid submissions; Markdown/LaTeX/Site render consistency; and invoking `leaderboard/cli.py --help` from outside the repository without `PYTHONPATH`.
- `uv run python leaderboard/cli.py validate` and `uv run python leaderboard/cli.py render --check`.
- `uv run pre-commit run --files ...` checking formatting, JSON validity, and Ruff compliance across all added files.
- Regression confirmation that `tests/test_standalone_task_runtime.py` and `tests/test_repository_contracts.py` continue to pass, verifying that `leaderboard/` introduces no reverse coupling.
