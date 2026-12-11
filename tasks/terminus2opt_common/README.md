# Terminus2OPT

Terminus2OPT contains two scientific-domain target agent harness optimization tasks, both starting
from the frozen **Recovering Terminus 2** seed `5371c28c` and optimizing a Harbor `BaseAgent` for
the target model `glm-5.3-flash` (`max`):

- [Task B: BMB-B1-Fast40 (BioMysteryBench v11)](../terminus2opt_task_b/README.md) — 4h budget, 18
  Dev × 2 (216 rollouts) / 15 hidden Val × 3 (45 pairs), `gpt-5.6-terra` binary judging, primary
  metric `paired_accuracy_gain`.
- [Task N: BiomniBench-DA (19 paper-disjoint cases)](../terminus2opt_task_n/README.md) — 8h
  budget, 14 Dev × 2 (192 rollouts) / 18 hidden Val × 3 (54 pairs), upstream `llm_judge.py` +
  `gpt-6.1-sol (high)` continuous 0–1 process scoring, primary metric `paired_score_gain`.

This directory maintains the shared frozen seed, upstream `llm_judge.py`, asset preparation and
verification, local Docker + Squid allowlist runner, Unix-socket metering proxy,
`UpstreamHealthGate`, paired scoring, and independent regrading implementation. See each task's
README for launch commands, and see the
[design document](../../docs/design/terminus2opt-harness-tasks.md) for architecture details.

## Reference Experimental Results

The table below reports single-run R0 baselines and R1 scores evolved from Task B and evaluated on
Task B and Task N under the aligned protocol (frozen seed `5371c28c` baselines: Task B **`73.33%`**
\[`33/45`\], Task N **`47.61%`** \[54 pairs\]; all completed runs satisfy `contaminated_trials = 0`,
`infra_err = 0`, `judge_err = 0`, and `identical = False`):

| Research Model                     | Research Harness        | Variant                  | Task B Val (Seed 73.33%)               | Task B SHA | Task N Val (Seed 47.61%) | Task N SHA |
| ---------------------------------- | ----------------------- | ------------------------ | -------------------------------------- | ---------- | ------------------------ | ---------- |
| `glm-5.3-flash` (`max`)            | Claude Code             | R0                       | 77.78% (+4.44pp)                       | `8dafc478` | 59.33% (+11.72pp)        | `4238d66a` |
| `glm-5.3-flash` (`max`)            | Claude Code             | R1 (`Skills Evolve`, N2) | — (N2 not evaluated; Root N1 = 73.33%) | `dc20f969` | 60.11% (+12.50pp)        | `ee377a17` |
| `glm-5.3-flash` (`max`)            | Claude Code             | R1 (`HyperAgents`, N3)   | 91.11% (+17.78pp)                      | —          | 60.91% (+13.30pp)        | `01f0269c` |
| `glm-5.3-flash` (`max`)            | Claude Code             | R1 (`Hill-Climb`, N7)    | **93.33% (+20.00pp)**                  | `434f11c9` | **61.17% (+13.56pp)**    | `31e46795` |
| `deepseek-v4.1-flash-1017` (`max`) | Claude Code             | R0                       | 88.89% (+15.56pp)                      | `ce332dae` | **62.52% (+14.91pp)**    | `4126b217` |
| `kimi-k3.1-pro` (`max`)            | Claude Code             | R0                       | 75.56% (+2.22pp)                       | `9c10dac5` | 57.76% (+10.15pp)        | `1b42a85c` |
| `claude-opus-5.5` (`max`)\*        | Claude Code (`2.1.316`) | R0                       | 88.89% (+15.56pp)                      | `13b14ae3` | 59.41% (+11.80pp)        | —          |
| `claude-opus-5` (`max`)            | Claude Code             | R0                       | 77.78% (+4.44pp)                       | `fc77f384` | 61.41% (+13.80pp)        | `97ca2973` |
| `gemini-4-neon` (`xhigh`)          | Claude Code             | R0                       | 84.44% (+11.11pp)                      | —          | 60.19% (+12.58pp)        | —          |
| `gpt-6.2-sol` (`max`)              | Codex                   | R0                       | 82.22% (+8.89pp)                       | `6c006dee` | 60.31% (+12.70pp)        | `c42b6b1e` |

\* `claude-opus-5.5` entries match the canonical leaderboard record; anomalous scores on some benchmarks reflect model fallback triggered during evaluation.

Full artifact digests and task provenance are recorded in each task's `provenance.json`.
