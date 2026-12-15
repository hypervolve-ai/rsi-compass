(() => {
  "use strict";

  // Brand-aligned palette matching Hypervolve Research (#1259bf blue, #0e6f5c teal, #1d1d1f ink)
  const SYSTEM_COLORS = {
    "claude-code__gemini-4-neon": "#c2410c",
    "codex__gpt-6.2-sol": "#1259bf",
    "claude-code__deepseek-v4.1-flash-1017": "#0e6f5c",
    "claude-code__kimi-k3.1-pro": "#4f46e5",
    "claude-code__glm-5.3-flash": "#9a6a12",
    "claude-code__opus-5.5": "#626267",
  };
  const FALLBACK_PALETTE = ["#1259bf", "#0e6f5c", "#4f46e5", "#9a6a12", "#1d1d1f", "#626267"];

  const state = {
    data: null,
    activeTab: "tier0",
    tier0View: "table",
    tier1View: "table",
    targetFilter: "All",
    tierFilter: "All",
    highlightSystem: "All",
    baseSystemFilter: "claude-code__glm-5.3-flash",
    siRegimeFilter: "both",
  };

  function esc(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function shortSysName(name) {
    return name.replace("DeepSeek V4.1 Flash 1017", "DeepSeek V4.1");
  }

  function shortTaskLabel(task) {
    return task.short_name;
  }

  function systemColor(systemId, idx = 0) {
    return SYSTEM_COLORS[systemId] || FALLBACK_PALETTE[idx % FALLBACK_PALETTE.length];
  }

  function verificationBadge(level, evalStatus, auditStatus) {
    if (evalStatus === "pending" || !level) {
      return '<span class="badge">Pending</span>';
    }
    if (evalStatus === "invalid_submission") {
      return '<span class="badge badge-flagged">Invalid Submission</span>';
    }
    if (evalStatus === "incomplete" || evalStatus === "infrastructure_error") {
      return `<span class="badge badge-flagged">${esc(evalStatus)}</span>`;
    }
    if (auditStatus === "flagged") {
      return '<span class="badge badge-flagged">Audit Flagged</span>';
    }
    if (level === "verified_artifact") {
      return '<span class="badge badge-verified">Verified</span>';
    }
    if (level === "repo_reported") {
      return '<span class="badge">Repo Reported</span>';
    }
    return '<span class="badge">Paper Preliminary</span>';
  }

  function deltaBadge(delta, formatted) {
    if (delta === null || delta === undefined || formatted === "—") {
      return "";
    }
    const cls = delta > 0 ? "delta-pos" : delta < 0 ? "delta-neg" : "delta-zero";
    return `<span class="delta-inline ${cls}">${esc(formatted)}</span>`;
  }

  function isRerunInProgress(cell) {
    return Boolean(cell?.notes && /re-run in progress/i.test(cell.notes));
  }

  function compactScore(cell) {
    return cell?.formatted_mean ?? cell?.formatted ?? "—";
  }

  function scoreTooltip(cell, task) {
    if (!cell || cell.std === null || cell.std === undefined) return "";
    const runs = cell.n_runs ?? task.default_runs;
    return `${cell.formatted} (n=${runs})`;
  }

  function taskSplitTag(tier) {
    const label = tier === "base" ? "Base" : tier === "near" ? "Near" : tier;
    const cls = tier === "near" ? " is-near" : "";
    return `<span class="tier-tag${cls}">${esc(label)}</span>`;
  }

  function buildSystemFootnotes(systems) {
    const marks = ["*", "†", "‡"];
    const markById = {};
    const list = [];
    systems.forEach((sys) => {
      if (!sys.footnote) return;
      const mark = marks[list.length] || `[${list.length + 1}]`;
      markById[sys.system_id] = mark;
      list.push({ mark, sys });
    });
    return { markById, list };
  }

  function renderSegments(containerId, options, active, onSelect) {
    const el = document.getElementById(containerId);
    el.innerHTML = options
      .map(
        (opt) =>
          `<button type="button" class="seg-btn ${opt.value === active ? "is-active" : ""}" data-val="${esc(opt.value)}">${esc(opt.label)}</button>`
      )
      .join("");
    el.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => onSelect(btn.dataset.val));
    });
  }

  function bindCopyButtons(root) {
    root.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(btn.dataset.copy);
          const prev = btn.textContent;
          btn.textContent = "Copied";
          setTimeout(() => {
            btn.textContent = prev;
          }, 1400);
        } catch {
          btn.textContent = "Copy manually";
        }
      });
    });
  }

  function formatRawScore(cell, task) {
    if (cell.raw_score === null || cell.raw_score === undefined) return "—";
    const factor = task.display_scale_factor ?? 1;
    if (Math.abs(factor - 50) < 1e-9) {
      return `${cell.raw_score} (0–2 scale, ×50)`;
    }
    if (Math.abs(factor - 100 / 1.1) < 1e-6) {
      return `${cell.raw_score} (0–1.1 scale, ÷1.1 × 100)`;
    }
    if (Math.abs(factor - 1) > 1e-9) {
      return `${cell.raw_score} (×${factor})`;
    }
    return String(cell.raw_score);
  }

  function openDrawer({ kicker, title, task, cell, extraRows = [] }) {
    document.getElementById("drawer-kicker").textContent = kicker;
    document.getElementById("drawer-title").textContent = title;

    const badges = [
      verificationBadge(cell.verification_level, cell.evaluation_status, cell.audit_status),
      `<span class="badge">v${esc(cell.task_version || task.task_version)}</span>`,
      cell.eligible_for_aggregation
        ? '<span class="badge badge-verified">Eligible</span>'
        : '<span class="badge">Not Aggregated</span>',
      ...(isRerunInProgress(cell)
        ? ['<span class="badge badge-updating">Re-run in progress</span>']
        : []),
    ].join(" ");

    const rows = [
      ["Task", task.display_name],
      ["Task Rank", cell.rank ? `#${cell.rank}` : "—"],
      ["Metric", task.metric_label],
      ...(cell.std !== null && cell.std !== undefined
        ? [["Std Dev", `± ${Number(cell.std).toFixed(task.decimals)}${task.suffix}`]]
        : []),
      ["Runs (n)", String(cell.n_runs ?? task.default_runs)],
      ["Raw Score", formatRawScore(cell, task)],
      ["Evaluation", cell.evaluation_status],
      [
        "Audit Policy",
        `${task.audit_policy}${task.audit_protocol ? ` (${task.audit_protocol})` : ""}`,
      ],
      [
        "Audit Status",
        cell.audit_status +
          (cell.audit_flags?.length ? ` · flags: ${cell.audit_flags.join(", ")}` : ""),
      ],
      ["Budget", cell.budget_note || task.budget_summary],
      [
        "Est. Cost",
        cell.cost_usd !== null && cell.cost_usd !== undefined ? `$${cell.cost_usd.toFixed(2)}` : "—",
      ],
      [
        "GPU Hours",
        cell.gpu_hours !== null && cell.gpu_hours !== undefined ? `${cell.gpu_hours} h` : "—",
      ],
      [
        "Submission",
        cell.submission_sha256 ? { code: `${cell.submission_sha256.slice(0, 16)}…` } : "—",
      ],
      ["Source", cell.source_ref ? { code: cell.source_ref } : "—"],
      ...extraRows,
    ];

    const notesHtml = cell.notes
      ? `<div class="drawer-note"><strong>Notes:</strong> ${esc(cell.notes)}</div>`
      : "";
    const cmdHtml = task.run_command
      ? `<div style="margin-top:16px"><div class="spec-label">Reproduce</div><div class="cmd-box"><span>${esc(task.run_command)}</span><button class="copy-btn" type="button" data-copy="${esc(task.run_command)}">Copy</button></div></div>`
      : "";

    const body = document.getElementById("drawer-body");
    body.innerHTML = `
      <div class="drawer-score-hero">
        <div class="drawer-score-value">${esc(cell.formatted)}</div>
        <div style="margin-top:10px; display:flex; gap:6px; flex-wrap:wrap;">${badges}</div>
      </div>
      <dl class="kv-list">
        ${rows
          .map(([k, v]) => {
            // Render code cells from an explicit structured marker so untrusted
            // strings starting with "<code>" cannot bypass HTML escaping.
            const rendered =
              v && typeof v === "object" && "code" in v ? `<code>${esc(v.code)}</code>` : esc(v);
            return `<dt>${esc(k)}</dt><dd>${rendered}</dd>`;
          })
          .join("")}
      </dl>
      ${notesHtml}
      ${cmdHtml}
    `;
    bindCopyButtons(body);
    document.getElementById("drawer-backdrop").hidden = false;
  }

  function closeDrawer() {
    document.getElementById("drawer-backdrop").hidden = true;
  }

  function openModal(kicker, title, html) {
    document.getElementById("modal-kicker").textContent = kicker;
    document.getElementById("modal-title").textContent = title;
    const body = document.getElementById("modal-body");
    body.innerHTML = html;
    bindCopyButtons(body);
    document.getElementById("modal-backdrop").hidden = false;
  }

  function closeModal() {
    document.getElementById("modal-backdrop").hidden = true;
  }

  function setupModals() {
    const bibtex = `@misc{rsicompass2026,
  title  = {RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement},
  author = {Lucian Gu and Hugo Liu and Phoenix Yang and Qianjun Pan and Harold Liu and Daniel Zhao and Tong Li and Bob Ye and Cyrus Lin and Gilfoyle Xu and Yan Qiao and Orleans Ou and Kai Chen},
  year   = {2026},
  eprint = {2612.18769},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url    = {https://arxiv.org/abs/2612.18769}
}`;

    const submitCmd = `# 1. Ingest a completed Harbor trial (verifier/ + audits/)
uv run python leaderboard/cli.py ingest trial \\
  --trial jobs/gsm8k/<job>/<trial> \\
  --task-id post_training_task_b \\
  --system-id <harness>__<model> \\
  --write

# 2. Validate schema & audit gates, then re-render
uv run python leaderboard/cli.py validate
uv run python leaderboard/cli.py render
uv run python leaderboard/cli.py render --check`;

    document.getElementById("btn-cite-modal").addEventListener("click", () => {
      openModal(
        "Citation",
        "Cite RSI-Compass",
        `<p>If you use RSI-Compass or its 3-Tier RSI Evaluation Framework in your research, please cite:</p>
         <div class="code-block"><span>${esc(bibtex)}</span><button class="copy-btn" type="button" data-copy="${esc(bibtex)}">Copy</button></div>`
      );
    });

    document.getElementById("btn-submit-modal").addEventListener("click", () => {
      openModal(
        "Open-Source Submission",
        "Submit Results via Pull Request",
        `<p>All leaderboard rows live as schema-validated JSON under <code>leaderboard/entries/</code>. Partial submissions covering any subset of tasks are welcome.</p>
         <div class="code-block"><span>${esc(submitCmd)}</span><button class="copy-btn" type="button" data-copy="${esc(submitCmd)}">Copy</button></div>
         <p style="margin-top:12px">Gate-audited tasks require a passing post-run audit report before entering official task comparisons.</p>`
      );
    });

    document.getElementById("modal-close").addEventListener("click", closeModal);
    document.getElementById("modal-backdrop").addEventListener("click", (evt) => {
      if (evt.target.id === "modal-backdrop") closeModal();
    });
  }

  function renderIntro() {
    const { benchmark_name, scoring_policy_note, stats, research_systems, evolution_entries, tasks, families } =
      state.data;
    document.getElementById("benchmark-title").textContent = benchmark_name;
    document.getElementById("policy-note").textContent = scoring_policy_note;

    document.getElementById("meta-strip").innerHTML = [
      [stats.family_count, "Families"],
      [stats.task_count, "Tasks"],
      [stats.research_system_count, "R₀ Systems"],
      [stats.evolution_method_count, "Evo Methods"],
    ]
      .map(
        ([val, lbl]) =>
          `<div class="meta-stat"><span class="meta-stat-val">${esc(val)}</span><span class="meta-stat-lbl">${esc(lbl)}</span></div>`
      )
      .join("");

    // Compact one-line empirical takeaway computed directly from data.json
    const famMap = Object.fromEntries(families.map((f) => [f.id, f]));
    const taskMap = Object.fromEntries(tasks.map((t) => [t.id, t]));
    const topByFirst = [...research_systems].sort((a, b) => b.first_places - a.first_places)[0];

    let bestNear = null;
    let bestIn = null;
    evolution_entries.forEach((evo) => {
      Object.entries(evo.near_transfer_si).forEach(([tid, cell]) => {
        if (cell.delta !== null && (!bestNear || cell.delta > bestNear.cell.delta)) {
          bestNear = { evo, task: taskMap[tid], cell };
        }
      });
      Object.entries(evo.in_task_si).forEach(([tid, cell]) => {
        if (cell.delta !== null && (!bestIn || cell.delta > bestIn.cell.delta)) {
          bestIn = { evo, task: taskMap[tid], cell };
        }
      });
    });

    const { markById } = buildSystemFootnotes(research_systems);
    const otherWinners = new Set();
    tasks.forEach((t) => {
      research_systems.forEach((s) => {
        if (s.results[t.id].is_best && (!topByFirst || s.system_id !== topByFirst.system_id)) {
          otherWinners.add(`${shortSysName(s.display_name)}${markById[s.system_id] || ""}`);
        }
      });
    });

    const cols = [];
    if (topByFirst) {
      const others = [...otherWinners].join(", ");
      cols.push({
        label: "Tier 0 · Research",
        text: `${topByFirst.display_name} leads ${topByFirst.first_places}/${tasks.length} tasks${others ? `; ${others} lead the rest.` : "."}`,
      });
    }
    if (bestNear) {
      cols.push({
        label: "Tier 1 · Self-Improvement",
        text: `Up to ${bestNear.cell.delta_formatted} near-transfer (${shortTaskLabel(bestNear.task, famMap)})${bestIn ? ` and ${bestIn.cell.delta_formatted} in-task (${shortTaskLabel(bestIn.task, famMap)}).` : "."}`,
      });
    }
    const completedRsiCount = evolution_entries.reduce(
      (acc, evo) =>
        acc +
        Object.values(evo.rsi || {}).filter((b) => b.status === "completed").length,
      0
    );
    cols.push({
      label: "Tier 2 · Recursive SI",
      text:
        completedRsiCount > 0
          ? `${completedRsiCount} completed two-branch DiD evaluation${completedRsiCount === 1 ? "" : "s"} on held-out tasks.`
          : "Two-branch DiD protocol locked; open for verified RSI submissions.",
    });
    document.getElementById("takeaway-line").innerHTML = cols
      .map(
        (c) =>
          `<div class="takeaway-col"><span class="takeaway-label">${esc(c.label)}</span><span class="takeaway-text">${esc(c.text)}</span></div>`
      )
      .join("");
  }

  function filteredFamiliesAndTasks() {
    const { families, tasks } = state.data;
    const famMap = Object.fromEntries(families.map((f) => [f.id, f]));
    const matchedTasks = tasks.filter((t) => {
      const fam = famMap[t.family_id];
      if (state.targetFilter !== "All" && fam.target_class !== state.targetFilter) return false;
      return true;
    });
    const activeFamIds = new Set(matchedTasks.map((t) => t.family_id));
    return {
      families: families.filter((f) => activeFamIds.has(f.id)),
      tasks: matchedTasks,
    };
  }

  function renderTier0FamilyLeaders(families, tasks) {
    const { research_systems: systems, family_summaries: famSummaries } = state.data;
    const el = document.getElementById("tier0-family-leaders");
    const noteEl = document.getElementById("family-leaders-note");

    if (!tasks.length) {
      noteEl.textContent = "No tasks match the active filters";
      el.innerHTML =
        '<div style="padding:12px 4px;color:#626267;font-size:0.86rem">No task families match the active filters.</div>';
      return;
    }

    noteEl.textContent = `Best eligible native-scale result across ${families.length} shown famil${families.length === 1 ? "y" : "ies"} (${tasks.length} task${tasks.length === 1 ? "" : "s"}) · No cross-family composite rank`;

    const shownTaskIds = new Set(tasks.map((t) => t.id));
    const famSummaryMap = Object.fromEntries(famSummaries.map((f) => [f.id, f]));
    const sysMap = Object.fromEntries(systems.map((s) => [s.system_id, s]));
    const taskMap = Object.fromEntries(state.data.tasks.map((t) => [t.id, t]));
    const { markById } = buildSystemFootnotes(systems);

    el.innerHTML = families
      .map((fam) => {
        const summary = famSummaryMap[fam.id];
        const visibleTasks = (summary?.tasks || []).filter((t) => shownTaskIds.has(t.id));
        const rowsHtml = visibleTasks
          .map((task) => {
            const leaders = (task.rankings || []).filter((r) => r.rank === 1);
            const leaderHtml = leaders.length
              ? `
                <div class="fl-leader-wrap">
                  <div class="fl-leader-names">
                    ${leaders
                      .map((item) => {
                        const mark = markById[item.system_id];
                        const fnSup = mark
                          ? `<sup class="sys-fn-mark" title="${esc(sysMap[item.system_id].footnote)}">${esc(mark)}</sup>`
                          : "";
                        return `<button type="button" class="fl-leader-btn" data-sys="${esc(item.system_id)}" data-task="${esc(task.id)}">${esc(shortSysName(item.display_name))}${fnSup}</button>`;
                      })
                      .join('<span class="fl-tie-sep">/</span>')}
                  </div>
                  <span class="fl-score"${
                    leaders[0].std !== null && leaders[0].std !== undefined
                      ? ` title="${esc(scoreTooltip(leaders[0], task))}"`
                      : ""
                  }>${esc(compactScore(leaders[0]))}</span>
                </div>`
              : '<span class="score-pending">—</span>';

            return `
              <div class="fl-row">
                <div class="fl-task">
                  <span class="fl-task-name">${esc(task.display_name)}</span>
                </div>
                ${leaderHtml}
              </div>`;
          })
          .join("");

        return `
          <article class="family-leader-card">
            <div class="fl-head">
              <span class="fl-eyebrow">${esc(fam.target_class)} · ${esc(fam.domain_short)}</span>
              <h4 class="fl-title">${esc(fam.name)}</h4>
            </div>
            <div class="fl-list">${rowsHtml}</div>
          </article>`;
      })
      .join("");

    el.querySelectorAll(".fl-leader-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sys = sysMap[btn.dataset.sys];
        const task = taskMap[btn.dataset.task];
        openDrawer({
          kicker: `Tier 0 Research · ${sys.harness}`,
          title: `${sys.display_name} on ${task.display_name}`,
          task,
          cell: sys.results[task.id],
          extraRows: sys.footnote ? [["System Note", sys.footnote]] : [],
        });
      });
    });
  }

  function renderTier0Table(families, tasks) {
    const { research_systems: systems } = state.data;
    const orderedSystems = systems;
    const { markById, list: footnoteList } = buildSystemFootnotes(orderedSystems);

    const fnEl = document.getElementById("tier0-footnotes");
    if (fnEl) {
      if (footnoteList.length) {
        fnEl.hidden = false;
        fnEl.innerHTML = footnoteList
          .map(
            ({ mark, sys }) =>
              `<p><span class="fn-mark">${esc(mark)}</span><strong>${esc(shortSysName(sys.display_name))}</strong>: ${esc(sys.footnote)}</p>`
          )
          .join("");
      } else {
        fnEl.hidden = true;
        fnEl.innerHTML = "";
      }
    }

    const tasksByFamily = {};
    tasks.forEach((t) => {
      (tasksByFamily[t.family_id] ||= []).push(t);
    });

    const matrixEl = document.getElementById("tier0-matrix");
    if (!tasks.length) {
      matrixEl.innerHTML =
        '<div style="padding:24px 12px;color:#626267;font-size:0.86rem">No tasks match the active filters.</div>';
      return;
    }

    const bodyRows = [];
    families.forEach((fam) => {
      bodyRows.push(
        `<tr class="family-row"><td colspan="${orderedSystems.length + 1}">${esc(fam.name)}<span class="family-meta">${esc(fam.target_class)} · ${esc(fam.domain)}</span></td></tr>`
      );
      (tasksByFamily[fam.id] || []).forEach((task) => {
        const vals = orderedSystems
          .map((s) => s.results[task.id].score)
          .filter((v) => v !== null);
        const barMax =
          task.scale_max <= 2.0
            ? Math.min(task.scale_max, Math.max(1.0, Math.max(...vals, 0.5)))
            : task.scale_max;

        const cells = orderedSystems
          .map((sys) => {
            const cell = sys.results[task.id];
            if (cell.score === null) {
              return `<td class="num"><button type="button" class="cell-btn" data-sys="${esc(sys.system_id)}" data-task="${esc(task.id)}"><span class="score-pending">—</span></button></td>`;
            }
            const pct = Math.max(4, Math.min(100, (cell.score / barMax) * 100));
            const bestCls = cell.is_best ? " is-best" : "";
            const fnMark = markById[sys.system_id]
              ? `<sup class="sys-fn-mark" title="${esc(sys.footnote)}">${esc(markById[sys.system_id])}</sup>`
              : "";
            const updatingHtml = isRerunInProgress(cell)
              ? '<span class="cell-updating" title="Re-run in progress">Updating</span>'
              : "";
            const cellTip = scoreTooltip(cell, task);
            return `
              <td class="num">
                <button type="button" class="cell-btn" data-sys="${esc(sys.system_id)}" data-task="${esc(task.id)}"${
                  cellTip ? ` title="${esc(cellTip)}"` : ""
                }>
                  <span class="score-val${bestCls}">${esc(compactScore(cell))}${fnMark}</span>
                  <span class="micro-bar-track"><span class="micro-bar-fill${bestCls}" style="width:${pct.toFixed(1)}%"></span></span>
                  ${updatingHtml}
                </button>
              </td>`;
          })
          .join("");

        bodyRows.push(`
          <tr>
            <td>
              <div class="task-name">${esc(task.display_name)}</div>
              <div class="task-metric">${esc(task.metric_label)}</div>
            </td>
            ${cells}
          </tr>`);
      });
    });

    const summaryWins = orderedSystems.map((sys) =>
      tasks.reduce((acc, task) => acc + (sys.results[task.id].is_best ? 1 : 0), 0)
    );

    matrixEl.innerHTML = `
      <table class="tier0-table">
        <thead>
          <tr>
            <th class="task-col">Task</th>
            ${orderedSystems
              .map(
                (s) => `
                <th class="num sys-col">
                  <span class="th-sys-name">${esc(shortSysName(s.display_name))}${
                    markById[s.system_id]
                      ? `<sup class="sys-fn-mark" title="${esc(s.footnote)}">${esc(markById[s.system_id])}</sup>`
                      : ""
                  }</span>
                  <span class="th-sys-meta">${esc(s.harness)}</span>
                </th>`
              )
              .join("")}
          </tr>
        </thead>
        <tbody>${bodyRows.join("")}</tbody>
        <tfoot>
          <tr>
            <td>
              <span class="summary-label">Tasks Ranked #1</span>
              <span class="summary-sub">Best eligible score (ties counted)</span>
            </td>
            ${summaryWins.map((n) => `<td class="num"><span class="summary-val">${n}</span></td>`).join("")}
          </tr>
        </tfoot>
      </table>
    `;

    const sysMap = Object.fromEntries(systems.map((s) => [s.system_id, s]));
    const taskMap = Object.fromEntries(state.data.tasks.map((t) => [t.id, t]));
    matrixEl.querySelectorAll(".cell-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sys = sysMap[btn.dataset.sys];
        const task = taskMap[btn.dataset.task];
        openDrawer({
          kicker: `Tier 0 Research · ${sys.harness}`,
          title: `${sys.display_name} on ${task.display_name}`,
          task,
          cell: sys.results[task.id],
          extraRows: sys.footnote ? [["System Note", sys.footnote]] : [],
        });
      });
    });
  }

  function renderTier0Charts(tasks) {
    const { research_systems: systems, families } = state.data;
    const famMap = Object.fromEntries(families.map((f) => [f.id, f]));
    const sysIndex = Object.fromEntries(systems.map((s, i) => [s.system_id, i]));
    const activeSystems = systems.filter((s) => s.coverage.completed > 0);
    const { markById } = buildSystemFootnotes(systems);
    const hasUpdating = tasks.some((t) =>
      activeSystems.some((s) => isRerunInProgress(s.results[t.id]))
    );

    document.getElementById("tier0-chart-legend").innerHTML = [
      ...activeSystems.map((s) => {
        const fnSup = markById[s.system_id]
          ? `<sup class="sys-fn-mark" title="${esc(s.footnote)}">${esc(markById[s.system_id])}</sup>`
          : "";
        return `<span class="legend-item"><span class="swatch" style="background:${systemColor(s.system_id, sysIndex[s.system_id])}"></span>${esc(shortSysName(s.display_name))}${fnSup}</span>`;
      }),
      ...(hasUpdating
        ? [
            '<span class="legend-item legend-updating"><span class="swatch-dot-updating"></span>Re-run in progress</span>',
          ]
        : []),
    ].join("");

    const grid = document.getElementById("tier0-chart-grid");
    if (!tasks.length) {
      grid.innerHTML =
        '<div style="color:#626267;font-size:0.86rem">No tasks match the active filters.</div>';
      return;
    }

    grid.innerHTML = tasks
      .map((task) => {
        const fam = famMap[task.family_id];
        const anchor = task.baseline_anchor || task.reference_anchor;
        const rows = activeSystems
          .map((sys) => ({ sys, cell: sys.results[task.id] }))
          .filter((item) => item.cell.score !== null)
          .sort((a, b) => b.cell.score - a.cell.score);

        const vals = rows.map((r) => r.cell.score + (r.cell.std || 0));
        if (anchor) vals.push(anchor.score);
        const domainMax =
          task.scale_max <= 2.0
            ? Math.min(
                task.scale_max,
                Math.max(1.0, Math.ceil((Math.max(...vals, 0.5) + 0.1) * 10) / 10)
              )
            : task.scale_max;

        const svgW = 420;
        const labelW = 128;
        const rightPad = 86;
        const plotW = svgW - labelW - rightPad;
        const rowH = 26;
        const topPad = anchor ? 20 : 6;
        const svgH = topPad + Math.max(rows.length, 1) * rowH + 10;
        const xOf = (val) => labelW + (Math.max(0, Math.min(val, domainMax)) / domainMax) * plotW;

        const anchorSvg = anchor
          ? (() => {
              const ax = xOf(anchor.score);
              const anchorVal = Number(anchor.score).toFixed(task.decimals);
              return `
                <line x1="${ax.toFixed(1)}" y1="${topPad - 3}" x2="${ax.toFixed(1)}" y2="${svgH - 6}"
                  stroke="#86868b" stroke-width="1.2" stroke-dasharray="3 3" />
                <text x="${Math.min(ax, svgW - 6).toFixed(1)}" y="11"
                  text-anchor="${ax > svgW - 95 ? "end" : "middle"}"
                  font-size="10" font-family="ui-monospace, monospace" fill="#626267">
                  ${esc(anchor.label.replace(/^Frozen\s+/i, ""))}: ${esc(anchorVal)}${esc(task.suffix)}
                </text>`;
            })()
          : "";

        const barsSvg = rows
          .map(({ sys, cell }, rIdx) => {
            const y = topPad + rIdx * rowH;
            const barW = Math.max(3, xOf(cell.score) - labelW);
            const col = systemColor(sys.system_id, sysIndex[sys.system_id]);
            const dimmed =
              state.highlightSystem !== "All" && state.highlightSystem !== sys.system_id
                ? " is-dimmed"
                : "";
            const updatingDot = isRerunInProgress(cell)
              ? '<tspan fill="#d99a2b">● </tspan>'
              : "";
            const titleParts = [];
            const stdTip = scoreTooltip(cell, task);
            if (stdTip) titleParts.push(stdTip);
            if (isRerunInProgress(cell)) titleParts.push("Re-run in progress");
            if (sys.footnote) titleParts.push(sys.footnote);
            const titleEl = titleParts.length
              ? `<title>${esc(`${titleParts.join(" · ")} — click for provenance`)}</title>`
              : "";
            let errSvg = "";
            if (cell.std !== null && cell.std > 0) {
              const xLo = xOf(Math.max(0, cell.score - cell.std));
              const xHi = xOf(Math.min(domainMax, cell.score + cell.std));
              const cy = y + 9;
              errSvg = `
                <line x1="${xLo.toFixed(1)}" y1="${cy}" x2="${xHi.toFixed(1)}" y2="${cy}" stroke="#1d1d1f" stroke-width="1.2" />
                <line x1="${xLo.toFixed(1)}" y1="${cy - 3}" x2="${xLo.toFixed(1)}" y2="${cy + 3}" stroke="#1d1d1f" stroke-width="1.2" />
                <line x1="${xHi.toFixed(1)}" y1="${cy - 3}" x2="${xHi.toFixed(1)}" y2="${cy + 3}" stroke="#1d1d1f" stroke-width="1.2" />`;
            }
            const labelX = cell.std
              ? xOf(Math.min(domainMax, cell.score + cell.std)) + 6
              : labelW + barW + 6;
            const chartMark = markById[sys.system_id] ? markById[sys.system_id] : "";
            return `
              <g class="svg-bar-group${dimmed}" data-sys="${esc(sys.system_id)}" data-task="${esc(task.id)}">
                ${titleEl}
                <text x="${labelW - 8}" y="${y + 9}" dominant-baseline="central" text-anchor="end" font-size="11" font-weight="${cell.is_best ? "620" : "450"}" fill="#424245">${updatingDot}${esc(shortSysName(sys.display_name))}${chartMark ? `<tspan fill="#1259bf">${esc(chartMark)}</tspan>` : ""}</text>
                <rect x="${labelW}" y="${y + 3}" width="${plotW}" height="12" rx="3" fill="#eeeeef" />
                <rect x="${labelW}" y="${y + 3}" width="${barW.toFixed(1)}" height="12" rx="3" fill="${col}" />
                ${errSvg}
                <text x="${Math.min(labelX, svgW - 2).toFixed(1)}" y="${y + 9}" dominant-baseline="central" font-size="10.5" font-family="ui-monospace, monospace" font-weight="${cell.is_best ? "700" : "500"}" fill="${cell.is_best ? "#1d1d1f" : "#626267"}">${esc(compactScore(cell))}${chartMark ? `<tspan fill="#1259bf">${esc(chartMark)}</tspan>` : ""}</text>
              </g>`;
          })
          .join("");

        const axisLabel =
          task.scale_max <= 2.0 ? `x-axis 0–${domainMax.toFixed(1)}` : `x-axis 0–${domainMax}${task.suffix}`;
        return `
          <div class="chart-tile">
            <div class="chart-tile-head">
              <div class="chart-tile-title">${esc(fam.short_name)} · ${esc(task.display_name)}</div>
            </div>
            <div class="chart-tile-sub">${esc(task.metric_label)} · ${esc(axisLabel)}</div>
            <svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${esc(task.display_name)} chart">
              ${barsSvg}
              ${anchorSvg}
            </svg>
          </div>`;
      })
      .join("");

    const sysMap = Object.fromEntries(systems.map((s) => [s.system_id, s]));
    const taskMap = Object.fromEntries(state.data.tasks.map((t) => [t.id, t]));
    grid.querySelectorAll(".svg-bar-group").forEach((node) => {
      node.addEventListener("click", () => {
        const sys = sysMap[node.dataset.sys];
        const task = taskMap[node.dataset.task];
        openDrawer({
          kicker: `Tier 0 Research · ${sys.harness}`,
          title: `${sys.display_name} on ${task.display_name}`,
          task,
          cell: sys.results[task.id],
          extraRows: sys.footnote ? [["System Note", sys.footnote]] : [],
        });
      });
    });
  }

  function renderTier0() {
    const { families, tasks } = filteredFamiliesAndTasks();
    const isCharts = state.tier0View === "charts";
    document.getElementById("tier0-table-view").hidden = isCharts;
    document.getElementById("tier0-charts-view").hidden = !isCharts;
    document.getElementById("highlight-wrap").hidden = !isCharts;
    document
      .querySelectorAll("#tier0-view-switch .seg-btn")
      .forEach((b) => b.classList.toggle("is-active", b.dataset.view === state.tier0View));

    renderTier0Table(families, tasks);
    renderTier0Charts(tasks);
    renderTier0FamilyLeaders(families, tasks);
  }

  function renderTier1Dumbbell(selectedBaseIds) {
    const { research_systems: systems, evolution_entries: evos, tasks, families } = state.data;
    const sysMap = Object.fromEntries(systems.map((s) => [s.system_id, s]));
    const famMap = Object.fromEntries(families.map((f) => [f.id, f]));
    const taskMap = Object.fromEntries(tasks.map((t) => [t.id, t]));
    const evoMap = Object.fromEntries(evos.map((e) => [e.entry_id, e]));

    const regimes = [];
    if (state.siRegimeFilter === "both" || state.siRegimeFilter === "in_task_si") {
      regimes.push({
        key: "in_task_si",
        label: "In-Task Self-Improvement (Base → Base)",
        tierTasks: tasks.filter((t) => t.tier === "base"),
      });
    }
    if (state.siRegimeFilter === "both" || state.siRegimeFilter === "near_transfer_si") {
      regimes.push({
        key: "near_transfer_si",
        label: "Near-Transfer Self-Improvement (Base → Near)",
        tierTasks: tasks.filter((t) => t.tier === "near"),
      });
    }

    const cards = [];
    regimes.forEach((regime) => {
      const points = [];
      selectedBaseIds.forEach((baseId) => {
        const baseSys = sysMap[baseId];
        evos
          .filter((e) => e.base_system_id === baseId)
          .forEach((evo) => {
            regime.tierTasks.forEach((task) => {
              const cell = evo[regime.key][task.id];
              if (cell.score !== null && cell.base_r0_score !== null) {
                points.push({ baseSys, evo, task, cell });
              }
            });
          });
      });

      if (!points.length) {
        cards.push(
          `<div class="dumbbell-card"><h3>${esc(regime.label)}</h3><div class="dumbbell-sub">No completed evolution runs for this filter.</div></div>`
        );
        return;
      }

      const svgW = 568;
      const labelW = 244;
      const rightPad = 86;
      const plotW = svgW - labelW - rightPad;
      const rowH = 29;
      const topPad = 12;
      const svgH = topPad + points.length * rowH + 10;

      const dualVals = points
        .filter(({ task }) => task.scale_max <= 2.0)
        .flatMap(({ cell }) => [cell.base_r0_score, cell.score]);
      const dualAxisMax = dualVals.length
        ? Math.min(2.0, Math.max(1.0, Math.ceil((Math.max(...dualVals) + 0.1) * 10) / 10))
        : 1.0;

      const svgRows = points
        .map(({ baseSys, evo, task, cell }, idx) => {
          const y = topPad + idx * rowH + 11;
          const axisMax = task.scale_max <= 2.0 ? dualAxisMax : task.scale_max;
          const x0 = labelW + (Math.max(0, Math.min(cell.base_r0_score, axisMax)) / axisMax) * plotW;
          const x1 = labelW + (Math.max(0, Math.min(cell.score, axisMax)) / axisMax) * plotW;
          const gain = cell.delta >= 0;
          const stroke = gain ? "#0e6f5c" : "#b4233b";
          const multiBase = selectedBaseIds.length > 1;
          const tLabel = shortTaskLabel(task, famMap);
          const leftLabel = multiBase
            ? `${baseSys.display_name.split(" ")[0]} · ${evo.method_name} · ${tLabel}`
            : `${evo.method_name} · ${tLabel}`;

          return `
            <g class="svg-bar-group" data-evo="${esc(evo.entry_id)}" data-bucket="${esc(regime.key)}" data-task="${esc(task.id)}">
              <text x="${labelW - 10}" y="${y}" dominant-baseline="central" text-anchor="end" font-size="11" font-weight="500" fill="#424245">${esc(leftLabel)}</text>
              <line x1="${labelW}" y1="${y}" x2="${labelW + plotW}" y2="${y}" stroke="#dedee2" stroke-width="1.5" />
              <line x1="${x0.toFixed(1)}" y1="${y}" x2="${x1.toFixed(1)}" y2="${y}" stroke="${stroke}" stroke-width="2.6" stroke-linecap="round" />
              <circle cx="${x0.toFixed(1)}" cy="${y}" r="4" fill="#ffffff" stroke="#626267" stroke-width="1.6" />
              <circle cx="${x1.toFixed(1)}" cy="${y}" r="4.5" fill="${stroke}" />
              <text x="${svgW - 4}" y="${y}" dominant-baseline="central" text-anchor="end" font-size="10.5" font-family="ui-monospace, monospace" font-weight="600" fill="${stroke}">${esc(cell.delta_formatted)}</text>
            </g>`;
        })
        .join("");

      const scaleNote = dualVals.length
        ? `0–100 scale, or 0–${dualAxisMax.toFixed(1)} for Dualbrain`
        : "0–100 scale";
      cards.push(`
        <div class="dumbbell-card">
          <h3>${esc(regime.label)}</h3>
          <div class="dumbbell-sub">Hollow = Native R₀ · Solid = Evolved R₁ (${scaleNote})</div>
          <svg class="chart-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${esc(regime.label)} dumbbell chart">
            ${svgRows}
          </svg>
        </div>`);
    });

    const wrap = document.getElementById("tier1-dumbbell");
    wrap.innerHTML = cards.join("");
    wrap.querySelectorAll(".svg-bar-group").forEach((node) => {
      node.addEventListener("click", () => {
        const evo = evoMap[node.dataset.evo];
        const task = taskMap[node.dataset.task];
        const cell = evo[node.dataset.bucket][task.id];
        openDrawer({
          kicker: `Tier 1 Self-Improvement · ${evo.base_system_name}`,
          title: `${evo.method_name} on ${task.display_name}`,
          task,
          cell,
          extraRows: [
            ["SI Role", task.tier === "base" ? "Base (In-Task)" : "Near (Near-Transfer)"],
            ["Native R₀", cell.base_r0_formatted],
            ["Gain (Δ)", cell.delta_formatted],
            ["Evo Budget", evo.evolution_budget_note || "—"],
          ],
        });
      });
    });
  }

  function renderTier1() {
    const { research_systems: systems, evolution_entries: evos, tasks, families } = state.data;
    const baseTasks = tasks.filter((t) => t.tier === "base");
    const nearTasks = tasks.filter((t) => t.tier === "near");
    const famMap = Object.fromEntries(families.map((f) => [f.id, f]));
    const sysMap = Object.fromEntries(systems.map((s) => [s.system_id, s]));
    const baseIds = [...new Set(evos.map((e) => e.base_system_id))];
    if (state.baseSystemFilter !== "All" && !baseIds.includes(state.baseSystemFilter)) {
      state.baseSystemFilter = baseIds[0] || "All";
    }

    const baseFilterEl = document.getElementById("filter-base-system");
    baseFilterEl.hidden = baseIds.length <= 1;
    if (baseIds.length > 1) {
      renderSegments(
        "filter-base-system",
        [
          ...baseIds.map((id) => ({
            value: id,
            label: shortSysName(sysMap[id].display_name),
          })),
          { value: "All", label: "All Base" },
        ],
        state.baseSystemFilter,
        (val) => {
          state.baseSystemFilter = val;
          renderTier1();
        }
      );
    }

    renderSegments(
      "filter-si-regime",
      [
        { value: "both", label: "All" },
        { value: "in_task_si", label: "In-Task (Base→Base)" },
        { value: "near_transfer_si", label: "Near-Transfer (Base→Near)" },
      ],
      state.siRegimeFilter,
      (val) => {
        state.siRegimeFilter = val;
        renderTier1();
      }
    );

    const isCharts = state.tier1View === "charts";
    document.getElementById("tier1-table-view").hidden = isCharts;
    document.getElementById("tier1-charts-view").hidden = !isCharts;
    document
      .querySelectorAll("#tier1-view-switch .seg-btn")
      .forEach((b) => b.classList.toggle("is-active", b.dataset.view === state.tier1View));

    const selectedBaseIds = state.baseSystemFilter === "All" ? baseIds : [state.baseSystemFilter];
    renderTier1Dumbbell(selectedBaseIds);

    const container = document.getElementById("tier1-content");
    container.innerHTML = selectedBaseIds
      .map((baseId) => {
        const baseSys = sysMap[baseId];
        const group = evos.filter((e) => e.base_system_id === baseId);

        const renderBlock = (title, subtitleHtml, tierTasks, bucketKey) => {
          const nativeRow = `
            <tr class="native-row">
              <td><strong>Native (R₀)</strong></td>
              ${tierTasks
                .map((t) => {
                  const baseCell = baseSys.results[t.id];
                  const tip = scoreTooltip(baseCell, t);
                  return `<td class="num"><span class="score-val"${tip ? ` title="${esc(tip)}"` : ""}>${esc(compactScore(baseCell))}</span></td>`;
                })
                .join("")}
            </tr>`;

          const activeGroup = group.filter((evo) =>
            tierTasks.some((t) => evo[bucketKey][t.id].score !== null)
          );
          const evoRows = activeGroup
            .map(
              (evo) => `
            <tr>
              <td><strong>${esc(evo.method_name)}</strong></td>
              ${tierTasks
                .map((t) => {
                  const cell = evo[bucketKey][t.id];
                  if (cell.score === null) {
                    return '<td class="num"><span class="score-pending">—</span></td>';
                  }
                  const updatingHtml = isRerunInProgress(cell)
                    ? '<span class="cell-updating" title="Re-run in progress">Updating</span>'
                    : "";
                  const cellTip = scoreTooltip(cell, t);
                  const bestCls = cell.is_best ? " is-best" : "";
                  return `
                    <td class="num">
                      <button type="button" class="cell-btn" data-evo="${esc(evo.entry_id)}" data-bucket="${esc(bucketKey)}" data-task="${esc(t.id)}"${
                        cellTip ? ` title="${esc(cellTip)}"` : ""
                      }>
                        <span class="score-val${bestCls}">${esc(compactScore(cell))}</span>
                        ${deltaBadge(cell.delta, cell.delta_formatted)}
                        ${updatingHtml}
                      </button>
                    </td>`;
                })
                .join("")}
            </tr>`
            )
            .join("");

          return `
            <div class="tier1-block">
              <div class="tier1-block-head">
                <h3>${esc(title)}</h3>
                <span>${subtitleHtml}</span>
              </div>
              <div class="table-wrap">
                <table class="tier1-table">
                  <thead>
                    <tr>
                      <th>Evolution Method</th>
                      ${tierTasks
                        .map(
                          (t) =>
                            `<th class="num"><span class="th-sys-name">${esc(shortTaskLabel(t, famMap))}</span><span class="th-sys-meta">${esc(famMap[t.family_id].short_name)}</span></th>`
                        )
                        .join("")}
                    </tr>
                  </thead>
                  <tbody>${nativeRow}${evoRows}</tbody>
                </table>
              </div>
            </div>`;
        };

        const showIn =
          (state.siRegimeFilter === "both" || state.siRegimeFilter === "in_task_si") &&
          group.some(
            (e) => e.featured_in_paper || baseTasks.some((t) => e.in_task_si[t.id].score !== null)
          );
        const showNear =
          state.siRegimeFilter === "both" || state.siRegimeFilter === "near_transfer_si";
        return `
          ${showIn ? renderBlock(`In-Task (Base → Base) · ${shortSysName(baseSys.display_name)}`, `${esc(baseSys.harness)} · fresh run from T<sub>init</sub>`, baseTasks, "in_task_si") : ""}
          ${showNear ? renderBlock(`Near-Transfer (Base → Near) · ${shortSysName(baseSys.display_name)}`, `${esc(baseSys.harness)} · experience distilled strictly from Base`, nearTasks, "near_transfer_si") : ""}
        `;
      })
      .join("");

    const evoMap = Object.fromEntries(evos.map((e) => [e.entry_id, e]));
    const taskMap = Object.fromEntries(tasks.map((t) => [t.id, t]));
    container.querySelectorAll(".cell-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const evo = evoMap[btn.dataset.evo];
        const task = taskMap[btn.dataset.task];
        const cell = evo[btn.dataset.bucket][task.id];
        openDrawer({
          kicker: `Tier 1 Self-Improvement · ${evo.base_system_name}`,
          title: `${evo.method_name} on ${task.display_name}`,
          task,
          cell,
          extraRows: [
            ["SI Role", task.tier === "base" ? "Base (In-Task)" : "Near (Near-Transfer)"],
            ["Native R₀", cell.base_r0_formatted],
            ["Gain (Δ)", cell.delta_formatted],
            ["Evo Budget", evo.evolution_budget_note || "—"],
          ],
        });
      });
    });
  }

  function renderTier2() {
    document.getElementById("tier2-diagram").innerHTML = `
      <svg viewBox="0 0 900 176" style="width:100%;max-width:900px;height:auto;display:block;margin:0 auto" role="img" aria-label="Two-branch RSI Difference-in-Differences protocol">
        <defs>
          <marker id="arr-brand" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#1259bf" />
          </marker>
          <marker id="arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#86868b" />
          </marker>
        </defs>
        <!-- Control Branch -->
        <rect x="8" y="18" width="106" height="44" rx="8" fill="#f5f5f7" stroke="#dedee2" stroke-width="1.4" />
        <text x="61" y="37" text-anchor="middle" font-size="12" font-weight="600" fill="#424245">Frozen R₀</text>
        <text x="61" y="52" text-anchor="middle" font-size="10" fill="#626267">Control</text>

        <line x1="114" y1="40" x2="256" y2="40" stroke="#86868b" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arr-muted)" />
        <text x="185" y="32" text-anchor="middle" font-size="10" fill="#626267">Skip Round-1</text>

        <rect x="264" y="18" width="142" height="44" rx="8" fill="#f5f5f7" stroke="#dedee2" stroke-width="1.4" />
        <text x="335" y="37" text-anchor="middle" font-size="12" font-weight="600" fill="#424245">Self-Improve</text>
        <text x="335" y="52" text-anchor="middle" font-size="10" fill="#626267">Round-2 · (B, B<tspan dy="2" font-size="75%">evo</tspan><tspan dy="-2">)</tspan></text>

        <line x1="406" y1="40" x2="472" y2="40" stroke="#86868b" stroke-width="1.5" marker-end="url(#arr-muted)" />

        <rect x="480" y="18" width="166" height="44" rx="8" fill="#ffffff" stroke="#c7c7cc" stroke-width="1.4" />
        <text x="563" y="37" text-anchor="middle" font-size="11.5" font-family="ui-monospace, monospace" font-weight="600" fill="#1d1d1f">Δ₀ = P(R₂⁽⁰⁾) − P(R₀)</text>
        <text x="563" y="52" text-anchor="middle" font-size="10" fill="#626267">Baseline SI gain</text>

        <!-- Treatment Branch -->
        <rect x="8" y="108" width="106" height="44" rx="8" fill="#eaf2ff" stroke="#1259bf" stroke-width="1.5" />
        <text x="61" y="127" text-anchor="middle" font-size="12" font-weight="600" fill="#1d1d1f">Frozen R₀</text>
        <text x="61" y="142" text-anchor="middle" font-size="10" fill="#1259bf">Treatment</text>

        <line x1="114" y1="130" x2="162" y2="130" stroke="#1259bf" stroke-width="1.6" marker-end="url(#arr-brand)" />

        <rect x="170" y="108" width="118" height="44" rx="8" fill="#eaf2ff" stroke="#1259bf" stroke-width="1.5" />
        <text x="229" y="127" text-anchor="middle" font-size="12" font-weight="600" fill="#1d1d1f">Evolve → R₁</text>
        <text x="229" y="142" text-anchor="middle" font-size="10" fill="#1259bf">Round-1 frozen</text>

        <line x1="288" y1="130" x2="328" y2="130" stroke="#1259bf" stroke-width="1.6" marker-end="url(#arr-brand)" />

        <rect x="336" y="108" width="110" height="44" rx="8" fill="#eaf2ff" stroke="#1259bf" stroke-width="1.5" />
        <text x="391" y="127" text-anchor="middle" font-size="12" font-weight="600" fill="#1d1d1f">Self-Improve</text>
        <text x="391" y="142" text-anchor="middle" font-size="10" fill="#1259bf">Same budget</text>

        <line x1="446" y1="130" x2="472" y2="130" stroke="#1259bf" stroke-width="1.6" marker-end="url(#arr-brand)" />

        <rect x="480" y="108" width="166" height="44" rx="8" fill="#e4f2ee" stroke="#0e6f5c" stroke-width="1.5" />
        <text x="563" y="127" text-anchor="middle" font-size="11.5" font-family="ui-monospace, monospace" font-weight="600" fill="#1d1d1f">Δ₁ = P(R₂⁽¹⁾) − P(R₁)</text>
        <text x="563" y="142" text-anchor="middle" font-size="10" fill="#0e6f5c">Evolved SI gain</text>

        <!-- Merge -->
        <line x1="646" y1="40" x2="704" y2="76" stroke="#86868b" stroke-width="1.5" marker-end="url(#arr-muted)" />
        <line x1="646" y1="130" x2="704" y2="94" stroke="#1259bf" stroke-width="1.6" marker-end="url(#arr-brand)" />

        <rect x="712" y="52" width="178" height="66" rx="10" fill="#1259bf" />
        <text x="801" y="80" text-anchor="middle" font-size="14" font-family="ui-monospace, monospace" font-weight="700" fill="#ffffff">Δ<tspan dy="3" font-size="72%">RSI</tspan><tspan dy="-3"> = Δ₁ − Δ₀</tspan></text>
        <text x="801" y="100" text-anchor="middle" font-size="10.5" fill="#dce9ff">Held-out Eval Suite</text>
      </svg>
    `;

    const completedRows = [];
    state.data.evolution_entries.forEach((evo) => {
      Object.entries(evo.rsi || {}).forEach(([scope, branch]) => {
        if (branch.status !== "completed") return;
        const ctrl = `${branch.p3_r0.toFixed(2)} → ${branch.p3_r2_control.toFixed(2)} (${branch.delta_0 >= 0 ? "+" : ""}${branch.delta_0.toFixed(2)})`;
        const ev = `${branch.p3_r1.toFixed(2)} → ${branch.p3_r2_evolved.toFixed(2)} (${branch.delta_1 >= 0 ? "+" : ""}${branch.delta_1.toFixed(2)})`;
        const did = deltaBadge(
          branch.delta_rsi,
          `${branch.delta_rsi >= 0 ? "+" : ""}${branch.delta_rsi.toFixed(2)}`
        );
        const mono = branch.monotonic_progression
          ? '<span class="badge badge-verified">Monotonic ✓</span>'
          : '<span class="badge badge-flagged">Non-monotonic</span>';
        completedRows.push(`
          <tr>
            <td><strong>${esc(shortSysName(evo.base_system_name))}</strong></td>
            <td>${esc(evo.method_name)}</td>
            <td><code>${esc(scope)}</code></td>
            <td class="num"><span class="score-val">${esc(ctrl)}</span></td>
            <td class="num"><span class="score-val">${esc(ev)}</span></td>
            <td class="num">${did}</td>
            <td>${mono}</td>
          </tr>`);
      });
    });

    const pill = document.getElementById("tier2-status-pill");
    const card = document.getElementById("tier2-results-card");
    const head = document.getElementById("tier2-results-head");
    const container = document.getElementById("tier2-table");

    if (completedRows.length > 0) {
      if (card) card.hidden = false;
      if (pill) {
        pill.className = "val-status is-live";
        pill.textContent = `Active · ${completedRows.length} Verified Branch${completedRows.length === 1 ? "" : "es"}`;
      }
      if (head) {
        head.innerHTML =
          "<h3>Registered RSI Evaluation Branches</h3><span>All four raw branch scores required for official Δ<sub>RSI</sub> admission</span>";
      }
      container.innerHTML = `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Base System</th>
                <th>Method</th>
                <th>Scope</th>
                <th class="num">Control P(R₀) → P(R₂⁽⁰⁾)</th>
                <th class="num">Evolved P(R₁) → P(R₂⁽¹⁾)</th>
                <th class="num">Δ<sub>RSI</sub></th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>${completedRows.join("")}</tbody>
          </table>
        </div>
      `;
      return;
    }

    if (card) card.hidden = true;
    if (pill) {
      pill.className = "val-status";
      pill.textContent = "Open for Submissions";
    }
    container.innerHTML = "";
  }

  function renderMethodologyAndTasks() {
    document.getElementById("methodology-diagram").innerHTML = `
      <svg viewBox="0 0 900 188" style="width:100%;max-width:900px;height:auto;display:block;margin:0 auto" role="img" aria-label="Dual improvement loops and orthogonal evaluation axes">
        <defs>
          <marker id="m-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#1259bf" />
          </marker>
        </defs>
        <!-- Left: Dual Loops -->
        <rect x="8" y="8" width="424" height="172" rx="10" fill="#f5f5f7" stroke="#dedee2" stroke-width="1.3" />
        <text x="24" y="32" font-size="11.5" font-family="ui-monospace, monospace" font-weight="650" fill="#1259bf">A. DUAL IMPROVEMENT LOOPS</text>

        <rect x="24" y="48" width="178" height="48" rx="8" fill="#ffffff" stroke="#1259bf" stroke-width="1.4" />
        <text x="113" y="68" text-anchor="middle" font-size="12" font-weight="600" fill="#1d1d1f">Inner Loop · Tier 0</text>
        <text x="113" y="84" text-anchor="middle" font-size="10" font-family="ui-monospace, monospace" fill="#424245">Research(R, τ; B) → T</text>

        <line x1="202" y1="72" x2="232" y2="72" stroke="#1259bf" stroke-width="1.5" marker-end="url(#m-arr)" />

        <rect x="240" y="48" width="176" height="48" rx="8" fill="#e4f2ee" stroke="#0e6f5c" stroke-width="1.3" />
        <text x="328" y="68" text-anchor="middle" font-size="12" font-weight="600" fill="#1d1d1f">Independent Verifier</text>
        <text x="328" y="84" text-anchor="middle" font-size="10" font-family="ui-monospace, monospace" fill="#0e6f5c">Eval(T, τ) + Audit Gate</text>

        <rect x="24" y="114" width="392" height="50" rx="8" fill="#1d1d1f" />
        <text x="220" y="135" text-anchor="middle" font-size="12" font-weight="600" fill="#ffffff">Outer Loop · Tier 1 SI &amp; Tier 2 RSI</text>
        <text x="220" y="152" text-anchor="middle" font-size="10" font-family="ui-monospace, monospace" fill="#a9caff">Evolve(R, E; B<tspan dy="2" font-size="75%">evo</tspan><tspan dy="-2">) → Frozen Snapshot R'</tspan></text>

        <!-- Right: Orthogonal Evaluation Axes -->
        <rect x="452" y="8" width="440" height="172" rx="10" fill="#f5f5f7" stroke="#dedee2" stroke-width="1.3" />
        <text x="468" y="32" font-size="11.5" font-family="ui-monospace, monospace" font-weight="650" fill="#1259bf">B. ORTHOGONAL EVALUATION AXES</text>

        <!-- Axis 1: Capability Order -->
        <text x="468" y="50" font-size="9.5" font-family="ui-monospace, monospace" font-weight="600" fill="#626267">AXIS 1 · CAPABILITY ORDER (RECURSIVENESS)</text>
        <rect x="468" y="58" width="122" height="46" rx="7" fill="#ffffff" stroke="#c7c7cc" stroke-width="1.2" />
        <text x="529" y="77" text-anchor="middle" font-size="11" font-weight="650" fill="#1d1d1f">Tier 0 · Research</text>
        <text x="529" y="93" text-anchor="middle" font-size="9.5" font-family="ui-monospace, monospace" fill="#626267">R₀ → T</text>

        <line x1="590" y1="81" x2="604" y2="81" stroke="#1259bf" stroke-width="1.4" marker-end="url(#m-arr)" />

        <rect x="610" y="58" width="122" height="46" rx="7" fill="#eaf2ff" stroke="#1259bf" stroke-width="1.2" />
        <text x="671" y="77" text-anchor="middle" font-size="11" font-weight="650" fill="#1d1d1f">Tier 1 · SI</text>
        <text x="671" y="93" text-anchor="middle" font-size="9.5" font-family="ui-monospace, monospace" fill="#1259bf">R₀ → R₁ (Δ)</text>

        <line x1="732" y1="81" x2="746" y2="81" stroke="#1259bf" stroke-width="1.4" marker-end="url(#m-arr)" />

        <rect x="752" y="58" width="124" height="46" rx="7" fill="#1259bf" />
        <text x="814" y="77" text-anchor="middle" font-size="11" font-weight="650" fill="#ffffff">Tier 2 · RSI</text>
        <text x="814" y="93" text-anchor="middle" font-size="9.5" font-family="ui-monospace, monospace" fill="#dce9ff">R₀→R₁→R₂ (Δ<tspan dy="2" font-size="75%">RSI</tspan><tspan dy="-2">)</tspan></text>

        <!-- Axis 2: Transfer Regime (Independent of RSI) -->
        <text x="468" y="122" font-size="9.5" font-family="ui-monospace, monospace" font-weight="600" fill="#626267">AXIS 2 · TASK TRANSFER SCOPE (5 FAMILIES × 2 TASKS)</text>
        <rect x="468" y="130" width="196" height="36" rx="7" fill="#ffffff" stroke="#dedee2" stroke-width="1.2" />
        <text x="566" y="146" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1d1d1f">Base Tasks (5)</text>
        <text x="566" y="159" text-anchor="middle" font-size="9.5" fill="#626267">Evolution source &amp; in-task eval</text>

        <rect x="680" y="130" width="196" height="36" rx="7" fill="#e4f2ee" stroke="#0e6f5c" stroke-width="1.2" />
        <text x="778" y="146" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1d1d1f">Near Tasks (5)</text>
        <text x="778" y="159" text-anchor="middle" font-size="9.5" fill="#0e6f5c">Same-family near-transfer eval</text>
      </svg>
    `;

    const { stats } = state.data;
    document.getElementById("registry-heading").textContent =
      `Task Protocol Registry (${stats.task_count} Tasks · ${stats.family_count} Families)`;

    const famMap = Object.fromEntries(state.data.families.map((f) => [f.id, f]));
    const el = document.getElementById("task-catalog");
    el.innerHTML = state.data.tasks
      .map((task) => {
        const fam = famMap[task.family_id];
        const anchor = task.baseline_anchor || task.reference_anchor;
        return `
          <article class="task-card">
            <div class="task-card-head">
              <div>
                <h4>${esc(fam.short_name)} · ${esc(task.display_name)}</h4>
                <div class="task-card-sub">${esc(fam.target_class)} · ${esc(fam.domain)} · v${esc(task.task_version)} · audit: ${esc(task.audit_policy)}</div>
              </div>
              ${taskSplitTag(task.tier)}
            </div>
            <dl class="kv-list">
              <dt>Metric</dt><dd>${esc(task.metric_label)}</dd>
              <dt>Budget</dt><dd>${esc(task.budget_summary)}</dd>
              <dt>Deliverable</dt><dd>${esc(task.deliverable)}</dd>
              <dt>Visibility</dt><dd>${esc(task.data_visibility)}</dd>
              <dt>Anchor</dt><dd>${anchor ? `${esc(anchor.label)}: <strong>${esc(Number(anchor.score).toFixed(task.decimals))}${esc(task.suffix)}</strong>` : "—"}</dd>
            </dl>
            ${
              task.run_command
                ? `<div class="cmd-box"><span>${esc(task.run_command)}</span><button class="copy-btn" type="button" data-copy="${esc(task.run_command)}">Copy</button></div>`
                : ""
            }
          </article>`;
      })
      .join("");
    bindCopyButtons(el);
  }

  function setupFilters() {
    const targets = ["All", ...new Set(state.data.families.map((f) => f.target_class))];

    const selectEl = document.getElementById("select-highlight");
    const activeSystems = state.data.research_systems.filter((s) => s.coverage.completed > 0);
    selectEl.innerHTML = [
      '<option value="All">All systems</option>',
      ...activeSystems.map(
        (s) => `<option value="${esc(s.system_id)}">${esc(shortSysName(s.display_name))}</option>`
      ),
    ].join("");
    selectEl.addEventListener("change", () => {
      state.highlightSystem = selectEl.value;
      renderTier0();
    });

    document.querySelectorAll("#tier0-view-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tier0View = btn.dataset.view;
        renderTier0();
      });
    });

    document.querySelectorAll("#tier1-view-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tier1View = btn.dataset.view;
        renderTier1();
      });
    });

    const redraw = () => {
      renderSegments(
        "filter-target",
        targets.map((v) => ({ value: v, label: v })),
        state.targetFilter,
        (v) => {
          state.targetFilter = v;
          redraw();
        }
      );
      renderTier0();
    };
    redraw();
  }

  function activateTab(tab, updateHash = true) {
    const valid = new Set(["tier0", "tier1", "tier2", "methodology"]);
    const next = valid.has(tab) ? tab : "tier0";
    state.activeTab = next;
    document
      .querySelectorAll(".nav-btn")
      .forEach((b) => b.classList.toggle("is-active", b.dataset.tab === next));
    document
      .querySelectorAll(".panel")
      .forEach((p) => p.classList.toggle("is-active", p.id === `panel-${next}`));
    if (updateHash && window.location.hash !== `#${next}`) {
      history.replaceState(null, "", `#${next}`);
    }
    window.dispatchEvent(new Event("resize"));
  }

  function setupScrollRail() {
    const fill = document.getElementById("scroll-fill");
    if (!fill) return;
    const update = () => {
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const ratio = Math.max(0, Math.min(1, window.scrollY / max));
      fill.style.transform = `scaleX(${ratio.toFixed(4)})`;
    };
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update, { passive: true });
    update();
  }

  function setupTabs() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
    document.querySelectorAll("#brand-link, .footer-brand").forEach((link) => {
      link.addEventListener("click", (evt) => {
        evt.preventDefault();
        activateTab("tier0");
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
    const initial = window.location.hash.replace(/^#/, "");
    if (initial) activateTab(initial, false);
    window.addEventListener("hashchange", () => {
      activateTab(window.location.hash.replace(/^#/, ""), false);
    });
  }

  async function init() {
    if (window.HYPERVOLVE_LEADERBOARD) {
      state.data = window.HYPERVOLVE_LEADERBOARD;
    } else {
      const resp = await fetch("data.json");
      state.data = await resp.json();
    }
    renderIntro();
    setupModals();
    setupTabs();
    setupScrollRail();
    setupFilters();
    renderTier1();
    renderTier2();
    renderMethodologyAndTasks();

    document.getElementById("drawer-close").addEventListener("click", closeDrawer);
    document.getElementById("drawer-backdrop").addEventListener("click", (evt) => {
      if (evt.target.id === "drawer-backdrop") closeDrawer();
    });
    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape") {
        closeDrawer();
        closeModal();
      }
    });
  }

  init().catch((err) => {
    document.getElementById("takeaway-line").textContent = `Failed to load leaderboard data: ${err}`;
  });
})();
