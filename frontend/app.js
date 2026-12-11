/**
 * ReTrace-MAMR Light-Mode Data Comparison & Local Studio Frontend Logic
 */

let presetProblems = [];
let currentRollout = null;
let benchmarkChartInstance = null;
let math500ChartInstance = null;
let ablationChartInstance = null;
let math500AblationChartInstance = null;

document.addEventListener("DOMContentLoaded", () => {
    if (window.lucide) {
        lucide.createIcons();
    }
    loadPresets();
    loadResultsData();
});

function switchTab(tabName) {
    document.querySelectorAll(".tab-view").forEach(el => el.classList.add("hidden"));
    document.querySelectorAll(".tab-btn").forEach(el => {
        el.classList.remove("bg-indigo-600", "text-white", "font-semibold", "shadow-sm");
        el.classList.add("text-slate-600", "font-medium");
    });

    const activeView = document.getElementById(`view-${tabName}`);
    const activeBtn = document.getElementById(`tab-${tabName}`);
    if (activeView) activeView.classList.remove("hidden");
    if (activeBtn) {
        activeBtn.classList.add("bg-indigo-600", "text-white", "font-semibold", "shadow-sm");
        activeBtn.classList.remove("text-slate-600", "font-medium");
    }

    if (window.lucide) lucide.createIcons();
}

async function loadPresets() {
    try {
        const resp = await fetch("/api/benchmarks");
        presetProblems = await resp.json();

        const select = document.getElementById("presetSelect");
        if (!select) return;
        select.innerHTML = "";
        presetProblems.forEach((p) => {
            const opt = document.createElement("option");
            opt.value = p.id;
            opt.innerText = `[${p.benchmark}] ${p.title}`;
            select.appendChild(opt);
        });

        loadPresetProblem();
    } catch (err) {
        console.error("Error loading presets:", err);
    }
}

function loadPresetProblem() {
    const select = document.getElementById("presetSelect");
    if (!select) return;
    const chosen = presetProblems.find(p => p.id === select.value);
    if (chosen) {
        document.getElementById("problemInput").value = chosen.problem;
        document.getElementById("groundTruthInput").value = chosen.answer;
    }
}

async function runDeliberation() {
    const runBtn = document.getElementById("runBtn");
    const problem = document.getElementById("problemInput").value.trim();
    const groundTruth = document.getElementById("groundTruthInput").value.trim();
    const mode = document.querySelector('input[name="frameworkMode"]:checked').value;
    const k = parseInt(document.getElementById("windowKSlider").value, 10);
    const backend = document.getElementById("backendSelect").value;
    const maxTurns = parseInt(document.getElementById("maxTurnsSelect").value, 10);

    if (!problem) {
        alert("Please enter a problem prompt or choose a preset.");
        return;
    }

    runBtn.disabled = true;
    runBtn.innerHTML = `<span class="inline-block animate-spin mr-2">⟳</span> Deliberating...`;

    try {
        const resp = await fetch("/api/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                problem: problem,
                ground_truth: groundTruth,
                mode: mode,
                k: k,
                backend: backend,
                max_turns: maxTurns,
            }),
        });

        currentRollout = await resp.json();
        if (!resp.ok || currentRollout.error) {
            throw new Error(currentRollout.error || `Request failed with status ${resp.status}`);
        }
        renderDeliberationTrajectory(currentRollout);
        renderBufferInspector(currentRollout);
        updateHUDMetrics(currentRollout);

    } catch (err) {
        console.error("Deliberation run failed:", err);
        alert(`Failed to run deliberation: ${err.message}`);
    } finally {
        runBtn.disabled = false;
        runBtn.innerHTML = `<i data-lucide="play" class="w-4 h-4 inline mr-1"></i> Execute Deliberation`;
        if (window.lucide) lucide.createIcons();
    }
}

function updateHUDMetrics(rollout) {
    const statusEl = document.getElementById("metricStatus");
    if (!rollout.ground_truth) {
        statusEl.innerHTML = `<span class="text-slate-600">Not scored</span>`;
    } else if (rollout.is_correct) {
        statusEl.innerHTML = `<span class="text-emerald-700 font-semibold">✓ Solved Correct</span>`;
    } else {
        statusEl.innerHTML = `<span class="text-rose-600 font-semibold">✗ Incorrect</span>`;
    }

    document.getElementById("metricAnswer").innerText = rollout.final_answer ? `\\boxed{${rollout.final_answer}}` : "None";
    document.getElementById("metricTokens").innerText = rollout.tokens_generated.toLocaleString();
    document.getElementById("metricDiscarded").innerText = `${rollout.tokens_discarded.toLocaleString()} cumulative`;

    const recoveryActs = rollout.actions_taken.filter(a => a.startsWith("ROLLBACK") || a === "REVISE_LAST" || a === "FULL_RESTART");
    document.getElementById("metricRecoveryActions").innerText = recoveryActs.length > 0 ? recoveryActs.join(", ") : "None";
    document.getElementById("metricCausalBalance").innerText = "Not measured";

    renderMath();
}

function renderDeliberationTrajectory(rollout) {
    const stream = document.getElementById("trajectoryStream");
    stream.innerHTML = "";
    document.getElementById("turnCounter").innerText = `${rollout.trajectory.length} Turns recorded`;

    rollout.trajectory.forEach((turn) => {
        const turnDiv = document.createElement("div");
        turnDiv.className = "turn-enter bg-white border border-slate-200 rounded-2xl p-5 space-y-4 shadow-sm";

        let actionBadgeClass = "action-badge-continue";
        if (turn.action.startsWith("ROLLBACK")) actionBadgeClass = "action-badge-rollback";
        else if (turn.action === "FULL_RESTART") actionBadgeClass = "action-badge-restart";
        else if (turn.action === "FINISH") actionBadgeClass = "action-badge-finish";

        turnDiv.innerHTML = `
            <div class="flex items-center justify-between pb-3 border-b border-slate-200">
                <div class="flex items-center space-x-2">
                    <span class="w-6 h-6 rounded-full bg-slate-100 border border-slate-200 text-xs font-bold flex items-center justify-center text-slate-700">
                        ${turn.turn}
                    </span>
                    <span class="text-xs font-semibold text-slate-800">Dialogue Turn ${turn.turn}</span>
                </div>
                <div class="flex items-center space-x-2">
                    <span class="text-[11px] text-slate-500">Controller Action:</span>
                    <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-bold ${actionBadgeClass}">
                        ${turn.action}
                    </span>
                </div>
            </div>

            <div class="bg-blue-50 border border-blue-200 rounded-xl p-3.5 space-y-1.5">
                <div class="flex items-center space-x-2 text-xs font-semibold text-blue-700">
                    <i data-lucide="brain" class="w-3.5 h-3.5"></i>
                    <span>Meta-Thinking Agent Directive (m_${turn.turn})</span>
                </div>
                <div class="text-xs text-slate-800 leading-relaxed font-mono whitespace-pre-wrap">${escapeHtml(turn.meta_directive)}</div>
            </div>

            <div class="bg-emerald-50 border border-emerald-200 rounded-xl p-3.5 space-y-1.5">
                <div class="flex items-center space-x-2 text-xs font-semibold text-emerald-700">
                    <i data-lucide="calculator" class="w-3.5 h-3.5"></i>
                    <span>Reasoning Agent Derivation (y_${turn.turn})</span>
                </div>
                <div class="text-xs text-slate-800 leading-relaxed font-mono whitespace-pre-wrap">${escapeHtml(turn.reasoner_output)}</div>
            </div>

            <div class="pt-1 flex flex-wrap items-center gap-2 text-[11px]">
                <span class="text-slate-500">Deterministic Checks:</span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.non_empty ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' : 'bg-rose-50 text-rose-700 border border-rose-200'}">
                    Non-Empty: ${turn.verification.flags.non_empty ? '✓' : '✗ Lazy'}
                </span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.balanced_delimiters ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' : 'bg-rose-50 text-rose-700 border border-rose-200'}">
                    Delimiters Balanced: ${turn.verification.flags.balanced_delimiters ? '✓' : '✗'}
                </span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.arithmetic_valid ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' : 'bg-rose-50 text-rose-700 border border-rose-200'}">
                    Arithmetic Sound: ${turn.verification.flags.arithmetic_valid ? '✓' : '✗ Flaw'}
                </span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.no_obvious_contradiction ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' : 'bg-amber-50 text-amber-700 border border-amber-200'}">
                    Contradiction-Free: ${turn.verification.flags.no_obvious_contradiction ? '✓' : '⚠ Warning'}
                </span>
            </div>
        `;
        stream.appendChild(turnDiv);
    });

    renderMath();
    if (window.lucide) lucide.createIcons();
}

function renderBufferInspector(rollout) {
    const container = document.getElementById("checkpointContainer");
    const prunedContainer = document.getElementById("prunedContainer");
    const activeCheckpoints = rollout.active_checkpoints || [];
    const allCheckpoints = rollout.all_checkpoints || [];

    const maxK = currentRollout?.run_config?.memory_k || 3;
    document.getElementById("bufferCapBadge").innerText = `Active Buffer: ${activeCheckpoints.length} / ${maxK}`;

    if (activeCheckpoints.length === 0) {
        container.innerHTML = `<div class="col-span-3 text-center py-8 text-slate-500 border border-dashed border-slate-300 rounded-xl">No active checkpoints currently retained.</div>`;
    } else {
        container.innerHTML = "";
        activeCheckpoints.forEach((cp, idx) => {
            const card = document.createElement("div");
            card.className = "bg-slate-50 border border-slate-200 rounded-xl p-4 space-y-2 checkpoint-active";
            const sK = (0.25 * cp.confidence + 0.35 * cp.causal_influence + 0.30 * (cp.verification_passed ? 1.0 : 0.0) - 0.10 * cp.disagreement_score).toFixed(3);

            card.innerHTML = `
                <div class="flex items-center justify-between">
                    <span class="text-xs font-bold text-indigo-700">Checkpoint #${idx + 1} (Turn ${cp.turn_index})</span>
                    <span class="text-[11px] font-mono px-2 py-0.5 bg-indigo-50 border border-indigo-200 text-indigo-700 rounded font-semibold">
                        S_${idx + 1} = ${sK}
                    </span>
                </div>
                <div class="text-xs text-slate-700 font-mono line-clamp-2">${escapeHtml(cp.compact_summary)}</div>
                ${cp.extracted_answer ? `<div class="text-xs text-emerald-700 font-mono">Belief: \\boxed{${cp.extracted_answer}}</div>` : ''}
                <div class="pt-2 border-t border-slate-200 text-[10px] text-slate-500 grid grid-cols-2 gap-1 font-mono">
                    <span>Conf: ${cp.confidence.toFixed(2)}</span>
                    <span>Causal: ${cp.causal_influence.toFixed(2)}</span>
                    <span>Verified: ${cp.verification_passed ? 'Yes' : 'No'}</span>
                    <span>Tokens: ${cp.token_count}</span>
                </div>
            `;
            container.appendChild(card);
        });
    }

    const activeIds = new Set(activeCheckpoints.map(c => c.checkpoint_id));
    const pruned = allCheckpoints.filter(c => !activeIds.has(c.checkpoint_id));

    if (pruned.length === 0) {
        prunedContainer.innerHTML = `<div class="text-xs text-slate-500 italic">No contaminated turns pruned yet.</div>`;
    } else {
        prunedContainer.innerHTML = "";
        pruned.forEach(c => {
            const el = document.createElement("div");
            el.className = "p-2.5 rounded-lg checkpoint-pruned border border-rose-200 text-xs flex items-center justify-between";
            el.innerHTML = `
                <div class="flex items-center space-x-2">
                    <span class="text-rose-700 font-bold">Turn ${c.turn_index} Pruned:</span>
                    <span class="text-slate-700 font-mono">${escapeHtml(c.compact_summary)}</span>
                </div>
                <span class="text-rose-700 font-mono text-[11px]">-${c.token_count} tokens saved</span>
            `;
            prunedContainer.appendChild(el);
        });
    }

    renderMath();
}

async function loadResultsData() {
    try {
        const resp = await fetch("/api/results");
        if (!resp.ok) throw new Error(`Results API returned ${resp.status}`);
        const data = await resp.json();

        renderEvaluationStatus(data);
        renderKPIs(data);
        renderCrossStudyAndPhase3(data);
        renderBenchmarkTableAndChart(data);
        renderAblationTableAndChart(data);
        renderPhase6AndController(data);
        renderLimitations(data);
    } catch (err) {
        console.error("Error loading results data:", err);
        const status = document.getElementById("evaluationSnapshot");
        if (status) status.textContent = "Saved results could not be loaded. Start the local Python server via `.venv/bin/python -m frontend.server`.";
    }
}

function renderKPIs(data) {
    const baselines = data.baselines || data.phase9_baselines || [];
    const mathBaselines = data.math500_baselines || [];
    const ablations = data.ablations || data.phase9_ablations || [];
    const ctrl = data.controller_training || {};
    const val = ctrl.validation_metrics || data.phase8_controller_metrics || {};
    const splits = ctrl.split_counts || {};

    const fullK3 = ablations.find(x => x.ablation === "full_retrace_k3");
    const drMamr = baselines.find(x => x.method === "dr_mamr_restart");
    const mathHeuristic = mathBaselines.find(x => x.method === "heuristic");
    const mathDrMamr = mathBaselines.find(x => x.method === "dr_mamr_restart");
    const mathRema = mathBaselines.find(x => x.method === "rema");

    const kpiEl = document.getElementById("kpiStrip");
    if (!kpiEl) return;

    const card = (label, valStr, sub, accentClass = "box-slate", highlight = false) => `
        <div class="panel-box ${accentClass} rounded-xl p-4">
            <div class="text-[10px] font-mono uppercase tracking-wider text-slate-500">${escapeHtml(label)}</div>
            <div class="text-2xl font-bold font-mono mt-1.5 ${highlight ? "text-indigo-700" : "text-slate-900"}">${escapeHtml(valStr)}</div>
            <div class="text-[11px] text-slate-500 mt-1">${escapeHtml(sub)}</div>
        </div>
    `;

    kpiEl.innerHTML = [
        card("GSM8K Full ReTrace K=3", formatRate(fullK3?.pass_at_1_mean, 2), `± ${formatRate(fullK3?.pass_at_1_std, 2)} · ${formatNumber(fullK3?.avg_tokens_mean)} avg tok`, "box-indigo", true),
        card("GSM8K Dr. MAMR Restart", formatRate(drMamr?.pass_at_1_mean, 2), `± ${formatRate(drMamr?.pass_at_1_std, 2)} · ${formatNumber(drMamr?.avg_tokens_mean)} avg tok`, "box-blue"),
        card("MATH-500 Heuristic", formatRate(mathHeuristic?.pass_at_1_mean, 2), `± ${formatRate(mathHeuristic?.pass_at_1_std, 2)} · ${formatNumber(mathHeuristic?.rollback_count_mean)} rb / ${formatNumber(mathHeuristic?.full_restart_count_mean)} rst`, "box-indigo", true),
        card("MATH-500 Dr. MAMR", formatRate(mathDrMamr?.pass_at_1_mean, 2), `± ${formatRate(mathDrMamr?.pass_at_1_std, 2)} · ${formatNumber(mathDrMamr?.avg_tokens_mean)} avg tok`, "box-cyan"),
        card("MATH-500 ReMA", formatRate(mathRema?.pass_at_1_mean, 2), `± ${formatRate(mathRema?.pass_at_1_std, 2)} · ${formatNumber(mathRema?.avg_tokens_mean)} avg tok`, "box-emerald"),
        card("Dec 9 Controller Val F1", val.macro_f1 != null ? formatRate(val.macro_f1, 1) : "—", `${splits.train ?? 0}/${splits.validation ?? 0}/${splits.test ?? 0} split · 4 val classes`, "box-violet"),
    ].join("");
}

function renderCrossStudyAndPhase3(data) {
    const baselines = data.baselines || data.phase9_baselines || [];
    const mathBaselines = data.math500_baselines || [];
    const mathAblations = data.math500_ablations || [];
    const ablations = data.ablations || data.phase9_ablations || [];
    const basePaper = data.published_base_paper || {};
    const remaGsm = baselines.find(x => x.method === "rema");
    const drMamr = baselines.find(x => x.method === "dr_mamr_restart");
    const heuristic = baselines.find(x => x.method === "heuristic");
    const learnedGsm = baselines.find(x => x.method === "learned_controller");
    const fullK3 = ablations.find(x => x.ablation === "full_retrace_k3");
    const mathFullK3 = mathAblations.find(x => x.ablation === "full_retrace_k3");

    const mathRema = mathBaselines.find(x => x.method === "rema");
    const mathDrMamr = mathBaselines.find(x => x.method === "dr_mamr_restart");
    const mathHeuristic = mathBaselines.find(x => x.method === "heuristic");
    const mathLearned = mathBaselines.find(x => x.method === "learned_controller");
    const fmtCell = row => row ? `${formatRate(row.pass_at_1_mean, 2)} ± ${formatRate(row.pass_at_1_std, 2)}` : "Not synced";

    const crossBody = document.getElementById("crossStudyBody");
    if (crossBody) {
        const rows = [
            ...(basePaper.rows || []).map(r => ({
                name: `Base Paper · ${r.method}`,
                gsm: `${(Number(r.gsm8k) * 100).toFixed(2)}%`,
                math: `${(Number(r.math500) * 100).toFixed(2)}%`,
                scope: "Published Table 11 (RL-trained)",
                proposed: false,
            })),
            { name: "Local · ReMA-Style", gsm: fmtCell(remaGsm), math: fmtCell(mathRema), scope: "Frozen 3B · 25Q × 3 seeds", proposed: false },
            { name: "Local · Dr. MAMR-Style Restart", gsm: fmtCell(drMamr), math: fmtCell(mathDrMamr), scope: "Frozen 3B · 25Q × 3 seeds", proposed: false },
            { name: "Local · Heuristic Controller", gsm: fmtCell(heuristic), math: fmtCell(mathHeuristic), scope: "Frozen 3B · 25Q × 3 seeds", proposed: true },
            { name: "Local · Learned Controller", gsm: fmtCell(learnedGsm), math: fmtCell(mathLearned), scope: "GSM8K pre-retrain / MATH-500 Dec 9", proposed: true },
            { name: "Local · Full ReTrace K=3 (Ablation)", gsm: fmtCell(fullK3), math: mathFullK3 ? fmtCell(mathFullK3) : "Ablation running", scope: "Frozen 3B · 25Q × 3 seeds", proposed: true },
        ];
        crossBody.innerHTML = rows.map(r => `
            <tr class="${r.proposed ? "bg-indigo-50/50" : ""}">
                <td class="py-2 px-3 font-semibold ${r.proposed ? "text-indigo-700" : "text-slate-800"}">${escapeHtml(r.name)}</td>
                <td class="py-2 px-3 text-right font-mono">${escapeHtml(r.gsm)}</td>
                <td class="py-2 px-3 text-right font-mono">${escapeHtml(r.math)}</td>
                <td class="py-2 px-3 text-slate-600">${escapeHtml(r.scope)}</td>
            </tr>
        `).join("");
    }

    const p3Body = document.getElementById("phase3Body");
    if (p3Body) {
        p3Body.innerHTML = (data.phase3_pilots || []).map(p => `
            <tr>
                <td class="py-2 px-3 font-mono text-slate-700">${escapeHtml(p.file.replace("phase3_eval_", "").replace(".json", ""))}</td>
                <td class="py-2 px-3 text-right font-mono">${p.correct_answers ?? "—"}/${p.total_questions ?? "—"}</td>
                <td class="py-2 px-3 text-right font-mono">${p.accuracy_pct != null ? `${Number(p.accuracy_pct).toFixed(1)}%` : "—"}</td>
                <td class="py-2 px-3 text-right font-mono">${formatNumber(p.avg_tokens_per_q)}</td>
                <td class="py-2 px-3 text-slate-600">${escapeHtml(p.backend)}</td>
            </tr>
        `).join("");
    }

    const pairedEl = document.getElementById("pairedStatsGrid");
    if (pairedEl) {
        const cards = [];
        const gsmEntry = Object.entries(data.paired_tests || {})[0];
        if (gsmEntry) {
            const [, st] = gsmEntry;
            cards.push(`
                <div class="bg-slate-50 border border-slate-200 rounded-lg p-2.5">
                    <div class="text-[10px] font-mono uppercase text-slate-500">GSM8K Heuristic vs Restart (s0)</div>
                    <div class="text-xs font-mono font-semibold text-slate-800 mt-0.5">diff=${st.mean_diff_b_minus_a} · disc ${st.discordant_a0_b1} vs ${st.discordant_a1_b0}</div>
                </div>
            `);
        }
        const mathEntry = Object.entries(data.math500_paired_tests || {})[0];
        if (mathEntry) {
            const [, st] = mathEntry;
            cards.push(`
                <div class="bg-slate-50 border border-slate-200 rounded-lg p-2.5">
                    <div class="text-[10px] font-mono uppercase text-slate-500">MATH-500 Heuristic vs Restart (s0)</div>
                    <div class="text-xs font-mono font-semibold text-slate-800 mt-0.5">diff=+${st.mean_diff_b_minus_a} · disc ${st.discordant_a0_b1} vs ${st.discordant_a1_b0}</div>
                </div>
            `);
        }
        pairedEl.innerHTML = cards.join("");
    }
}

function renderMethodTableAndChart(rawRows, tbodyId, canvasId, existingChart, barColor) {
    const rows = [...(rawRows || [])].sort((a, b) => Number(b.pass_at_1_mean) - Number(a.pass_at_1_mean));
    const tbody = document.getElementById(tbodyId);
    if (!tbody) return existingChart;
    tbody.innerHTML = "";
    const labels = [];
    const scores = [];
    const tokens = [];

    rows.forEach((item) => {
        const method = item.method || "unknown";
        labels.push(formatMethodName(method));
        const score = Number(item.pass_at_1_mean);
        scores.push(Number.isFinite(score) ? score * 100 : 0);
        tokens.push(Number(item.avg_tokens_mean) || 0);

        const isProposed = method === "heuristic" || method === "learned_controller";
        const row = document.createElement("tr");
        row.className = isProposed ? "bg-indigo-50/50" : "";
        row.innerHTML = `
            <td class="py-2.5 px-4 font-semibold ${isProposed ? "text-indigo-700" : "text-slate-900"}">${escapeHtml(formatMethodName(method))}</td>
            <td class="py-2.5 px-4 text-right font-mono text-slate-800">${formatRate(item.pass_at_1_mean, 2)} ± ${formatRate(item.pass_at_1_std, 2)}</td>
            <td class="py-2.5 px-4 text-right font-mono text-emerald-700">${formatRate(item.recovery_success_rate_mean, 2)}</td>
            <td class="py-2.5 px-4 text-right font-mono">${formatNumber(item.avg_tokens_mean)}</td>
            <td class="py-2.5 px-4 text-right font-mono">${Number(item.discarded_token_ratio_mean || 0).toFixed(4)}</td>
            <td class="py-2.5 px-4 text-right font-mono">${formatNumber(item.full_restart_count_mean)} / ${formatNumber(item.rollback_count_mean)}</td>
        `;
        tbody.appendChild(row);
    });

    const canvas = document.getElementById(canvasId);
    if (!canvas) return existingChart;
    const ctx = canvas.getContext("2d");
    if (existingChart) existingChart.destroy();

    return new Chart(ctx, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [
                { label: "Pass@1 (%)", data: scores, backgroundColor: barColor, borderRadius: 5, yAxisID: "y" },
                { label: "Avg Tokens", data: tokens, backgroundColor: "#94a3b8", borderRadius: 5, yAxisID: "y1" },
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: "#334155", font: { size: 11 } } },
            },
            scales: {
                y: { min: 0, max: 100, position: "left", title: { display: true, text: "Pass@1 (%)", color: "#475569" }, ticks: { color: "#475569" }, grid: { color: "#e2e8f0" } },
                y1: { min: 0, position: "right", title: { display: true, text: "Avg Tokens", color: "#475569" }, ticks: { color: "#64748b" }, grid: { drawOnChartArea: false } },
                x: { ticks: { color: "#334155" }, grid: { display: false } }
            }
        }
    });
}

function renderBenchmarkTableAndChart(data) {
    math500ChartInstance = renderMethodTableAndChart(data.math500_baselines || [], "math500TableBody", "math500Chart", math500ChartInstance, "#2563eb");
    benchmarkChartInstance = renderMethodTableAndChart(data.phase9_baselines || data.baselines || [], "benchmarkTableBody", "benchmarkChart", benchmarkChartInstance, "#4f46e5");
}

function renderAblationPanel(rows, tbodyId, chartId, existingChart) {
    const ablations = [...(rows || [])].sort((a, b) => Number(b.pass_at_1_mean) - Number(a.pass_at_1_mean));
    const tbody = document.getElementById(tbodyId);
    if (!tbody) return existingChart;
    tbody.innerHTML = "";

    const labels = [];
    const passRates = [];
    const recoveryRates = [];
    ablations.forEach((ab) => {
        const name = ab.ablation || "unknown";
        const pass = Number(ab.pass_at_1_mean);
        const recovery = Number(ab.recovery_success_rate_mean);
        labels.push(formatMethodName(name));
        passRates.push(Number.isFinite(pass) ? pass * 100 : 0);
        recoveryRates.push(Number.isFinite(recovery) ? recovery * 100 : 0);

        const isFull = name === "full_retrace_k3";
        const row = document.createElement("tr");
        row.className = isFull ? "bg-indigo-50/50" : "";
        row.innerHTML = `
            <td class="py-2.5 px-4 font-semibold ${isFull ? "text-indigo-700" : "text-slate-900"}">${escapeHtml(formatMethodName(name))}</td>
            <td class="py-2.5 px-4 text-right font-mono text-slate-800">${formatRate(ab.pass_at_1_mean, 2)} ± ${formatRate(ab.pass_at_1_std, 2)}</td>
            <td class="py-2.5 px-4 text-right font-mono text-emerald-700">${formatRate(ab.recovery_success_rate_mean, 2)}</td>
            <td class="py-2.5 px-4 text-right font-mono">${formatNumber(ab.avg_tokens_mean)}</td>
            <td class="py-2.5 px-4 text-right font-mono">${Number(ab.discarded_token_ratio_mean || 0).toFixed(4)}</td>
            <td class="py-2.5 px-4 text-right font-mono">${formatRate(ab.invalid_rollback_rate_mean, 2)}</td>
        `;
        tbody.appendChild(row);
    });

    const ctx = document.getElementById(chartId).getContext("2d");
    if (existingChart) existingChart.destroy();

    return new Chart(ctx, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [
                { label: "Pass@1 (%)", data: passRates, backgroundColor: "#2563eb", borderRadius: 4 },
                { label: "Recovery Success (%)", data: recoveryRates, backgroundColor: "#059669", borderRadius: 4 },
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: "#334155", font: { size: 11 } } }
            },
            scales: {
                y: { min: 0, max: 100, ticks: { color: "#475569" }, grid: { color: "#e2e8f0" } },
                x: { ticks: { color: "#334155" }, grid: { display: false } }
            }
        }
    });
}

function renderAblationTableAndChart(data) {
    math500AblationChartInstance = renderAblationPanel(data.math500_ablations || [], "math500AblationTableBody", "math500AblationChart", math500AblationChartInstance);
    ablationChartInstance = renderAblationPanel(data.phase9_ablations || [], "ablationTableBody", "ablationChart", ablationChartInstance);
}

function renderPhase6AndController(data) {
    const p6 = data.phase6_collection || {};
    const entries = Object.entries(p6.action_counts || {}).sort((a, b) => b[1] - a[1]);
    const total = p6.total_events || 0;

    const p6Badge = document.getElementById("phase6Badge");
    if (p6Badge) p6Badge.textContent = `${total} events`;
    const p6Sub = document.getElementById("phase6Sub");
    if (p6Sub) p6Sub.textContent = `${total} events across ${p6.unique_trajectories || 0} trajectory IDs (${p6.source || "recovery_events.jsonl"})`;

    const p6Bars = document.getElementById("phase6Bars");
    if (p6Bars) {
        p6Bars.innerHTML = entries.map(([act, cnt]) => {
            const pctVal = total > 0 ? (cnt / total) * 100 : 0;
            return `<div class="grid grid-cols-[120px_1fr_76px] items-center gap-3 text-xs">
                <span class="text-slate-700 font-medium">${escapeHtml(formatMethodName(act))}</span>
                <div class="h-2.5 bg-slate-100 border border-slate-200 rounded-full overflow-hidden"><div class="h-full bg-indigo-600 rounded-full" style="width:${pctVal.toFixed(1)}%"></div></div>
                <span class="text-right font-mono text-slate-700">${cnt} (${pctVal.toFixed(1)}%)</span>
            </div>`;
        }).join("");
    }

    const p6Body = document.getElementById("phase6Body");
    if (p6Body) {
        p6Body.innerHTML = entries.map(([act, cnt]) => {
            const pctVal = total > 0 ? (cnt / total) * 100 : 0;
            return `<tr>
                <td class="py-2 px-3 font-medium text-slate-800">${escapeHtml(formatMethodName(act))}</td>
                <td class="py-2 px-3 text-right font-mono">${cnt}</td>
                <td class="py-2 px-3 text-right font-mono">${pctVal.toFixed(1)}%</td>
            </tr>`;
        }).join("");
    }

    const ctrl = data.controller_training || {};
    const val = ctrl.validation_metrics || data.phase8_controller_metrics || {};
    const splits = ctrl.split_counts || {};
    const dist = ctrl.class_distributions || {};

    const ctrlBadge = document.getElementById("ctrlBadge");
    if (ctrlBadge) ctrlBadge.textContent = `Val Macro-F1 ${Number(val.macro_f1 || 0).toFixed(2)} (n=${val.num_examples ?? 0})`;
    const ctrlSub = document.getElementById("ctrlSub");
    if (ctrlSub) ctrlSub.textContent = `MLP ${(ctrl.model_config?.hidden_dims || []).join("→")} · ${ctrl.total_examples ?? 0} total (${splits.train ?? 0}/${splits.validation ?? 0}/${splits.test ?? 0}) · best ep ${ctrl.best_epoch ?? "?"}/${ctrl.epochs_run ?? "?"}`;

    const ctrlBody = document.getElementById("ctrlBody");
    if (ctrlBody) {
        ctrlBody.innerHTML = Object.entries(val.per_class || {}).map(([cls, m]) => {
            const trC = (dist.train || {})[cls] ?? 0;
            const vaC = (dist.validation || {})[cls] ?? 0;
            const teC = (dist.test || {})[cls] ?? 0;
            return `<tr>
                <td class="py-2 px-3 font-medium text-slate-800">${escapeHtml(formatMethodName(cls))}</td>
                <td class="py-2 px-3 text-right font-mono">${Number(m.precision).toFixed(2)}</td>
                <td class="py-2 px-3 text-right font-mono">${Number(m.recall).toFixed(2)}</td>
                <td class="py-2 px-3 text-right font-mono">${Number(m.f1).toFixed(2)}</td>
                <td class="py-2 px-3 text-right font-mono">${trC} / ${vaC} / ${teC}</td>
            </tr>`;
        }).join("");
    }

    const curveBox = document.getElementById("ctrlCurveBox");
    const history = ctrl.training_history || [];
    if (curveBox && history.length) {
        const w = 500, h = 140, l = 32, r = 12, t = 12, b = 22;
        const x = i => l + (i / Math.max(1, history.length - 1)) * (w - l - r);
        const y = v => (h - b) - Math.max(0, Math.min(1, Number(v) || 0)) * (h - t - b);
        const poly = key => history.map((pt, i) => `${x(i).toFixed(1)},${y(pt[key]).toFixed(1)}`).join(" ");
        const bestIdx = history.findIndex(pt => pt.epoch === ctrl.best_epoch);
        const bx = bestIdx >= 0 ? x(bestIdx) : null;
        curveBox.innerHTML = `
            <div class="flex justify-between text-[11px] text-slate-600 mb-1">
                <strong>Training Curve (${history.length} epochs)</strong>
                <span class="font-mono"><span class="text-blue-600">● Train</span> · <span class="text-emerald-600">● Val Acc</span> · <span class="text-indigo-600">● Val F1</span></span>
            </div>
            <svg viewBox="0 0 ${w} ${h}" class="w-full h-auto block">
                <line x1="${l}" y1="${y(1)}" x2="${w - r}" y2="${y(1)}" stroke="#e2e8f0" stroke-dasharray="3 3"/>
                <line x1="${l}" y1="${y(0.5)}" x2="${w - r}" y2="${y(0.5)}" stroke="#e2e8f0" stroke-dasharray="3 3"/>
                <line x1="${l}" y1="${y(0)}" x2="${w - r}" y2="${y(0)}" stroke="#cbd5e1"/>
                <line x1="${l}" y1="${t}" x2="${l}" y2="${h - b}" stroke="#cbd5e1"/>
                ${bx !== null ? `<line x1="${bx.toFixed(1)}" y1="${t}" x2="${bx.toFixed(1)}" y2="${h - b}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="3 2"/><text x="${(bx + 4).toFixed(1)}" y="${t + 10}" font-size="9" fill="#dc2626">best ep ${ctrl.best_epoch}</text>` : ""}
                <polyline fill="none" stroke="#2563eb" stroke-width="2" points="${poly("train_accuracy")}"/>
                <polyline fill="none" stroke="#059669" stroke-width="2" points="${poly("val_accuracy")}"/>
                <polyline fill="none" stroke="#4f46e5" stroke-width="2" points="${poly("val_macro_f1")}"/>
            </svg>`;
    }

    const ctrlNote = document.getElementById("ctrlNote");
    if (ctrlNote) {
        ctrlNote.textContent = `Val loss ${Number(val.loss || 0).toFixed(4)} on ${ctrl.device || "cpu"} (Python ${ctrl.python_version || "?"}, PyTorch ${ctrl.torch_version || "?"}). ROLLBACK_1/2/3 have 0 validation/test examples, and the saved GSM8K Phase 9 run predates this Dec 9 retrain.`;
    }
}

function renderLimitations(data) {
    const el = document.getElementById("limitationsList");
    if (!el) return;
    el.innerHTML = (data.limitations || []).map(txt => `<li>${escapeHtml(txt)}</li>`).join("");
}

function renderEvaluationStatus(data) {
    const snapshot = data.evaluation_snapshot || {};
    const snapshotEl = document.getElementById("evaluationSnapshot");
    if (snapshotEl) {
        snapshotEl.innerHTML = `<strong>Evidence boundary:</strong> ${escapeHtml(snapshot.dataset || "Unknown dataset")} · ${escapeHtml(String(snapshot.questions_per_seed || "?"))} questions × ${escapeHtml(String((snapshot.seeds || []).length))} seeds · ${escapeHtml(snapshot.base_model || "Unknown model")} · Last saved: ${escapeHtml(snapshot.last_updated_local || "unknown")}. Saved GSM8K aggregates predate Dec 9 controller retraining.`;
    }
    const statusEl = document.getElementById("datasetStatus");
    if (!statusEl) return;
    statusEl.innerHTML = "";
    Object.entries(data.dataset_status || {}).forEach(([name, item]) => {
        const fullOk = item.status === "completed_snapshot";
        const mainOk = item.status === "main_completed_ablations_pending";
        const card = document.createElement("div");
        card.className = `panel-box ${fullOk || mainOk ? "box-emerald border-l-4 border-l-emerald-600" : "box-amber border-l-4 border-l-amber-600"} rounded-xl p-4 flex items-start justify-between gap-3`;
        const badgeCls = fullOk ? "bg-emerald-50 text-emerald-700 border-emerald-200" : (mainOk ? "bg-indigo-50 text-indigo-700 border-indigo-200" : "bg-amber-50 text-amber-700 border-amber-200");
        const badgeLbl = fullOk ? "Saved Results" : (mainOk ? "Main Saved · Ablations Running" : "In Progress");
        card.innerHTML = `
            <div>
                <div class="font-bold text-slate-900 text-sm">${escapeHtml(name)}</div>
                <div class="mt-1 text-xs text-slate-600">${escapeHtml(item.detail || item.evidence || "")}</div>
            </div>
            <span class="px-2.5 py-0.5 rounded-full text-[10px] font-mono font-semibold uppercase shrink-0 border ${badgeCls}">
                ${badgeLbl}
            </span>
        `;
        statusEl.appendChild(card);
    });
}

function formatRate(value, digits = 1) {
    const number = Number(value);
    return Number.isFinite(number) ? `${(number * 100).toFixed(digits)}%` : "—";
}

function formatNumber(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "—";
}

function formatMethodName(value) {
    return String(value || "").replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function renderMath() {
    if (window.renderMathInElement) {
        renderMathInElement(document.body, {
            delimiters: [
                { left: "$$", right: "$$", display: true },
                { left: "\\(", right: "\\)", display: false },
                { left: "\\[", right: "\\]", display: true }
            ],
            throwOnError: false
        });
    }
}

function escapeHtml(str) {
    if (!str) return "";
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
