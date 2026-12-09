/**
 * ReTrace-MAMR Web Dashboard Frontend Application Logic
 */

let presetProblems = [];
let currentRollout = null;
let benchmarkChartInstance = null;
let ablationChartInstance = null;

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
        el.classList.remove("bg-slate-800", "text-white");
        el.classList.add("text-slate-400");
    });

    const activeView = document.getElementById(`view-${tabName}`);
    const activeBtn = document.getElementById(`tab-${tabName}`);
    if (activeView) activeView.classList.remove("hidden");
    if (activeBtn) {
        activeBtn.classList.add("bg-slate-800", "text-white");
        activeBtn.classList.remove("text-slate-400");
    }

    if (window.lucide) lucide.createIcons();
}

async function loadPresets() {
    try {
        const resp = await fetch("/api/benchmarks");
        presetProblems = await resp.json();

        const select = document.getElementById("presetSelect");
        select.innerHTML = "";
        presetProblems.forEach((p, idx) => {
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
        runBtn.innerHTML = `<i data-lucide="play" class="w-4 h-4 fill-white inline mr-1"></i> Execute Deliberation`;
        if (window.lucide) lucide.createIcons();
    }
}

function updateHUDMetrics(rollout) {
    const statusEl = document.getElementById("metricStatus");
    if (!rollout.ground_truth) {
        statusEl.innerHTML = `<span class="text-slate-300">Not scored (no answer key)</span>`;
    } else if (rollout.is_correct) {
        statusEl.innerHTML = `<span class="text-emerald-400 flex items-center space-x-1"><span>✓ Solved Correct</span></span>`;
    } else {
        statusEl.innerHTML = `<span class="text-rose-400 flex items-center space-x-1"><span>✗ Incorrect</span></span>`;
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

    rollout.trajectory.forEach((turn, idx) => {
        const turnDiv = document.createElement("div");
        turnDiv.className = "turn-enter bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4 shadow-lg";

        // Turn header with Action Badge
        let actionBadgeClass = "action-badge-continue";
        if (turn.action.startsWith("ROLLBACK")) actionBadgeClass = "action-badge-rollback";
        else if (turn.action === "FULL_RESTART") actionBadgeClass = "action-badge-restart";
        else if (turn.action === "FINISH") actionBadgeClass = "action-badge-finish";

        turnDiv.innerHTML = `
            <div class="flex items-center justify-between pb-3 border-b border-slate-800">
                <div class="flex items-center space-x-2">
                    <span class="w-6 h-6 rounded-full bg-slate-800 text-xs font-bold flex items-center justify-center text-slate-300">
                        ${turn.turn}
                    </span>
                    <span class="text-xs font-semibold text-slate-300">Dialogue Turn ${turn.turn}</span>
                </div>
                <div class="flex items-center space-x-2">
                    <span class="text-[11px] text-slate-400">Controller Action:</span>
                    <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-bold ${actionBadgeClass}">
                        ${turn.action}
                    </span>
                </div>
            </div>

            <!-- Meta-Thinker Bubble -->
            <div class="bg-blue-950/20 border border-blue-900/40 rounded-xl p-3.5 space-y-1.5">
                <div class="flex items-center space-x-2 text-xs font-semibold text-blue-400">
                    <i data-lucide="brain" class="w-3.5 h-3.5"></i>
                    <span>Meta-Thinking Agent Directive (m_${turn.turn})</span>
                </div>
                <div class="text-xs text-slate-200 leading-relaxed font-mono whitespace-pre-wrap">${escapeHtml(turn.meta_directive)}</div>
            </div>

            <!-- Reasoner Bubble -->
            <div class="bg-emerald-950/20 border border-emerald-900/40 rounded-xl p-3.5 space-y-1.5">
                <div class="flex items-center space-x-2 text-xs font-semibold text-emerald-400">
                    <i data-lucide="calculator" class="w-3.5 h-3.5"></i>
                    <span>Reasoning Agent Derivation (y_${turn.turn})</span>
                </div>
                <div class="text-xs text-slate-200 leading-relaxed font-mono whitespace-pre-wrap">${escapeHtml(turn.reasoner_output)}</div>
            </div>

            <!-- Deterministic Verifier Summary -->
            <div class="pt-2 flex flex-wrap items-center gap-2 text-[11px]">
                <span class="text-slate-400">Deterministic Checks:</span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.non_empty ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'}">
                    Non-Empty: ${turn.verification.flags.non_empty ? '✓' : '✗ Lazy'}
                </span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.balanced_delimiters ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'}">
                    Delimiters Balanced: ${turn.verification.flags.balanced_delimiters ? '✓' : '✗'}
                </span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.arithmetic_valid ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'}">
                    Arithmetic Sound: ${turn.verification.flags.arithmetic_valid ? '✓' : '✗ Flaw'}
                </span>
                <span class="px-2 py-0.5 rounded ${turn.verification.flags.no_obvious_contradiction ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' : 'bg-amber-500/10 text-amber-400 border border-amber-500/20'}">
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
        container.innerHTML = `
            <div class="col-span-3 text-center py-8 text-slate-500 border border-dashed border-slate-800 rounded-xl">
                No active checkpoints currently retained.
            </div>
        `;
    } else {
        container.innerHTML = "";
        activeCheckpoints.forEach((cp, idx) => {
            const card = document.createElement("div");
            card.className = "bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-2 checkpoint-active shadow";
            
            const vScore = cp.verification_passed ? "1.0" : "0.0";
            // S_k = 0.25*c + 0.35*C + 0.30*V - 0.10*D
            const sK = (0.25 * cp.confidence + 0.35 * cp.causal_influence + 0.30 * (cp.verification_passed ? 1.0 : 0.0) - 0.10 * cp.disagreement_score).toFixed(3);

            card.innerHTML = `
                <div class="flex items-center justify-between">
                    <span class="text-xs font-bold text-purple-300">Checkpoint #${idx + 1} (Turn ${cp.turn_index})</span>
                    <span class="text-[11px] font-mono px-2 py-0.5 bg-purple-500/20 text-purple-300 rounded font-semibold">
                        S_${idx+1} = ${sK}
                    </span>
                </div>
                <div class="text-xs text-slate-300 font-mono line-clamp-2">${escapeHtml(cp.compact_summary)}</div>
                ${cp.extracted_answer ? `<div class="text-xs text-emerald-400 font-mono">Belief: \\boxed{${cp.extracted_answer}}</div>` : ''}
                <div class="pt-2 border-t border-slate-800/80 text-[10px] text-slate-400 grid grid-cols-2 gap-1 font-mono">
                    <span>Conf: ${cp.confidence.toFixed(2)}</span>
                    <span>Causal: ${cp.causal_influence.toFixed(2)}</span>
                    <span>Verified: ${cp.verification_passed ? 'Yes' : 'No'}</span>
                    <span>Tokens: ${cp.token_count}</span>
                </div>
            `;
            container.appendChild(card);
        });
    }

    // Render pruned suffixes
    const activeIds = new Set(activeCheckpoints.map(c => c.checkpoint_id));
    const pruned = allCheckpoints.filter(c => !activeIds.has(c.checkpoint_id));

    if (pruned.length === 0) {
        prunedContainer.innerHTML = `<div class="text-xs text-slate-500 italic">No contaminated turns pruned yet.</div>`;
    } else {
        prunedContainer.innerHTML = "";
        pruned.forEach(c => {
            const el = document.createElement("div");
            el.className = "p-2.5 rounded-lg checkpoint-pruned border border-rose-900/50 text-xs flex items-center justify-between";
            el.innerHTML = `
                <div class="flex items-center space-x-2">
                    <span class="text-rose-400 font-bold">Turn ${c.turn_index} Pruned:</span>
                    <span class="text-slate-300 font-mono">${escapeHtml(c.compact_summary)}</span>
                </div>
                <span class="text-rose-400 font-mono text-[11px]">-${c.token_count} tokens saved</span>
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

        renderBenchmarkTableAndChart(data);
        renderAblationTableAndChart(data);
        renderEvaluationStatus(data);
    } catch (err) {
        console.error("Error loading results data:", err);
        const status = document.getElementById("evaluationSnapshot");
        if (status) status.textContent = "Saved results could not be loaded. Start the local Python server or use the deployed read-only results page.";
    }
}

function renderBenchmarkTableAndChart(data) {
    const rows = data.phase9_baselines || [];
    const tbody = document.getElementById("benchmarkTableBody");
    tbody.innerHTML = "";
    const labels = [];
    const scores = [];
    rows.forEach((item) => {
        const method = item.method || "unknown";
        labels.push(formatMethodName(method));
        const score = Number(item.pass_at_1_mean);
        scores.push(Number.isFinite(score) ? score * 100 : 0);
        const row = document.createElement("tr");
        row.className = method === "heuristic" || method === "learned_controller" ? "bg-slate-950/40" : "";
        row.innerHTML = `
            <td class="py-2.5 px-4 font-semibold text-slate-200">${escapeHtml(formatMethodName(method))}</td>
            <td class="py-2.5 px-4 font-mono text-purple-300">${formatRate(item.pass_at_1_mean)} ± ${formatRate(item.pass_at_1_std)}</td>
            <td class="py-2.5 px-4 font-mono text-emerald-300">${formatRate(item.recovery_success_rate_mean)}</td>
            <td class="py-2.5 px-4 font-mono">${formatNumber(item.avg_tokens_mean)}</td>
            <td class="py-2.5 px-4 font-mono">${formatNumber(item.discarded_token_ratio_mean)}</td>
            <td class="py-2.5 px-4 font-mono">${formatNumber(item.full_restart_count_mean)} / ${formatNumber(item.rollback_count_mean)}</td>
        `;
        tbody.appendChild(row);
    });

    const ctx = document.getElementById("benchmarkChart").getContext("2d");
    if (benchmarkChartInstance) benchmarkChartInstance.destroy();

    benchmarkChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [
                { label: "Measured Pass@1 (%)", data: scores, backgroundColor: "#8b5cf6", borderRadius: 5 },
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: "#94a3b8", font: { size: 11 } } },
            },
            scales: {
                y: { min: 0, max: 100, title: { display: true, text: "Pass@1 (%)", color: "#94a3b8" }, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
                x: { ticks: { color: "#94a3b8" }, grid: { display: false } }
            }
        }
    });
}

function renderAblationTableAndChart(data) {
    const ablations = data.phase9_ablations || [];
    const tbody = document.getElementById("ablationTableBody");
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

        const row = document.createElement("tr");
        row.innerHTML = `
            <td class="py-2.5 px-4 font-semibold text-slate-200">${escapeHtml(formatMethodName(name))}</td>
            <td class="py-2.5 px-4 font-mono text-purple-300">${formatRate(ab.pass_at_1_mean)} ± ${formatRate(ab.pass_at_1_std)}</td>
            <td class="py-2.5 px-4 font-mono text-emerald-300">${formatRate(ab.recovery_success_rate_mean)}</td>
            <td class="py-2.5 px-4 font-mono">${formatNumber(ab.avg_tokens_mean)}</td>
            <td class="py-2.5 px-4 font-mono">${formatNumber(ab.discarded_token_ratio_mean)}</td>
            <td class="py-2.5 px-4 font-mono">${formatRate(ab.invalid_rollback_rate_mean)}</td>
        `;
        tbody.appendChild(row);
    });

    const ctx = document.getElementById("ablationChart").getContext("2d");
    if (ablationChartInstance) ablationChartInstance.destroy();

    ablationChartInstance = new Chart(ctx, {
        type: "line",
        data: {
            labels: labels,
            datasets: [
                { label: "Pass@1 (%)", data: passRates, borderColor: "#8b5cf6", backgroundColor: "rgba(139, 92, 246, 0.2)", tension: 0.3, fill: true },
                { label: "Recovery Success Rate (%)", data: recoveryRates, borderColor: "#10b981", backgroundColor: "transparent", borderDash: [5, 5] },
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: "#94a3b8", font: { size: 11 } } }
            },
            scales: {
                y: { min: 0, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
                x: { ticks: { color: "#94a3b8" }, grid: { display: false } }
            }
        }
    });
}

function renderEvaluationStatus(data) {
    const snapshot = data.evaluation_snapshot || {};
    const snapshotEl = document.getElementById("evaluationSnapshot");
    if (snapshotEl) {
        snapshotEl.innerHTML = `<strong>Measured snapshot:</strong> ${escapeHtml(snapshot.dataset || "Unknown dataset")} · ${escapeHtml(String(snapshot.questions_per_seed || "?"))} questions × ${escapeHtml(String((snapshot.seeds || []).length))} seeds · ${escapeHtml(snapshot.base_model || "Unknown model")} · Last saved: ${escapeHtml(snapshot.last_updated_local || "unknown")}<br><span class="text-xs text-blue-200">${escapeHtml(snapshot.source || "")}</span>`;
    }
    const statusEl = document.getElementById("datasetStatus");
    if (!statusEl) return;
    statusEl.innerHTML = "";
    Object.entries(data.dataset_status || {}).forEach(([name, item]) => {
        const completed = item.status === "completed_snapshot";
        const card = document.createElement("div");
        card.className = `rounded-xl border p-3 ${completed ? "border-emerald-500/30 bg-emerald-500/10" : "border-amber-500/30 bg-amber-500/10"}`;
        card.innerHTML = `<div class="font-semibold ${completed ? "text-emerald-200" : "text-amber-200"}">${escapeHtml(name)} · ${completed ? "Saved results" : "In progress (reported)"}</div><div class="mt-1 text-xs text-slate-300">${escapeHtml(item.evidence || "")}</div>`;
        statusEl.appendChild(card);
    });
}

function formatRate(value) {
    const number = Number(value);
    return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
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

