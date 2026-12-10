const yen = (n) => `JPY ${Number(n).toLocaleString("en-US")}`;

const state = { cases: [], selected: null, detail: null, selection: 0, reviewing: false };

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

function showStatus(message = "", error = false) {
  const status = document.getElementById("review-status");
  status.textContent = message;
  status.hidden = !message;
  status.setAttribute("role", error ? "alert" : "status");
}

function resetResult() {
  document.getElementById("view-verdict").hidden = true;
  for (const id of ["stage", "compare", "scores", "verdict"]) {
    document.getElementById(id).hidden = true;
  }
}

function updateRunButton() {
  const button = document.getElementById("run");
  button.disabled = state.reviewing || !state.detail;
  button.textContent = state.reviewing ? "Review in progress…" : "Unseal a joint review";
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) { const detail = await res.json().catch(() => ({})); throw new Error(detail.detail || `Request failed (${res.status}). Please try again.`); }
  return res.json();
}

function pill(decision) {
  return `<span class="pill ${decision}">${decision.replaceAll("_", " ")}</span>`;
}

function renderCases() {
  const grid = document.getElementById("case-grid");
  grid.innerHTML = state.cases
    .map(
      (item) => `
      <button class="case-card ${state.selected === item.id ? "active" : ""}" data-id="${escapeHtml(item.id)}" aria-pressed="${state.selected === item.id}">
        <div class="meta">${escapeHtml(item.expected.replaceAll("_", " "))}</div>
        <h3>${escapeHtml(item.title)}</h3>
        <p>${escapeHtml(item.summary)}</p>
      </button>`
    )
    .join("");
  grid.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => selectCase(button.dataset.id));
  });
}

function streamBadge(item) {
  if (item.inputs_credit_target || item.institution_id === "harbor" || item.id === "harbor") {
    return "Inputs: Credit Target T + Reference R₀ + System Prompt S₀ · Receives reveal_to(0)";
  }
  if (item.inputs_reference_data) {
    return "Inputs: Reference Rᵢ + System Prompt Sᵢ ONLY (Never sees T or output)";
  }
  return "This file does not leave the vault.";
}

function renderVaults(files, query) {
  const root = document.getElementById("vaults");
  root.innerHTML = files
    .map(
      (file) => `
      <article class="vault">
        <div class="role">${escapeHtml(file.role)}</div>
        <h3>${escapeHtml(file.name)}</h3>
        <p>${escapeHtml(file.title)}</p>
        <div class="sub-label">Reference Data Rᵢ (Secret-shared by vault)</div>
        <pre class="doc">${escapeHtml(file.document)}</pre>
        ${file.structured_reference ? `<details><summary>Structured ledger used for this computation</summary><pre class="doc">${escapeHtml(JSON.stringify(file.structured_reference, null, 2))}</pre></details>` : ""}
        ${
          file.system_prompt
            ? `<div class="sub-label">Confidential System Prompt Sᵢ (Secret-shared by vault)</div>
               <pre class="doc sysprompt">${escapeHtml(file.system_prompt)}</pre>`
            : ""
        }
        <p class="meta">${escapeHtml(streamBadge(file))}</p>
      </article>`
    )
    .join("");
  document.getElementById("query-bar").hidden = false;
  document.getElementById("query-title").textContent = `${query.subject} · ${yen(query.facility_amount)}${query.horizon_months ? ` · ${query.horizon_months}-month horizon` : ""}`;
  document.getElementById("query-body").textContent = query.purpose;
}

function renderResult(data) {
  document.getElementById("view-verdict").hidden = false;
  const native = data.native;
  for (const id of ["stage", "compare", "scores", "verdict"]) document.getElementById(id).hidden = false;
  document.getElementById("parties").innerHTML = native.reference_encoders.map((party) => `
    <article class="party"><div class="meta">Native compute party ${party.party} · exit 0</div>
    <h3>${escapeHtml(party.owner)}</h3>
    <p>${party.party === 0 ? "Inputs target T, own policy S₀ and reference R₀; receives reveal_to(0)." : "Inputs own policy and reference only; target is not passed to this vault encoder; no revealed output."}</p>
    <p>Frozen Gemma encoded ${party.tokens} reference tokens and ${party.policy_tokens} policy tokens for this request. 14 currency inputs are integer JPY.</p></article>`).join("");
  document.getElementById("methods").innerHTML = `
    <article class="method"><h3>Each bank alone</h3><p>${escapeHtml(Object.entries(data.methods.solo.decisions).map(([k,v]) => `${k}: ${v.replaceAll("_", " ")}`).join(" · "))}</p></article>
    <article class="method"><h3>Plaintext reference · comparison only</h3><p>Exact accounting on pooled synthetic ledgers. This reference is not the source of the native verdict.</p><span class="pill ${escapeHtml(data.methods.plaintext_pool.decision)}">${escapeHtml(data.methods.plaintext_pool.label_text)}</span></article>
    <article class="method"><h3>Live Gemma 270M + native MPC</h3><p>Seven frozen-model forwards, secret policy/horizon alignment, learned fusion and integer-yen shortage comparisons ran for this request.</p><span class="pill winner ${escapeHtml(native.decision)}">${escapeHtml(data.authorized_output.label)}</span></article>`;
  const out = data.authorized_output;
  document.getElementById("verdict-label").textContent = out.label;
  document.getElementById("verdict-message").textContent = out.message;
  document.getElementById("verdict-logic").innerHTML = out.logic_flags.map(flag => `
    <div class="logic-flag ${flag.active ? "active" : "inactive"}"><span class="logic-bit">${flag.active ? "1 · ACTIVE" : "0 · INACTIVE"}</span><strong>${escapeHtml(flag.code)}</strong><span>${escapeHtml(flag.description)}</span></div>`).join("");
  document.getElementById("verdict-reasons").innerHTML = out.reason_text.map(line => `<li>${escapeHtml(line)}</li>`).join("");
  document.getElementById("verdict-local").textContent = out.local_explanation;
  document.getElementById("score-grid").innerHTML = `
    <article class="score"><h3>This request · live execution</h3>
      <p>Gemma encoding ${native.gemma_seconds.toFixed(3)} s · native MPC ${native.native_seconds.toFixed(3)} s · worker computation ${native.wall_seconds.toFixed(3)} s${native.browser_request_seconds !== undefined ? ` · browser request ${native.browser_request_seconds.toFixed(3)} s` : ""}.</p>
      <p>Native time includes protocol preprocessing. Worker computation includes model preparation, compilation and process startup. Browser request also includes evidence storage and network round trips. Traffic ${native.global_data_sent_mb.toFixed(3)} MB.</p>
      <p class="receipt">Run <code>${escapeHtml(native.run_id)}</code><br>Input <code>${escapeHtml(native.input_fingerprint)}</code><br>Receipt <code>${escapeHtml(native.receipt_sha256)}</code></p>
    </article>
    <article class="score"><h3>Frozen original Gemma 3 270M</h3><p>Seven model forwards executed for this request. No model training.</p><p class="receipt">Model revision <code>${escapeHtml(native.checkpoint_revision)}</code>${native.cloud_revision ? `<br>Cloud revision <code>${escapeHtml(native.cloud_revision)}</code>` : ""}</p><p>Native parties exited 0 / 0 / 0. Outputs on P₁/P₂: ${native.foreign_output_count}.</p></article>
    <article class="score"><h3>Exact currency · JPY</h3><p>Amounts are secret integers. Cash, reserves, scheduled movements and shortage comparisons retain every yen. Equality is not a shortage.</p><p>Neural continuous features use Q24; the funding flags are computed from integer amounts before quantization.</p><p>Matches the plaintext reference for this request: ${data.comparison_matches}.</p></article>`;
}

async function selectCase(id) {
  if (id === state.selected && state.detail) return;
  const selection = ++state.selection;
  state.selected = id;
  state.detail = null;
  renderCases();
  resetResult();
  document.getElementById("query-bar").hidden = true;
  document.getElementById("vaults").replaceChildren();
  updateRunButton();
  showStatus("Loading case…");
  try {
    const detail = await api(`/api/cases/${encodeURIComponent(id)}`);
    if (selection !== state.selection) return;
    state.detail = detail;
    renderVaults(detail.files, detail.query);
    showStatus(state.reviewing ? "The previous review is still running. You can review this case when it finishes." : "");
  } catch (error) {
    if (selection === state.selection) showStatus("Could not load this case. Select the case again to retry.", true);
  } finally {
    if (selection === state.selection) updateRunButton();
  }
}

async function runReview() {
  if (state.reviewing || !state.detail) return;
  const selection = state.selection;
  const caseId = state.selected;
  const startedAt = Date.now();
  state.reviewing = true;
  resetResult();
  updateRunButton();
  showStatus("Running frozen Gemma 270M and native MPC for this case… First use also prepares training-only projections; please keep this page open.");
  try {
    const data = await api("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case_id: caseId, inspector: false }),
    });
    if (selection !== state.selection) return;
    if (data.case_id !== caseId) throw new Error("The result did not match this case. Please try again.");
    if (data.native) data.native.browser_request_seconds = (Date.now() - startedAt) / 1000;
    renderResult(data);
    showStatus("Review complete for the selected case.");
  } catch (error) {
    if (selection === state.selection) showStatus(`Review could not finish. ${error.message}`, true);
  } finally {
    state.reviewing = false;
    updateRunButton();
    if (selection !== state.selection && state.detail) showStatus("Ready to review the selected case.");
  }
}

async function boot() {
  document.getElementById("run").addEventListener("click", runReview);
  updateRunButton();
  try {
    const payload = await api("/api/cases");
    state.cases = payload.cases;
    renderCases();
    if (!state.cases.length) {
      showStatus("No cases are available.");
      return;
    }
    await selectCase(state.cases[0].id);
  } catch (error) {
    showStatus("Could not load cases. Reload the page to retry.", true);
  }
}

boot();
