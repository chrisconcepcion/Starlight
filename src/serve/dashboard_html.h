#pragma once

#include <string_view>

namespace starlight::serve {

inline constexpr std::string_view kDashboardHtml = R"html(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Starlight Dashboard</title>
<style>
:root {
  --bg-main: #0b0f17;
  --bg-card: #151d2e;
  --bg-card-hover: #1e293b;
  --bg-input: #0e1626;
  --border: #24344d;
  --border-focus: #38bdf8;
  --text: #f1f5f9;
  --text-muted: #94a3b8;
  --accent: #38bdf8;
  --accent-hover: #0284c7;
  --success: #10b981;
  --warning: #f59e0b;
  --danger: #ef4444;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
  --font-sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: var(--bg-main);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 13px;
  line-height: 1.5;
  padding: 16px 24px;
}
header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
}
.brand h1 {
  font-size: 18px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #fff;
}
.brand-badge {
  background: rgba(56, 189, 248, 0.15);
  color: var(--accent);
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 9999px;
  text-transform: uppercase;
}
.stats-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
}
.stat-pill {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 10px;
  display: flex;
  gap: 6px;
  align-items: center;
}
.stat-label { color: var(--text-muted); font-size: 11px; }
.stat-val { font-family: var(--font-mono); font-weight: 600; }
.header-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}
button {
  background: var(--accent);
  color: #0f172a;
  border: none;
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease;
}
button:hover { background: var(--accent-hover); color: #fff; }
button.secondary {
  background: var(--bg-card);
  color: var(--text);
  border: 1px solid var(--border);
}
button.secondary:hover { background: var(--bg-card-hover); border-color: var(--border-focus); }
button.danger { background: rgba(239, 68, 68, 0.2); color: var(--danger); border: 1px solid var(--danger); }
button.danger:hover { background: var(--danger); color: #fff; }
button.sm { padding: 3px 8px; font-size: 11px; }
.nav-tabs {
  display: flex;
  gap: 8px;
  margin-bottom: 16px;
  border-bottom: 1px solid var(--border);
}
.tab-btn {
  background: transparent;
  color: var(--text-muted);
  border: none;
  border-bottom: 2px solid transparent;
  border-radius: 0;
  padding: 8px 16px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
.tab-btn:hover { color: var(--text); background: transparent; }
.tab-btn.active {
  color: var(--accent);
  border-bottom-color: var(--accent);
  background: transparent;
}
.view-panel { display: none; }
.view-panel.active { display: block; }
.toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}
.toolbar-group {
  display: flex;
  align-items: center;
  gap: 8px;
}
input[type="text"], input[type="password"], select {
  background: var(--bg-input);
  border: 1px solid var(--border);
  border-radius: 6px;
  color: var(--text);
  padding: 6px 10px;
  font-size: 12px;
  outline: none;
}
input[type="text"]:focus, input[type="password"]:focus, select:focus {
  border-color: var(--border-focus);
}
.table-container {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow-x: auto;
  max-height: calc(100vh - 230px);
}
table {
  width: 100%;
  border-collapse: collapse;
  white-space: nowrap;
  font-size: 12px;
}
th {
  background: var(--bg-input);
  color: var(--text-muted);
  font-weight: 600;
  text-align: left;
  padding: 8px 12px;
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 1;
}
td {
  padding: 8px 12px;
  border-bottom: 1px solid var(--border);
  font-family: var(--font-sans);
}
tr:last-child td { border-bottom: none; }
tr:hover td { background: var(--bg-card-hover); }
.mono { font-family: var(--font-mono); }
.preview-cell {
  max-width: 260px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  cursor: pointer;
  color: #cbd5e1;
}
.preview-cell:hover { color: var(--accent); text-decoration: underline; }
.badge {
  display: inline-block;
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 600;
  text-transform: uppercase;
}
.badge-ok { background: rgba(16, 185, 129, 0.15); color: var(--success); }
.badge-error { background: rgba(239, 68, 68, 0.15); color: var(--danger); cursor: pointer; }
.badge-rejected { background: rgba(245, 158, 11, 0.15); color: var(--warning); cursor: pointer; }
.badge-running { background: rgba(56, 189, 248, 0.15); color: var(--accent); }
.banner {
  padding: 10px 14px;
  border-radius: 6px;
  margin-bottom: 16px;
  display: none;
  font-weight: 500;
}
.banner-warn { background: rgba(245, 158, 11, 0.15); border: 1px solid var(--warning); color: #fde68a; }
.banner-info { background: rgba(56, 189, 248, 0.15); border: 1px solid var(--accent); color: #bae6fd; }
.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 16px;
  margin-bottom: 16px;
}
.card h2 { font-size: 14px; margin-bottom: 12px; }
.form-row { display: flex; gap: 8px; align-items: center; max-width: 480px; }
.modal-overlay {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.7);
  display: none;
  align-items: center;
  justify-content: center;
  z-index: 100;
}
.modal-overlay.active { display: flex; }
.modal-box {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 20px;
  width: 90%;
  max-width: 600px;
  max-height: 85vh;
  display: flex;
  flex-direction: column;
}
.modal-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 14px;
}
.modal-body {
  overflow-y: auto;
  flex: 1;
  font-family: var(--font-mono);
  font-size: 12px;
  background: var(--bg-input);
  padding: 12px;
  border-radius: 6px;
  white-space: pre-wrap;
  word-break: break-word;
}
.modal-footer {
  margin-top: 14px;
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}
.secret-alert {
  background: rgba(16, 185, 129, 0.1);
  border: 1px solid var(--success);
  border-radius: 6px;
  padding: 12px;
  margin-top: 12px;
}
.secret-box {
  background: var(--bg-input);
  padding: 8px 12px;
  border-radius: 4px;
  font-family: var(--font-mono);
  font-weight: 600;
  color: var(--accent);
  margin: 8px 0;
  word-break: break-all;
}
</style>
</head>
<body>

<header>
  <div class="brand">
    <h1>Starlight</h1>
    <span class="brand-badge">Serving</span>
  </div>
  <div class="stats-bar">
    <div class="stat-pill"><span class="stat-label">Model</span><span class="stat-val" id="st-model">loading...</span></div>
    <div class="stat-pill"><span class="stat-label">Host</span><span class="stat-val" id="st-host">--:--</span></div>
    <div class="stat-pill"><span class="stat-label">Uptime</span><span class="stat-val" id="st-uptime">0s</span></div>
    <div class="stat-pill"><span class="stat-label">KV Capacity</span><span class="stat-val" id="st-kv">--</span></div>
    <div class="stat-pill"><span class="stat-label">History</span><span class="stat-val" id="st-history">0/0</span></div>
  </div>
  <div class="header-actions">
    <button class="secondary sm" id="btn-api-key" onclick="openKeyModal()">Auth: <span id="key-badge">None</span></button>
  </div>
</header>

<div id="banner-loading" class="banner banner-info">
  Server is loading the model. Generation endpoints and live data will be active once loading completes.
</div>
<div id="banner-auth-error" class="banner banner-warn">
  API key is missing or unauthorized. Click "Auth" in the top right to configure your Bearer token.
</div>

<div class="nav-tabs">
  <button class="tab-btn active" onclick="switchTab('requests')">Requests</button>
  <button class="tab-btn" onclick="switchTab('keys')">API Keys</button>
</div>

<!-- Requests View -->
<div id="view-requests" class="view-panel active">
  <div class="toolbar">
    <div class="toolbar-group">
      <input type="text" id="search-input" placeholder="Search prompt, key, error..." oninput="renderRequests()">
      <select id="filter-status" onchange="renderRequests()">
        <option value="">All Statuses</option>
        <option value="ok">OK</option>
        <option value="running">Running</option>
        <option value="error">Error</option>
        <option value="rejected">Rejected</option>
      </select>
    </div>
    <div class="toolbar-group">
      <label style="display:flex; align-items:center; gap:6px; font-size:12px; cursor:pointer;">
        <input type="checkbox" id="auto-refresh" checked> Auto-refresh (2s)
      </label>
      <button class="secondary sm" onclick="fetchData()">Refresh Now</button>
      <button class="secondary sm" onclick="clearLocalHistory()">Clear View</button>
    </div>
  </div>

  <div class="table-container">
    <table>
      <thead>
        <tr>
          <th>Time</th>
          <th>Key</th>
          <th>Proto</th>
          <th>Prompt Preview</th>
          <th>Response Preview</th>
          <th>P-Tok</th>
          <th>C-Tok</th>
          <th>Prefill t/s</th>
          <th>Decode t/s</th>
          <th>TTFT</th>
          <th>Total</th>
          <th>Finish</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody id="requests-tbody">
        <tr><td colspan="13" style="text-align:center; color:var(--text-muted); padding:30px;">No requests recorded yet.</td></tr>
      </tbody>
    </table>
  </div>
</div>

<!-- Keys View -->
<div id="view-keys" class="view-panel">
  <div class="card">
    <h2>Create Named API Key</h2>
    <div class="form-row">
      <input type="text" id="new-key-name" placeholder="Key name (e.g. agent-1, frontend)" style="flex:1;">
      <button onclick="createKey()">Generate Key</button>
    </div>
    <div id="new-key-alert" class="secret-alert" style="display:none;">
      <strong>API Key Created Successfully:</strong>
      <div class="secret-box" id="new-key-secret"></div>
      <div style="display:flex; gap:8px; align-items:center;">
        <button class="sm" onclick="copySecret()">Copy Key</button>
        <span style="font-size:11px; color:var(--danger); font-weight:600;">Save this secret now! It will never be shown again.</span>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Active & Revoked Keys</h2>
    <div id="keys-warning" style="display:none; color:var(--warning); margin-bottom:10px; font-size:12px;"></div>
    <div class="table-container">
      <table>
        <thead>
          <tr>
            <th>Name</th>
            <th>Key Prefix</th>
            <th>Created</th>
            <th>Last Used</th>
            <th>Requests</th>
            <th>Status</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody id="keys-tbody">
          <tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:20px;">No keys found.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<!-- Key Modal -->
<div id="modal-key" class="modal-overlay">
  <div class="modal-box" style="max-width:440px;">
    <div class="modal-header">
      <h3 style="font-size:15px;">Dashboard Authentication</h3>
      <button class="secondary sm" onclick="closeKeyModal()">✕</button>
    </div>
    <div style="font-size:12px; color:var(--text-muted); margin-bottom:12px;">
      Enter the Master API Key (or a stored key) to authenticate dashboard requests.
    </div>
    <input type="password" id="input-api-key" placeholder="starlight_... or master key" style="width:100%; margin-bottom:14px;">
    <div class="modal-footer">
      <button class="secondary" onclick="clearApiKey()">Clear</button>
      <button onclick="saveApiKey()">Save Key</button>
    </div>
  </div>
</div>

<!-- Text Detail Modal -->
<div id="modal-detail" class="modal-overlay">
  <div class="modal-box">
    <div class="modal-header">
      <h3 id="modal-detail-title">Detail</h3>
      <button class="secondary sm" onclick="closeDetailModal()">✕</button>
    </div>
    <div class="modal-body" id="modal-detail-body"></div>
    <div class="modal-footer">
      <button class="secondary sm" onclick="copyDetailText()">Copy Text</button>
      <button class="sm" onclick="closeDetailModal()">Close</button>
    </div>
  </div>
</div>

<script>
let entriesMap = new Map();
let lastCursor = 0;
let currentTab = 'requests';
let activeSecret = '';

function getApiKey() {
  return localStorage.getItem('starlight_dashboard_key') || '';
}

function updateKeyBadge() {
  const k = getApiKey();
  const el = document.getElementById('key-badge');
  if (!k) {
    el.textContent = 'None';
    el.style.color = 'var(--warning)';
  } else {
    el.textContent = k.startsWith('starlight_') ? k.substring(0, 10) + '…' : 'Set';
    el.style.color = 'var(--success)';
  }
}

function openKeyModal() {
  document.getElementById('input-api-key').value = getApiKey();
  document.getElementById('modal-key').classList.add('active');
}
function closeKeyModal() {
  document.getElementById('modal-key').classList.remove('active');
}
function saveApiKey() {
  const val = document.getElementById('input-api-key').value.trim();
  if (val) {
    localStorage.setItem('starlight_dashboard_key', val);
  } else {
    localStorage.removeItem('starlight_dashboard_key');
  }
  updateKeyBadge();
  closeKeyModal();
  fetchData();
  if (currentTab === 'keys') fetchKeys();
}
function clearApiKey() {
  localStorage.removeItem('starlight_dashboard_key');
  document.getElementById('input-api-key').value = '';
  updateKeyBadge();
  closeKeyModal();
  fetchData();
}

function authHeaders() {
  const k = getApiKey();
  return k ? { 'Authorization': 'Bearer ' + k } : {};
}

function formatUptime(secs) {
  if (!secs) return '0s';
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const s = secs % 60;
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

function formatBytes(bytes) {
  if (!bytes) return '0 B';
  const mib = bytes / (1024 * 1024);
  return mib >= 1 ? `${mib.toFixed(1)} MiB` : `${(bytes / 1024).toFixed(1)} KiB`;
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.view-panel').forEach(p => p.classList.remove('active'));
  if (tab === 'requests') {
    document.querySelector('.nav-tabs button:nth-child(1)').classList.add('active');
    document.getElementById('view-requests').classList.add('active');
  } else {
    document.querySelector('.nav-tabs button:nth-child(2)').classList.add('active');
    document.getElementById('view-keys').classList.add('active');
    fetchKeys();
  }
}

async function fetchData() {
  try {
    const summaryRes = await fetch('/v1/dashboard/summary', { headers: authHeaders() });
    if (summaryRes.status === 401) {
      document.getElementById('banner-auth-error').style.display = 'block';
    } else {
      document.getElementById('banner-auth-error').style.display = 'none';
    }
    if (summaryRes.status === 503) {
      document.getElementById('banner-loading').style.display = 'block';
    } else if (summaryRes.ok) {
      document.getElementById('banner-loading').style.display = 'none';
      const sum = await summaryRes.json();
      document.getElementById('st-model').textContent = sum.model || 'none';
      document.getElementById('st-host').textContent = (sum.host || '127.0.0.1') + ':' + (sum.port || 8080);
      document.getElementById('st-uptime').textContent = formatUptime(sum.uptime_seconds);
      document.getElementById('st-kv').textContent = (sum.kv_capacity || 0).toLocaleString() + ' tok';
      document.getElementById('st-history').textContent = `${sum.history_count || 0}/${sum.history_max_entries || 0} (${formatBytes(sum.history_bytes)})`;
    }

    const entriesUrl = lastCursor > 0 ? `/v1/dashboard/entries?cursor=${lastCursor}&limit=200` : `/v1/dashboard/entries?limit=200`;
    const entriesRes = await fetch(entriesUrl, { headers: authHeaders() });
    if (entriesRes.ok) {
      const data = await entriesRes.json();
      if (data.cursor) {
        lastCursor = data.cursor;
      }
      if (Array.isArray(data.entries)) {
        for (const entry of data.entries) {
          entriesMap.set(entry.id, entry);
        }
        renderRequests();
      }
    }
  } catch (err) {
    console.error('fetch error:', err);
  }
}

function clearLocalHistory() {
  entriesMap.clear();
  lastCursor = 0;
  renderRequests();
}

function renderRequests() {
  const tbody = document.getElementById('requests-tbody');
  const filter = document.getElementById('filter-status').value.toLowerCase();
  const search = document.getElementById('search-input').value.toLowerCase();

  const entries = Array.from(entriesMap.values()).reverse();
  const filtered = entries.filter(e => {
    if (filter && e.status !== filter) return false;
    if (search) {
      const str = `${e.key_name} ${e.prompt_preview} ${e.response_preview} ${e.error_message}`.toLowerCase();
      if (!str.includes(search)) return false;
    }
    return true;
  });

  if (filtered.length === 0) {
    tbody.innerHTML = '<tr><td colspan="13" style="text-align:center; color:var(--text-muted); padding:30px;">No matching requests.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered.map(e => {
    const timeStr = new Date(e.timestamp_ms).toLocaleTimeString();
    let badgeClass = 'badge-ok';
    if (e.status === 'running') badgeClass = 'badge-running';
    else if (e.status === 'error') badgeClass = 'badge-error';
    else if (e.status === 'rejected') badgeClass = 'badge-rejected';

    const statusHtml = (e.status === 'error' || e.status === 'rejected')
      ? `<span class="badge ${badgeClass}" onclick="showDetail('Error Detail', ${escapeAttr(e.error_message)})">${e.status}</span>`
      : `<span class="badge ${badgeClass}">${e.status}</span>`;

    return `<tr>
      <td class="mono">${timeStr}</td>
      <td><strong>${escapeHtml(e.key_name || '(none)')}</strong></td>
      <td class="mono">${escapeHtml(e.protocol)}</td>
      <td class="preview-cell" onclick="showDetail('Original Prompt Preview', ${escapeAttr(e.prompt_preview)})">${escapeHtml(e.prompt_preview || '-')}</td>
      <td class="preview-cell" onclick="showDetail('Response Preview', ${escapeAttr(e.response_preview)})">${escapeHtml(e.response_preview || '-')}</td>
      <td class="mono">${e.prompt_tokens}</td>
      <td class="mono">${e.completion_tokens}</td>
      <td class="mono">${e.prefill_tok_s ? e.prefill_tok_s.toFixed(1) : '-'}</td>
      <td class="mono">${e.decode_tok_s ? e.decode_tok_s.toFixed(1) : '-'}</td>
      <td class="mono">${e.ttft_seconds ? e.ttft_seconds.toFixed(3) : '-'}</td>
      <td class="mono">${e.total_seconds ? e.total_seconds.toFixed(3) : '-'}</td>
      <td class="mono">${escapeHtml(e.finish_reason || '-')}</td>
      <td>${statusHtml}</td>
    </tr>`;
  }).join('');
}

async function fetchKeys() {
  const tbody = document.getElementById('keys-tbody');
  const warn = document.getElementById('keys-warning');
  warn.style.display = 'none';

  try {
    const res = await fetch('/v1/keys', { headers: authHeaders() });
    if (res.status === 403) {
      warn.textContent = 'Key management requires the Master API Key. Authenticate with the master key to view and manage keys.';
      warn.style.display = 'block';
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:20px;">Permission denied (master key required).</td></tr>';
      return;
    }
    if (res.status === 400) {
      warn.textContent = 'Key management is disabled (start server with --api-keys-file to enable).';
      warn.style.display = 'block';
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:20px;">Key storage not configured.</td></tr>';
      return;
    }
    if (!res.ok) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:20px;">Error loading keys.</td></tr>';
      return;
    }
    const data = await res.json();
    const keys = data.keys || [];
    if (keys.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color:var(--text-muted); padding:20px;">No stored keys present.</td></tr>';
      return;
    }

    tbody.innerHTML = keys.map(k => {
      const createdStr = k.created_ms ? new Date(k.created_ms).toLocaleString() : '-';
      const usedStr = k.last_used_ms ? new Date(k.last_used_ms).toLocaleString() : 'Never';
      const statusBadge = k.revoked
        ? `<span class="badge badge-error">Revoked</span>`
        : `<span class="badge badge-ok">Active</span>`;
      const actionBtn = k.revoked
        ? `<span style="color:var(--text-muted); font-size:11px;">-</span>`
        : `<button class="danger sm" onclick="revokeKey('${k.id}', '${escapeAttr(k.name)}')">Revoke</button>`;

      return `<tr>
        <td><strong>${escapeHtml(k.name)}</strong></td>
        <td class="mono">${escapeHtml(k.prefix)}…</td>
        <td>${createdStr}</td>
        <td>${usedStr}</td>
        <td class="mono">${k.request_count || 0}</td>
        <td>${statusBadge}</td>
        <td>${actionBtn}</td>
      </tr>`;
    }).join('');
  } catch (err) {
    console.error('fetch keys error:', err);
  }
}

async function createKey() {
  const nameInput = document.getElementById('new-key-name');
  const name = nameInput.value.trim();
  if (!name) {
    alert('Please provide a key name.');
    return;
  }
  try {
    const res = await fetch('/v1/keys', {
      method: 'POST',
      headers: { ...authHeaders(), 'Content-Type': 'application/json' },
      body: JSON.stringify({ name })
    });
    if (res.status === 403) {
      alert('Forbidden: Master key required to create keys.');
      return;
    }
    if (!res.ok) {
      const err = await res.json();
      alert('Error: ' + (err.error?.message || 'Failed to create key'));
      return;
    }
    const data = await res.json();
    nameInput.value = '';
    activeSecret = data.secret;
    document.getElementById('new-key-secret').textContent = data.secret;
    document.getElementById('new-key-alert').style.display = 'block';
    fetchKeys();
  } catch (err) {
    alert('Failed to connect to server: ' + err);
  }
}

function copySecret() {
  if (activeSecret) {
    navigator.clipboard.writeText(activeSecret).then(() => {
      alert('API Key secret copied to clipboard!');
    });
  }
}

async function revokeKey(id, name) {
  if (!confirm(`Are you sure you want to revoke API key "${name}"? This action cannot be undone.`)) {
    return;
  }
  try {
    const res = await fetch(`/v1/keys/${id}`, {
      method: 'DELETE',
      headers: authHeaders()
    });
    if (res.status === 403) {
      alert('Forbidden: Master key required to revoke keys.');
      return;
    }
    if (!res.ok) {
      alert('Failed to revoke key.');
      return;
    }
    fetchKeys();
  } catch (err) {
    alert('Error revoking key: ' + err);
  }
}

function showDetail(title, text) {
  document.getElementById('modal-detail-title').textContent = title;
  document.getElementById('modal-detail-body').textContent = text || '(empty)';
  document.getElementById('modal-detail').classList.add('active');
}
function closeDetailModal() {
  document.getElementById('modal-detail').classList.remove('active');
}
function copyDetailText() {
  const text = document.getElementById('modal-detail-body').textContent;
  navigator.clipboard.writeText(text).then(() => {
    alert('Text copied to clipboard!');
  });
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}
function escapeAttr(str) {
  if (!str) return "''";
  return JSON.stringify(String(str));
}

updateKeyBadge();
fetchData();
setInterval(() => {
  if (document.getElementById('auto-refresh').checked) {
    fetchData();
    if (currentTab === 'keys') fetchKeys();
  }
}, 2000);
</script>
</body>
</html>
)html";

}
