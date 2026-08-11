// Mimir -- Files tab: upload PDFs into a project and trigger/poll
// background ingestion (embedding can take a long time, see
// backend/app/core/deps.py's job-polling pattern).
import { state } from "./state.js";
import { apiCall } from "./api.js";
import { escapeHtml, showGlobalError } from "./dom.js";
import { renderTopics } from "./topics.js";
import { loadProjects } from "./projects.js";

export async function loadProjectFiles() {
    const listEl = document.getElementById("project-file-list");
    const label = document.getElementById("ingest-status-label");
    listEl.innerHTML = '<p class="placeholder-text">Loading...</p>';
    try {
        const status = await apiCall(`/subjects/${state.activeProjectSlug}/status`);
        if (!status.files.length) {
            listEl.innerHTML = '<p class="placeholder-text">No files uploaded yet. Upload PDFs above.</p>';
        } else {
            listEl.innerHTML = "";
            status.files.forEach(f => {
                const row = document.createElement("div");
                row.className = "file-row";
                const statusBit = f.indexed
                    ? `<span class="badge" style="color:var(--color-success)">Indexed &middot; ${f.chunks} chunks</span>`
                    : `<span class="badge">Pending</span>`;
                row.innerHTML = `
                    <span class="file-row-name" title="${escapeHtml(f.source)}">${escapeHtml(f.source)}</span>
                    <span class="file-row-right">
                        ${statusBit}
                        <button class="btn btn-sm" data-file="${escapeHtml(f.source)}">${f.indexed ? "Re-index" : "Index"}</button>
                    </span>
                `;
                const indexBtn = row.querySelector("button");
                indexBtn.addEventListener("click", () => {
                    indexBtn.disabled = true;
                    indexBtn.textContent = "Working...";
                    triggerIngestion(state.activeProjectSlug, { files: [f.source] });
                });
                listEl.appendChild(row);
            });
        }
        const indexedCount = status.files.filter(f => f.indexed).length;
        label.textContent = status.total_files > 0
            ? `${indexedCount}/${status.total_files} file(s) indexed, ${status.total_chunks} chunks total`
            : "No files uploaded yet";
    } catch (e) {
        listEl.innerHTML = '<p class="placeholder-text" style="color:var(--color-error)">Failed to load file status.</p>';
    }
}

export async function uploadFiles(fileList) {
    const files = Array.from(fileList).filter(f => f.name.toLowerCase().endsWith(".pdf"));
    if (!files.length) {
        showGlobalError("Please choose PDF files.");
        return;
    }
    const formData = new FormData();
    files.forEach(f => formData.append("files", f));

    const label = document.getElementById("ingest-status-label");
    label.textContent = `Uploading ${files.length} file(s)...`;
    try {
        const res = await fetch(`/subjects/${state.activeProjectSlug}/upload`, { method: "POST", body: formData });
        if (!res.ok) throw new Error("Upload failed");
        await loadProjectFiles();
        label.textContent += " -- click Index to process them.";
    } catch (e) {
        showGlobalError("Failed to upload files.");
        loadProjectFiles();
    }
}

export async function triggerIngestion(slug, { onDoneReload = true, files = null } = {}) {
    const btn = document.getElementById("btn-ingest-project");
    const container = document.getElementById("ingest-progress-container");
    if (btn && slug === state.activeProjectSlug) { btn.disabled = true; btn.textContent = "Working..."; }
    if (container && slug === state.activeProjectSlug) container.style.display = "block";

    try {
        const body = files && files.length ? { files } : {};
        await apiCall(`/subjects/${slug}/ingest`, "POST", body);
        pollIngestStatus(slug, onDoneReload);
    } catch (e) {
        showGlobalError(`Failed to trigger indexing for ${slug}.`);
        if (btn && slug === state.activeProjectSlug) { btn.disabled = false; btn.textContent = "Index"; }
        if (container && slug === state.activeProjectSlug) container.style.display = "none";
    }
}

export function pollIngestStatus(slug, onDoneReload = true) {
    const interval = setInterval(async () => {
        try {
            const job = await apiCall(`/subjects/${slug}/ingest/status`);
            const label = document.getElementById("ingest-status-label");
            const bar = document.getElementById("ingest-progress-bar");
            const btn = document.getElementById("btn-ingest-project");
            const container = document.getElementById("ingest-progress-container");
            const rowCell = document.getElementById(`ingest-status-${slug}`);

            if (job.state === "running") {
                if (label) label.textContent = "Indexing...";
                if (rowCell) rowCell.innerHTML = '<span class="badge">Indexing...</span>';
                const p = job.progress || {};
                let pct = 5;
                if (p.phase === "scanning") pct = 10;
                else if (p.phase === "embedding" && p.total_chunks > 0) pct = 15 + Math.min(80, (p.chunk_index / p.total_chunks) * 80);
                else if (p.phase === "topics") pct = 95;
                else if (p.phase === "topics_merge") pct = 98;
                if (bar) bar.style.width = `${pct}%`;
            } else if (job.state === "done") {
                clearInterval(interval);
                if (bar) bar.style.width = "100%";
                if (btn) { btn.disabled = false; btn.textContent = "Re-Index"; }
                setTimeout(() => { if (container) container.style.display = "none"; }, 1200);
                if (onDoneReload && slug === state.activeProjectSlug) {
                    const topicsData = await apiCall(`/subjects/${slug}/topics`);
                    renderTopics(topicsData.topics, topicsData.progress);
                    loadProjectFiles();
                }
                loadProjects();
            } else if (job.state === "error") {
                clearInterval(interval);
                if (btn) { btn.disabled = false; btn.textContent = "Index"; }
                if (container) container.style.display = "none";
                showGlobalError(`Indexing failed for ${slug}: ${job.error}`);
            }
        } catch (e) {
            clearInterval(interval);
        }
    }, 2000);
}
