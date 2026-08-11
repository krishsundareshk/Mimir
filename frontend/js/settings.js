// Mimir -- Settings tab: a cross-project table showing ingest status for
// every project at a glance, with an Index button per row.
import { state } from "./state.js";
import { escapeHtml } from "./dom.js";
import { triggerIngestion } from "./files.js";

export function loadSettingsTable() {
    const tbody = document.getElementById("ingest-status-tbody");
    tbody.innerHTML = "";
    if (!state.projectsCache.length) {
        tbody.innerHTML = '<tr><td colspan="4" class="placeholder-text">No projects yet.</td></tr>';
        return;
    }
    state.projectsCache.forEach(p => {
        const tr = document.createElement("tr");
        const statusBadge = p.total_chunks > 0
            ? `<span class="badge" style="color:var(--color-success)">Indexed</span>`
            : `<span class="badge">Not indexed</span>`;
        tr.innerHTML = `
            <td>${escapeHtml(p.subject)}</td>
            <td id="ingest-status-${p.slug}">${statusBadge}</td>
            <td>${p.topics_done}/${p.topics_total}</td>
            <td><button class="btn btn-sm" data-slug="${p.slug}">Index</button></td>
        `;
        tr.querySelector("button").addEventListener("click", () => triggerIngestion(p.slug, { onDoneReload: false }));
        tbody.appendChild(tr);
    });
}
