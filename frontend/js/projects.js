// Mimir -- projects: the sidebar list, welcome grid, opening a project
// into its workspace view, the "new project" modal, and switching between
// a project's Chat / Introduction / Files tabs.
import { state } from "./state.js";
import { apiCall } from "./api.js";
import { escapeHtml, showGlobalError, showView } from "./dom.js";
import { renderTopics } from "./topics.js";
import { loadGeneralChatHistory } from "./chat.js";
import { loadIntroduction } from "./introduction.js";
import { loadProjectFiles } from "./files.js";

export async function loadProjects() {
    try {
        state.projectsCache = await apiCall("/subjects");
    } catch (e) {
        showGlobalError("Failed to load projects. Is the backend running?");
        return;
    }
    renderProjectSidebar();
    renderWelcomeGrid();
    if (document.getElementById("view-settings").classList.contains("active")) {
        const { loadSettingsTable } = await import("./settings.js");
        loadSettingsTable();
    }
}

export function progressPct(p) {
    return p.topics_total > 0 ? Math.round((p.topics_done / p.topics_total) * 100) : 0;
}

export function renderProjectSidebar() {
    const list = document.getElementById("project-list");
    if (!state.projectsCache.length) {
        list.innerHTML = '<p class="empty-project-list">No projects yet. Create one and upload the books you want explained.</p>';
        return;
    }
    list.innerHTML = "";
    state.projectsCache.forEach(p => {
        const btn = document.createElement("button");
        btn.className = "project-item" + (p.slug === state.activeProjectSlug && !state.activeTool ? " active" : "");
        btn.innerHTML = `
            <span class="progress-ring" style="--pct:${progressPct(p)}"></span>
            <span class="project-name">${escapeHtml(p.subject)}</span>
        `;
        btn.addEventListener("click", () => openProject(p.slug, p.subject));
        list.appendChild(btn);
    });
}

export function renderWelcomeGrid() {
    const grid = document.getElementById("welcome-project-grid");
    grid.querySelectorAll(".project-card").forEach(el => el.remove());
    state.projectsCache.forEach(p => {
        const card = document.createElement("button");
        card.className = "project-card";
        card.innerHTML = `
            <div class="project-card-top">
                <h3>${escapeHtml(p.subject)}</h3>
                <span class="progress-ring card-progress-ring" style="--pct:${progressPct(p)}"></span>
            </div>
            <p class="card-meta">${p.total_files} file(s) &middot; ${p.topics_done}/${p.topics_total} topics done</p>
            ${p.description ? `<p class="card-desc">${escapeHtml(p.description)}</p>` : ""}
        `;
        card.addEventListener("click", () => openProject(p.slug, p.subject));
        grid.insertBefore(card, document.getElementById("btn-new-project-card"));
    });
}

export async function openProject(slug, name) {
    state.activeProjectSlug = slug;
    state.activeProjectName = name;
    state.activeTopicName = "";
    state.activeTool = "";
    state.expandedTopics = new Set();

    document.getElementById("project-title").textContent = name;
    showView("view-project");
    renderProjectSidebar();
    switchProjectTab("chat");

    try {
        const data = await apiCall(`/subjects/${slug}/topics`);
        renderTopics(data.topics, data.progress);
    } catch (e) {
        document.getElementById("topics-checklist").innerHTML =
            '<p class="placeholder-text" style="color:var(--color-error)">Failed to load topics.</p>';
    }

    await loadGeneralChatHistory();
}

export function switchProjectTab(tab) {
    state.activeProjectTab = tab;
    document.querySelectorAll(".ptab-btn").forEach(b => b.classList.toggle("active", b.dataset.ptab === tab));
    document.querySelectorAll(".project-body").forEach(b => b.classList.remove("active"));
    document.getElementById(`pbody-${tab}`).classList.add("active");

    if (tab === "introduction") {
        loadIntroduction(state.activeProjectSlug);
    } else if (tab === "files") {
        loadProjectFiles();
    }
}

// --------------------------------------------------------------------
// New project modal
// --------------------------------------------------------------------
export function openNewProjectModal() {
    document.getElementById("new-project-name").value = "";
    document.getElementById("new-project-desc").value = "";
    document.getElementById("new-project-error").style.display = "none";
    document.getElementById("modal-new-project").classList.add("active");
    document.getElementById("new-project-name").focus();
}

export function closeNewProjectModal() {
    document.getElementById("modal-new-project").classList.remove("active");
}

export async function submitNewProject() {
    const name = document.getElementById("new-project-name").value.trim();
    const description = document.getElementById("new-project-desc").value.trim();
    const errEl = document.getElementById("new-project-error");
    if (!name) {
        errEl.textContent = "Please enter a project name.";
        errEl.style.display = "block";
        return;
    }
    try {
        const project = await apiCall("/subjects", "POST", { name, description });
        closeNewProjectModal();
        await loadProjects();
        openProject(project.slug, project.subject);
    } catch (e) {
        errEl.textContent = e.message || "Failed to create project.";
        errEl.style.display = "block";
    }
}

export async function deleteActiveProject() {
    if (!state.activeProjectSlug) return;
    if (!confirm(`Delete "${state.activeProjectName}" and all its books, indexed data, and topics? This cannot be undone.`)) return;
    try {
        await apiCall(`/subjects/${state.activeProjectSlug}?delete_files=true`, "DELETE");
        state.activeProjectSlug = "";
        state.activeProjectName = "";
        showView("view-welcome");
        await loadProjects();
    } catch (e) {
        showGlobalError("Failed to delete project.");
    }
}
