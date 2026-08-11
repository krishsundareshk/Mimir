// Mimir -- app entrypoint. Bootstraps the session, loads projects, and
// wires up every button/input in the shell. Feature logic itself lives in
// the other js/ modules; this file only wires things together.
import { state } from "./state.js";
import { bootstrapSession, updateBackendStatus } from "./api.js";
import { showView } from "./dom.js";
import { loadProjects, openNewProjectModal, closeNewProjectModal, submitNewProject, deleteActiveProject, switchProjectTab } from "./projects.js";
import { sendChatMessage } from "./chat.js";
import { regenerateIntroduction } from "./introduction.js";
import { uploadFiles, triggerIngestion } from "./files.js";
import { loadSettingsTable } from "./settings.js";
import { solveLeetCode } from "./leetcode.js";

document.addEventListener("DOMContentLoaded", () => {
    initApp();
});

async function initApp() {
    setupEventListeners();
    await bootstrapSession();
    await loadProjects();
    updateBackendStatus(true);
}

// --------------------------------------------------------------------
// Tool switching (welcome/project views vs. LeetCode / Settings tools)
// --------------------------------------------------------------------
function setActiveTool(tool) {
    state.activeTool = tool;
    document.querySelectorAll(".tool-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".project-item").forEach(b => b.classList.remove("active"));
    if (tool === "leetcode") {
        document.getElementById("btn-tool-leetcode").classList.add("active");
        showView("view-leetcode");
    } else if (tool === "settings") {
        document.getElementById("btn-tool-settings").classList.add("active");
        showView("view-settings");
        loadSettingsTable();
    }
}

// --------------------------------------------------------------------
// Event wiring
// --------------------------------------------------------------------
function setupEventListeners() {
    document.getElementById("btn-new-project").addEventListener("click", openNewProjectModal);
    document.getElementById("btn-new-project-card").addEventListener("click", openNewProjectModal);
    document.getElementById("btn-cancel-new-project").addEventListener("click", closeNewProjectModal);
    document.getElementById("btn-create-project").addEventListener("click", submitNewProject);
    document.getElementById("new-project-name").addEventListener("keydown", e => { if (e.key === "Enter") submitNewProject(); });
    document.getElementById("modal-new-project").addEventListener("click", e => { if (e.target.id === "modal-new-project") closeNewProjectModal(); });

    document.getElementById("btn-tool-leetcode").addEventListener("click", () => setActiveTool("leetcode"));
    document.getElementById("btn-tool-settings").addEventListener("click", () => setActiveTool("settings"));

    document.querySelectorAll(".ptab-btn").forEach(btn => {
        btn.addEventListener("click", () => switchProjectTab(btn.dataset.ptab));
    });

    document.getElementById("btn-chat-send").addEventListener("click", sendChatMessage);
    document.getElementById("chat-input").addEventListener("keydown", e => { if (e.key === "Enter") sendChatMessage(); });

    document.getElementById("btn-leetcode-solve").addEventListener("click", solveLeetCode);

    document.getElementById("btn-ingest-project").addEventListener("click", () => triggerIngestion(state.activeProjectSlug));
    document.getElementById("btn-delete-project").addEventListener("click", deleteActiveProject);
    document.getElementById("btn-regenerate-intro").addEventListener("click", regenerateIntroduction);

    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => { if (fileInput.files.length) uploadFiles(fileInput.files); fileInput.value = ""; });
    dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", e => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
    });
}
