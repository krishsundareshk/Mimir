// Mimir -- tiny DOM/view helpers with no feature logic of their own.
export function showView(viewId) {
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    document.getElementById(viewId).classList.add("active");
}

export function showGlobalError(msg) {
    console.error(msg);
    alert(msg);
}

export function escapeHtml(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
