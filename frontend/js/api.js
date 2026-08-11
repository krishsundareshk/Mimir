// Mimir -- API helpers: the one place that talks to the backend over HTTP.
import { state } from "./state.js";
import { showGlobalError } from "./dom.js";

export async function apiCall(endpoint, method = "GET", body = null) {
    const options = { method, headers: { "Content-Type": "application/json" } };
    if (body) options.body = JSON.stringify(body);
    try {
        const response = await fetch(endpoint, options);
        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.detail || `HTTP error! status: ${response.status}`);
        }
        if (response.status === 204) return null;
        return await response.json();
    } catch (e) {
        console.error("API call failed:", e);
        throw e;
    }
}

export function updateBackendStatus(connected, text = "Connected") {
    const dot = document.querySelector(".status-dot");
    const label = document.getElementById("backend-status");
    dot.style.backgroundColor = connected ? "var(--color-success)" : "var(--color-error)";
    dot.style.boxShadow = `0 0 8px ${connected ? "var(--color-success)" : "var(--color-error)"}`;
    label.textContent = text;
}

export async function bootstrapSession() {
    try {
        const sessions = await apiCall("/sessions");
        if (sessions && sessions.length > 0) {
            state.sessionId = sessions[0].id;
        } else {
            const result = await apiCall("/session", "POST", { title: "My Mimir Session" });
            state.sessionId = result.session_id;
        }
    } catch (e) {
        showGlobalError("Cannot connect to backend uvicorn server. Make sure it is running on port 8000!");
        updateBackendStatus(false, "Offline");
    }
}
