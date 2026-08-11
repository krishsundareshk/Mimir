// Mimir -- LeetCode solver: paste a problem, get a brute-force + optimized
// solution and a compiled explanation. Each Solve is independent, not a
// running conversation.
import { state } from "./state.js";
import { apiCall } from "./api.js";
import { showGlobalError } from "./dom.js";
import { parseMarkdown } from "./markdown.js";

export async function solveLeetCode() {
    const problemText = document.getElementById("leetcode-problem-input").value.trim();
    if (!problemText) { showGlobalError("Please paste a LeetCode problem statement first."); return; }
    if (state.isAsking) return;
    state.isAsking = true;
    document.getElementById("btn-leetcode-solve").disabled = true;
    document.getElementById("leetcode-status-msg").textContent = "Thinking...";

    const viewport = document.getElementById("leetcode-explanation-body");
    viewport.innerHTML = `<div class="welcome-placeholder"><p>Generating brute-force and optimized solutions, then compiling a detailed explanation. This can take 30-45 seconds.</p></div>`;

    try {
        await apiCall("/leetcode", "POST", { session_id: state.sessionId, problem: problemText });
        const history = await apiCall(`/session/${state.sessionId}/messages?mode=leetcode`);
        renderLeetCodeHistory(history);
    } catch (e) {
        viewport.innerHTML = `<div class="welcome-placeholder" style="color:var(--color-error)"><p>Failed to generate solutions. Ensure Ollama models are running.</p></div>`;
    } finally {
        state.isAsking = false;
        document.getElementById("btn-leetcode-solve").disabled = false;
        document.getElementById("leetcode-status-msg").textContent = "";
    }
}

export function renderLeetCodeHistory(history) {
    const viewport = document.getElementById("leetcode-explanation-body");
    const exportBtn = document.getElementById("btn-export-leetcode");
    viewport.innerHTML = "";
    if (!history || history.length === 0) {
        exportBtn.style.display = "none";
        viewport.innerHTML = `<div class="welcome-placeholder"><p>Paste a coding problem and click Solve.</p></div>`;
        return;
    }
    exportBtn.style.display = "inline-flex";
    exportBtn.href = `/session/${state.sessionId}/export?mode=leetcode`;

    // Each Solve is an independent problem, not a running conversation --
    // show only the most recent one so old attempts (possibly from an
    // older prompt/format) don't pile up underneath it forever.
    const msg = history[history.length - 1];
    const cardDiv = document.createElement("div");
    cardDiv.className = "history-card-body markdown-content";
    cardDiv.innerHTML = parseMarkdown(msg.card.text || "");
    viewport.appendChild(cardDiv);
    setTimeout(() => { viewport.scrollTop = 0; }, 30);
}
