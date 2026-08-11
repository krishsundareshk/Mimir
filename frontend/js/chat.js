// Mimir -- chat: topic explanations + general project Q&A, rendered as
// message bubbles. Two modes share this one thread: "general" (no topic
// selected) and "topic" (grounded + scoped to one topic's own history).
import { state } from "./state.js";
import { apiCall } from "./api.js";
import { escapeHtml, showGlobalError } from "./dom.js";
import { parseMarkdown } from "./markdown.js";
import { renderTopics } from "./topics.js";

export function generalMode() {
    return `subject:${state.activeProjectSlug}`;
}
export function topicMode(topic) {
    return `subject:${state.activeProjectSlug}:${topic}`;
}

export async function loadGeneralChatHistory() {
    try {
        const history = await apiCall(`/session/${state.sessionId}/messages?mode=${generalMode()}`);
        renderChatThread(history, { emptyTitle: "Ask about this project", emptyBody: "Click a topic on the left, or ask anything about this project's books below." });
    } catch (e) {
        renderChatThread([], {});
    }
}

export async function selectTopic(topicName) {
    if (state.isAsking) return;
    state.activeTopicName = topicName;
    document.querySelectorAll(".topic-row, .subtopic-select-btn").forEach(r => r.classList.remove("active-topic"));
    // Re-render checklist to reflect selection highlight
    apiCall(`/subjects/${state.activeProjectSlug}/topics`).then(d => renderTopics(d.topics, d.progress)).catch(() => {});

    const mode = topicMode(topicName);
    renderChatThread([], { loading: true });

    try {
        let history = await apiCall(`/session/${state.sessionId}/messages?mode=${mode}`);
        if (!history || history.length === 0) {
            setAskingState(true);
            await apiCall(`/subjects/${state.activeProjectSlug}/explain_topic`, "POST", { session_id: state.sessionId, topic: topicName });
            history = await apiCall(`/session/${state.sessionId}/messages?mode=${mode}`);
            const topicsData = await apiCall(`/subjects/${state.activeProjectSlug}/topics`);
            renderTopics(topicsData.topics, topicsData.progress);
        }
        renderChatThread(history, {});
    } catch (e) {
        renderChatThread([], { error: "Failed to explain this topic. Make sure uvicorn and Ollama are running." });
    } finally {
        setAskingState(false);
    }
}

export function renderChatThread(history, opts) {
    const thread = document.getElementById("chat-thread");
    const exportBtn = document.getElementById("btn-export-project");
    const input = document.getElementById("chat-input");
    thread.innerHTML = "";

    input.placeholder = state.activeTopicName
        ? `Ask a follow-up about "${state.activeTopicName}"...`
        : "Ask about this project, or click a topic on the left...";

    if (opts.loading) {
        thread.innerHTML = `<div class="chat-welcome"><h3>Thinking...</h3><p>Retrieving context for "${escapeHtml(state.activeTopicName)}" and generating an explanation.</p></div>`;
        return;
    }
    if (opts.error) {
        thread.innerHTML = `<div class="chat-welcome" style="color:var(--color-error)"><p>${escapeHtml(opts.error)}</p></div>`;
        return;
    }
    if (!history || history.length === 0) {
        exportBtn.style.display = "none";
        thread.innerHTML = `<div class="chat-welcome"><h3>${opts.emptyTitle || "Nothing here yet"}</h3><p>${opts.emptyBody || "Select a topic or ask a question below."}</p></div>`;
        return;
    }

    exportBtn.style.display = "inline-flex";
    const mode = state.activeTopicName ? topicMode(state.activeTopicName) : generalMode();
    exportBtn.href = `/session/${state.sessionId}/export?mode=${mode}`;

    const inner = document.createElement("div");
    inner.className = "chat-thread-inner";

    history.forEach(msg => {
        const userText = msg.question.startsWith("Explain topic:")
            ? `Explain: ${state.activeTopicName}`
            : msg.question;

        const userRow = document.createElement("div");
        userRow.className = "chat-bubble-row user";
        userRow.innerHTML = `<div class="chat-bubble">${escapeHtml(userText)}</div>`;
        inner.appendChild(userRow);

        const asstRow = document.createElement("div");
        asstRow.className = "chat-bubble-row assistant";
        const bubble = document.createElement("div");
        bubble.className = "chat-bubble markdown-content";
        const mdText = msg.card.text || msg.card.concept || msg.card.what_is_it || "";
        bubble.innerHTML = parseMarkdown(mdText);

        if (msg.card.sources && msg.card.sources.length > 0) {
            const sourcesDiv = document.createElement("div");
            sourcesDiv.className = "sources-box";
            sourcesDiv.innerHTML = `<span class="sources-title">Sources</span>`;
            const ul = document.createElement("ul");
            msg.card.sources.forEach(src => {
                ul.innerHTML += `<li><code>${escapeHtml(src.source)}</code> &mdash; ${escapeHtml(src.note)}</li>`;
            });
            sourcesDiv.appendChild(ul);
            bubble.appendChild(sourcesDiv);
        }
        asstRow.appendChild(bubble);
        inner.appendChild(asstRow);
    });

    thread.appendChild(inner);
    setTimeout(() => { thread.scrollTop = thread.scrollHeight; }, 30);
}

export async function sendChatMessage() {
    const input = document.getElementById("chat-input");
    const question = input.value.trim();
    if (!question || state.isAsking || !state.activeProjectSlug) return;

    setAskingState(true);
    input.value = "";

    try {
        if (state.activeTopicName) {
            await apiCall(`/subjects/${state.activeProjectSlug}/followup`, "POST", {
                session_id: state.sessionId, topic: state.activeTopicName, question,
            });
            const history = await apiCall(`/session/${state.sessionId}/messages?mode=${topicMode(state.activeTopicName)}`);
            renderChatThread(history, {});
        } else {
            await apiCall(`/subjects/${state.activeProjectSlug}/chat`, "POST", {
                session_id: state.sessionId, question, mode_hint: "auto",
            });
            const history = await apiCall(`/session/${state.sessionId}/messages?mode=${generalMode()}`);
            renderChatThread(history, {});
        }
    } catch (e) {
        showGlobalError("Failed to get an answer. Check that the backend and Ollama are running.");
    } finally {
        setAskingState(false);
    }
}

export function setAskingState(asking) {
    state.isAsking = asking;
    const sendBtn = document.getElementById("btn-chat-send");
    const input = document.getElementById("chat-input");
    if (sendBtn) sendBtn.disabled = asking;
    if (input) input.disabled = asking;
    if (!asking && input) input.focus();
}
