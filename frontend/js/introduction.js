// Mimir -- Introduction: a compiled summary of what this project's books
// actually cover, for someone who hasn't read them -- narrative paragraphs
// on the subject as a whole, then a small number of themes grouping the
// topic checklist so you can see how topics relate to each other. One
// cheap LLM call per project (cached server-side, see
// backend/app/subjects/introduction.py), with a Regenerate button.
import { state } from "./state.js";
import { apiCall } from "./api.js";
import { escapeHtml } from "./dom.js";
import { switchProjectTab } from "./projects.js";
import { selectTopic } from "./chat.js";

export async function loadIntroduction(slug) {
    const summaryText = document.getElementById("intro-overview-text");
    const themesEl = document.getElementById("intro-path");
    summaryText.textContent = "Compiling an introduction to this project's books...";
    themesEl.innerHTML = "";
    try {
        const data = await apiCall(`/subjects/${slug}/introduction`);
        renderIntroduction(data);
    } catch (e) {
        summaryText.textContent = "Failed to load the introduction.";
    }
}

export async function regenerateIntroduction() {
    if (!state.activeProjectSlug) return;
    const btn = document.getElementById("btn-regenerate-intro");
    const summaryText = document.getElementById("intro-overview-text");
    btn.disabled = true;
    btn.textContent = "Working...";
    summaryText.textContent = "Recompiling the introduction for this project...";
    document.getElementById("intro-path").innerHTML = "";
    try {
        const data = await apiCall(`/subjects/${state.activeProjectSlug}/introduction/regenerate`, "POST");
        renderIntroduction(data);
    } catch (e) {
        summaryText.textContent = "Failed to regenerate the introduction.";
    } finally {
        btn.disabled = false;
        btn.textContent = "Regenerate";
    }
}

function renderIntroduction(data) {
    const summaryText = document.getElementById("intro-overview-text");
    const themesEl = document.getElementById("intro-path");

    if (data.empty || !data.themes || data.themes.length === 0) {
        summaryText.textContent = "Index this project's books to generate an introduction.";
        themesEl.innerHTML = "";
        return;
    }

    // The summary is a few paragraphs joined with blank lines -- render
    // each as its own <p> instead of one long run-on block.
    summaryText.innerHTML = (data.summary || "")
        .split(/\n\s*\n/)
        .map(p => `<p>${escapeHtml(p.trim())}</p>`)
        .join("");
    themesEl.innerHTML = "";

    data.themes.forEach((theme, i) => {
        const themeEl = document.createElement("div");
        themeEl.className = "intro-theme";

        themeEl.innerHTML = `
            <div class="intro-theme-marker">
                <span class="intro-theme-num">${i + 1}</span>
                ${i < data.themes.length - 1 ? '<span class="intro-theme-connector"></span>' : ""}
            </div>
            <div class="intro-theme-body">
                <div class="intro-theme-head">
                    <h4>${escapeHtml(theme.title)}</h4>
                    <span class="badge">${theme.topics.length} topic${theme.topics.length === 1 ? "" : "s"}</span>
                </div>
                ${theme.description ? `<p class="intro-theme-summary">${escapeHtml(theme.description)}</p>` : ""}
                <div class="intro-topics"></div>
            </div>
        `;

        const topicsEl = themeEl.querySelector(".intro-topics");
        theme.topics.forEach((t, ti) => {
            const isLastTopicInTheme = ti === theme.topics.length - 1;
            const subtopics = t.subtopics || [];

            const node = document.createElement("div");
            node.className = "intro-topic-node";

            node.innerHTML = `
                <div class="intro-topic-line">
                    <span class="intro-topic-dot ${t.done ? "done" : ""}"></span>
                    ${(!isLastTopicInTheme || subtopics.length) ? '<span class="intro-topic-connector"></span>' : ""}
                </div>
                <div class="intro-topic-content">
                    <button class="intro-topic-btn ${t.done ? "done" : ""}" title="Learn &quot;${escapeHtml(t.name)}&quot;">
                        ${escapeHtml(t.name)}
                    </button>
                    <div class="intro-subtopics"></div>
                </div>
            `;

            node.querySelector(".intro-topic-btn").addEventListener("click", () => {
                switchProjectTab("chat");
                selectTopic(t.name);
            });

            if (subtopics.length) {
                const subEl = node.querySelector(".intro-subtopics");
                subtopics.forEach(subName => {
                    const subRow = document.createElement("div");
                    subRow.className = "intro-subtopic-row";
                    subRow.innerHTML = `
                        <span class="intro-subtopic-connector"></span>
                        <button class="intro-subtopic-btn" title="Learn &quot;${escapeHtml(subName)}&quot;">${escapeHtml(subName)}</button>
                    `;
                    subRow.querySelector("button").addEventListener("click", () => {
                        switchProjectTab("chat");
                        selectTopic(subName);
                    });
                    subEl.appendChild(subRow);
                });
            }

            topicsEl.appendChild(node);
        });

        themesEl.appendChild(themeEl);
    });
}
