// Mimir -- topic checklist: the per-project list of extracted topics
// (with subtopics), their done/undone state, and clicking into a topic
// to explain it in chat.
import { state } from "./state.js";
import { apiCall } from "./api.js";
import { showGlobalError } from "./dom.js";
import { selectTopic } from "./chat.js";
import { loadProjects } from "./projects.js";

export function renderTopics(topics, progress) {
    const checklistDiv = document.getElementById("topics-checklist");
    const progressBar = document.getElementById("topics-progress-bar");
    const progressBadge = document.getElementById("project-progress-badge");
    checklistDiv.innerHTML = "";

    const doneCount = progress.done, totalCount = progress.total;
    const pct = totalCount > 0 ? (doneCount / totalCount) * 100 : 0;
    progressBar.style.width = `${pct}%`;
    progressBadge.textContent = `${doneCount} / ${totalCount} topics`;

    if (!topics || topics.length === 0) {
        checklistDiv.innerHTML = `<p class="placeholder-text">No topics extracted yet.<br><br>Add PDFs in the Files tab, then click Index.</p>`;
        return;
    }

    topics.forEach((t, i) => {
        const subtopics = t.subtopics || [];
        const hasSubtopics = subtopics.length > 0;

        const row = document.createElement("div");
        row.className = `topic-row ${t.done ? "done" : ""}`;
        if (state.activeTopicName === t.name) row.classList.add("active-topic");

        let subtopicsList = null;
        if (hasSubtopics) {
            const expandBtn = document.createElement("button");
            expandBtn.className = "topic-expand-btn";
            const isExpanded = state.expandedTopics.has(t.name);
            expandBtn.textContent = "\u25B6";
            if (isExpanded) expandBtn.classList.add("expanded");
            expandBtn.title = isExpanded ? "Collapse subtopics" : `Show ${subtopics.length} subtopic(s)`;
            expandBtn.addEventListener("click", () => {
                if (state.expandedTopics.has(t.name)) state.expandedTopics.delete(t.name);
                else state.expandedTopics.add(t.name);
                expandBtn.classList.toggle("expanded");
                subtopicsList.classList.toggle("collapsed");
            });
            row.appendChild(expandBtn);
        } else {
            const spacer = document.createElement("span");
            spacer.className = "topic-expand-spacer";
            row.appendChild(spacer);
        }

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.className = "topic-checkbox";
        checkbox.checked = t.done;
        checkbox.addEventListener("change", () => toggleTopic(t.name, checkbox.checked));

        const btn = document.createElement("button");
        btn.className = "topic-select-btn";
        btn.textContent = `${i + 1}. ${t.name}`;
        btn.title = `Click to explain ${t.name}`;
        btn.addEventListener("click", () => selectTopic(t.name));

        row.appendChild(checkbox);
        row.appendChild(btn);
        checklistDiv.appendChild(row);

        if (hasSubtopics) {
            subtopicsList = document.createElement("div");
            subtopicsList.className = `subtopics-list ${state.expandedTopics.has(t.name) ? "" : "collapsed"}`;
            subtopics.forEach(subName => {
                const subBtn = document.createElement("button");
                subBtn.className = "subtopic-select-btn";
                if (state.activeTopicName === subName) subBtn.classList.add("active-topic");
                subBtn.textContent = subName;
                subBtn.addEventListener("click", () => selectTopic(subName));
                subtopicsList.appendChild(subBtn);
            });
            checklistDiv.appendChild(subtopicsList);
        }
    });
}

export async function toggleTopic(topicName, done) {
    try {
        const data = await apiCall(`/subjects/${state.activeProjectSlug}/topics/toggle`, "POST", { topic: topicName, done });
        renderTopics(data.topics, data.progress);
        loadProjects(); // refresh progress rings in sidebar/welcome grid
    } catch (e) {
        showGlobalError("Failed to toggle topic completion status.");
    }
}
