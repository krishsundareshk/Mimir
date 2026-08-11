// Mimir -- shared app state.
// A single mutable object rather than separate `let` exports, since ES
// module bindings for reassigned primitives don't stay live across
// modules the way object properties do.
export const state = {
    sessionId: 1,
    isAsking: false,

    projectsCache: [],
    activeProjectSlug: "",
    activeProjectName: "",
    activeTopicName: "",       // "" == general project chat, not a specific topic
    activeProjectTab: "chat",  // "chat" | "introduction" | "files"
    activeTool: "",            // "" | "leetcode" | "settings"

    expandedTopics: new Set(),
};
