// Mimir -- lightweight markdown-to-HTML for model output (headings, lists,
// bold, inline code, and fenced code blocks with a copy button). Not a
// full markdown parser -- just what the model's own output style needs.
export function parseMarkdown(mdText) {
    if (!mdText) return "";
    let html = mdText.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

    let parts = html.split("```");
    for (let i = 1; i < parts.length; i += 2) {
        let code = parts[i];
        let lines = code.split("\n");
        let firstLine = lines[0].trim();
        if (["python", "javascript", "js", "py", "bash", "html", "css", "sql", "c++", "cpp"].includes(firstLine.toLowerCase())) {
            lines.shift();
        }
        let cleanCode = lines.join("\n").trim();
        parts[i] = `<div class="code-container"><button class="copy-btn" onclick="copyCode(this)">Copy</button><pre><code>${cleanCode}</code></pre></div>`;
    }
    html = parts.join("");

    let lines = html.split("\n");
    let inCode = false;
    for (let i = 0; i < lines.length; i++) {
        let line = lines[i];
        if (line.includes('<div class="code-container">')) inCode = true;
        if (line.includes("</div>") && inCode) { inCode = false; continue; }
        if (inCode) continue;

        if (line.startsWith("# ")) lines[i] = `<h1>${line.substring(2)}</h1>`;
        else if (line.startsWith("## ")) lines[i] = `<h2>${line.substring(3)}</h2>`;
        else if (line.startsWith("### ")) lines[i] = `<h3>${line.substring(4)}</h3>`;
        else if (line.startsWith("- ") || line.startsWith("* ")) lines[i] = `<li>${line.substring(2)}</li>`;
        else if (line.trim() !== "") lines[i] = `<p>${line}</p>`;

        lines[i] = lines[i].replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>").replace(/`(.*?)`/g, "<code>$1</code>");
    }
    return lines.join("\n");
}

export function copyCode(btn) {
    const code = btn.nextElementSibling.querySelector("code").textContent;
    navigator.clipboard.writeText(code).then(() => {
        btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = "Copy"; }, 1500);
    });
}
// parseMarkdown's own HTML uses an inline onclick="copyCode(this)", so the
// function needs to exist on window regardless of module scoping.
window.copyCode = copyCode;
