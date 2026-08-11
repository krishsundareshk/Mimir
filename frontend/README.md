# Mimir -- frontend

Plain HTML/CSS/JS (ES modules, no build step, no framework) dashboard for
the Mimir backend. Served by the backend at `http://localhost:8000` from
its `/static` mount, so just run the backend and open that URL -- there's
nothing to build or `npm install` here.

## Layout (feature-based)

```
frontend/
  index.html
  style.css              # entrypoint: @imports every css/*.css file in load order
  mimir.ico
  css/
    base.css              # design tokens (colors, fonts, spacing), resets
    layout.css             # app shell, sidebar, welcome/project-grid view
    project.css             # project workspace: topbar, tabs, chat layout, topics rail
    components.css           # shared bits used by more than one feature (buttons,
                              # badges, progress bars, markdown/code-block styling)
    modals.css                # the "new project" modal
    tools.css                  # LeetCode + Settings tool views
    introduction.css            # the Introduction tab (see below)
    responsive.css               # small-viewport overrides, loaded last
  js/
    main.js               # entrypoint: bootstraps the app, wires up every
                           # button/input, delegates to the feature modules below
    state.js               # one shared mutable state object
    api.js                  # fetch wrapper + backend connection status + session bootstrap
    dom.js                   # tiny view/escaping helpers with no feature logic
    markdown.js                # renders model output (headings, lists, code blocks)
    projects.js                 # sidebar, welcome grid, open/create/delete project, tabs
    topics.js                    # the per-project topic checklist
    chat.js                       # the chat thread (general + per-topic)
    introduction.js                # NEW: the Introduction tab
    files.js                        # upload + background ingestion polling
    settings.js                      # cross-project ingest status table
    leetcode.js                       # the LeetCode solver tool
```

Each `js/` file is a real ES module (`import`/`export`); `index.html`
loads only `js/main.js` as `type="module"`, and the browser resolves the
rest. There's some intentional circular importing between
`projects.js` / `topics.js` / `chat.js` / `introduction.js` / `files.js`
(e.g. selecting a topic needs to switch tabs, and switching tabs needs to
load topics) -- this is safe in ES modules because the functions involved
are only ever *called* from inside event handlers, never at module load
time, so every binding is already resolved by the time it's used.

## What changed from the previous version

- **Removed:** the Roadmap tab and all of its mind-map-adjacent markup/CSS.
- **Added:** an **Introduction** tab (`js/introduction.js`,
  `css/introduction.css`) that shows a compiled summary of what the
  project's books cover -- a few paragraphs of overview, then the topic
  checklist grouped into a handful of themes instead of one long flat
  list. Clicking any topic or subtopic jumps to Chat and explains it,
  exactly like the old Roadmap tab did.
- **Reorganized:** the single ~900-line `app.js` and ~670-line `style.css`
  were split into the feature-based files listed above. No markup IDs or
  backend endpoints changed as part of this beyond the Roadmap ->
  Introduction swap -- this was a structural refactor, not a behavior
  change.

## Running it

There's no separate dev server for the frontend -- it's served as static
files by the backend. From the `backend/` folder:

```
python run.py
```

then open `http://localhost:8000`.
