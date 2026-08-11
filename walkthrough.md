# Athena System Redesign & Ingestion Walkthrough

This repository has been upgraded with the **Docling** layout-aware PDF ingestion pipeline and the optimized static dark theme dashboard.

## 🚀 Revisions Completed

### 1. Robust PDF Ingestion via Docling
- **Technology Migration**: Removed PyPDF2/plumber/MuPDF libraries. Integrated `docling`'s layout-aware parsing pipeline.
- **CPU Stability Options**:
  - Disabled OCR (`pipeline_options.do_ocr = False`) and Table structures (`pipeline_options.do_table_structure = False`) to keep parsing lightweight.
  - Forced CPU device (`os.environ["DOCLING_DEVICE"] = "cpu"`) and disabled MKLDNN to avoid memory leaks or conflicts with GPU drivers.
  - Configured `pypdfium2` as the PDF reader engine in `DocumentConverter` for fast CPU extraction.
- **Hierarchical Document Chunking**:
  - Used `HybridChunker(max_tokens=400)` to perform semantic and structural chunking.
  - Enriched Chroma collection metadata with heading hierarchy paths (e.g., `Chapter 1 > Section A`) and exact page numbers.
  - Enabled chunk contextualization (`chunker.contextualize(chunk)`) for better embedding density.

### 2. Rename & Rebranding to Athena
- Updated backend application name in `backend/main.py`.
- Renamed title, logos, headings, and placeholder copy in `frontend/index.html` to reference `ATHENA`.
- Updated session logic in `frontend/app.js` to initialize with `My Athena Session`.

### 3. Premium Multi-Color Static Dark Theme CSS
- **Design Language**: Updated `frontend/style.css` to use a slate-black palette (`#06070a`), solid panels, and neon cyan/magenta/purple borders.
- **Gradients & Glows**:
  - Logo heading `ATHENA` features a static shifted linear gradient.
  - Cards feature soft drop shadows and glowing borders on hover.
  - Connected status indicator has a simple static neon-cyan ring overlay.
- **Micro-Animations & Transitions Removed**:
  - Navigation menu buttons, tabs, scrollbars, cards, and textareas are static (no translations, slide transitions, or page-load animations) to maximize browser rendering speed.
  - Removed GPU-heavy `backdrop-filter: blur(...)` filters to prevent UI sluggishness during page interaction.
  - Removed all emoji characters from UI headers, placeholders, lists, and dynamic labels.

---

## 🏃 How to Run the App

1. **Start the server**:
   ```bash
   cd backend
   uvicorn main:app --port 8000
   ```
2. **Access the Athena UI**:
   Open browser to `http://localhost:8000`.
