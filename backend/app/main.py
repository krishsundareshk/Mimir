import locale
import sys

# Windows fix, part 1: reconfigure the actual encoding of stdout/stderr.
# On Windows, when output isn't a real interactive console (e.g. redirected
# to a log file, as the launcher scripts do, or in some terminal setups),
# Python fixes sys.stdout/sys.stderr's text encoding at interpreter startup
# to the system's ANSI codepage -- commonly cp1252, i.e. the "charmap"
# codec -- not UTF-8. PDF-extracted text (headings, topic names, filenames)
# routinely contains characters that codepage can't represent (e.g. the
# 'ﬀ' ligature, U+FB00). Every plain print() of such text (see
# subjects/visualize.py's topic-name printouts) or logging call through
# core/logger.py's console handler then raised "'charmap' codec can't
# encode character ...", aborting the whole ingestion job. errors="replace"
# means a stray unencodable character degrades one line of terminal output
# instead of crashing the job.
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name)
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Windows fix, part 2: opendataloader-pdf (and other libraries) write
# output files via plain open(path, "w") with no explicit encoding, which
# falls back to locale.getpreferredencoding() -- the same Windows ANSI
# codepage issue as above, but for files instead of the terminal. Patching
# this here, before anything else is imported, makes every open() call in
# the process default to UTF-8 instead, including inside third-party
# libraries, regardless of the Windows system locale.
locale.getpreferredencoding = lambda do_setlocale=True: "utf-8"

import os
# Silence TensorFlow and HuggingFace environment noise
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
warnings.filterwarnings("ignore", category=UserWarning, message=".*protected namespace.*")
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

import traceback

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.core import memory_db
from app.core.config import DATA_DIR
from app.core.logger import get_logger

from app.sessions.routes import router as sessions_router
from app.chat.routes import router as chat_router
from app.subjects.routes import router as subjects_router
from app.workspace.routes import router as workspace_router

log = get_logger("main")

app = FastAPI(title="Mimir")

# Mount web dashboard static files from the sibling frontend/ folder
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend"))
os.makedirs(frontend_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

app.include_router(sessions_router)
app.include_router(chat_router)
app.include_router(subjects_router)
app.include_router(workspace_router)


@app.get("/")
def read_root():
    return RedirectResponse(url="/static/index.html")


@app.on_event("startup")
def _startup():
    memory_db.init_db()


# --------------------------------------------------------------------------
# Global safety net: NEVER let an unhandled exception silently vanish.
# Every failure is logged with a full traceback to <data>/app.log AND
# returned to the frontend as a real error message, instead of a bare 500
# with no explanation.
# --------------------------------------------------------------------------
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    log.error(f"Unhandled exception on {request.method} {request.url.path}:\n{tb}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"{type(exc).__name__}: {exc}. Full traceback written to "
            f"{DATA_DIR / 'app.log'}"
        },
    )
