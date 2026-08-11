"""Shared logger. Writes to K:\\AI-Mentor\\data\\app.log AND the terminal, so
if something fails silently in the UI, the actual error is always recoverable."""
import logging
import sys

from app.core.config import DATA_DIR, ensure_dirs


def get_logger(name: str) -> logging.Logger:
    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    file_handler = logging.FileHandler(DATA_DIR / "app.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    # Belt-and-suspenders: main.py already reconfigures sys.stderr to UTF-8
    # at process startup (see the comment there for why that's needed on
    # Windows), but do it again here too in case this logger ever gets
    # created by some other entry point that doesn't import main.py first.
    stream = sys.stderr
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    console_handler = logging.StreamHandler(stream)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    return logger
