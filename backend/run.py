"""Entrypoint: `python run.py` starts the backend on http://localhost:8000.

Kept as a thin launcher so the actual app lives in app/main.py and can be
imported normally (e.g. `uvicorn app.main:app --reload`) for development.
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
