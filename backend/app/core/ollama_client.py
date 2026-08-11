"""Minimal client for talking to a local Ollama server."""
import time

import requests

from app.core.config import OLLAMA_HOST, MODEL_TIMEOUT_SECONDS
from app.core.logger import get_logger

log = get_logger("ollama_client")

# A shared, persistent session instead of bare requests.post() calls -- every
# call in this file talks to the same host (localhost Ollama), so reusing one
# connection (HTTP keep-alive) avoids paying a fresh TCP handshake on every
# single request, including small ones like a one-off query embedding. On
# Windows in particular, per-connection setup (handshake, Nagle's algorithm,
# antivirus socket inspection) can add real and INCONSISTENT latency -- which
# is exactly the pattern of a one-off embed call swinging between ~3s and
# ~12s with Ollama itself reporting zero model-load time either way.
_session = requests.Session()


class OllamaError(RuntimeError):
    pass


def _error_body(resp: requests.Response) -> str:
    """Best-effort extraction of Ollama's actual error message from a failed
    response, e.g. {"error": "..."}-- falls back to raw response text."""
    try:
        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    except ValueError:
        pass
    return (resp.text or "").strip()[:500] or f"HTTP {resp.status_code}"


def call_model(
    model: str,
    messages: list[dict],
    temperature: float = 0.3,
    keep_alive: str | int | None = None,
    num_ctx: int | None = None,
    num_gpu: int | None = None,
    timeout: int | None = None,
    think: bool | None = None,
) -> str:
    """Send a chat-style request to Ollama and return the assistant's raw text.

    messages: list of {"role": "system"|"user"|"assistant", "content": str}
    keep_alive: how long Ollama keeps this model loaded in VRAM after this
    call. Pass 0 to unload immediately (frees VRAM right away for the next
    model in a sequential Qwen->DeepSeek swap on limited VRAM); pass None
    to use Ollama's own default (keeps it warm for a few minutes, useful
    when the same model will likely be called again soon, e.g. consecutive
    concept questions).
    num_ctx: override the model's context window size for this call. Most
    Ollama modelfiles default to 4096 tokens, which is easy to blow past
    once you're feeding in a multi-thousand-character document excerpt
    (Ollama then rejects the request with a 400 exceed_context_size_error
    instead of truncating). Pass a larger value (e.g. 8192) for calls that
    need to see a bigger chunk of text; leave None for normal short prompts.
    timeout: override MODEL_TIMEOUT_SECONDS for this call. Useful for
    reasoning models (e.g. DeepSeek-R1) doing a task with a lot of internal
    "thinking" tokens before the real answer -- these can legitimately take
    much longer than a normal chat turn, especially for background jobs
    where there's no UI request waiting on the result.
    num_gpu: number of model layers to force onto the GPU (e.g. 99 to force
    every layer). Ollama auto-decides this normally; on a tight 8GB card it's
    occasionally conservative, so this lets you force full GPU offload for
    lower latency. Pass config.OLLAMA_NUM_GPU (None by default -- Ollama's
    own default behavior) unless you've set the OLLAMA_NUM_GPU env var.
    think: for hybrid-reasoning models (qwen3, deepseek-r1, ...), explicitly
    enable/disable the model's internal "thinking" pass before it answers.
    Pass False for a direct-answer explanation call -- there's no product
    surface that displays or benefits from the hidden reasoning trace, and
    it costs real generation time (and, if not stripped downstream, can
    leak <think>...</think> straight into the visible response). Leave None
    to use Ollama's/the model's own default. Silently ignored by Ollama
    versions or models that don't support it.
    """
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if num_ctx is not None:
        body["options"]["num_ctx"] = num_ctx
    if num_gpu is not None:
        body["options"]["num_gpu"] = num_gpu
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    if think is not None:
        body["think"] = think
    wall_start = time.perf_counter()
    try:
        resp = _session.post(
            f"{OLLAMA_HOST}/api/chat",
            json=body,
            timeout=timeout if timeout is not None else MODEL_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Could not reach Ollama at {OLLAMA_HOST}. Is 'ollama serve' running?"
        ) from e
    except requests.exceptions.Timeout as e:
        raise OllamaError(
            f"Ollama timed out after {timeout if timeout is not None else MODEL_TIMEOUT_SECONDS}s calling model '{model}'."
        ) from e
    except requests.exceptions.HTTPError as e:
        detail = _error_body(resp)
        raise OllamaError(f"Ollama rejected the request to model '{model}': {detail}") from e
    wall_s = time.perf_counter() - wall_start

    data = resp.json()
    if "message" not in data or "content" not in data["message"]:
        raise OllamaError(f"Unexpected response shape from Ollama: {data}")

    # Ollama reports its own internal timing breakdown (nanoseconds) in every
    # non-streamed response -- this tells us directly whether time went to
    # loading/swapping the model into VRAM, processing the prompt/context, or
    # actual token generation, instead of us having to guess from wall-clock
    # time alone. load_duration specifically is the smoking gun for "Ollama
    # had to swap this model into VRAM before it could even start."
    load_s = data.get("load_duration", 0) / 1e9
    prompt_eval_s = data.get("prompt_eval_duration", 0) / 1e9
    prompt_eval_n = data.get("prompt_eval_count", 0)
    eval_s = data.get("eval_duration", 0) / 1e9
    eval_n = data.get("eval_count", 0)
    tok_per_s = (eval_n / eval_s) if eval_s > 0 else 0.0
    content = data["message"]["content"]
    # Some Ollama versions/models put reasoning in a separate message.thinking
    # field; older behavior inlines it as a literal <think>...</think> block
    # in content. Flagging both directly confirms (or rules out) whether a
    # hidden reasoning pass is actually happening, instead of guessing from
    # token counts alone.
    had_separate_thinking_field = bool(data["message"].get("thinking"))
    had_inline_think_tag = "<think>" in content.lower()
    log.info(
        f"[timing] call_model({model}): wall={wall_s:.2f}s | "
        f"load={load_s:.2f}s | prompt_eval={prompt_eval_s:.2f}s ({prompt_eval_n} tok) | "
        f"generation={eval_s:.2f}s ({eval_n} tok, {tok_per_s:.1f} tok/s) | "
        f"thinking_field={had_separate_thinking_field} | inline_think_tag={had_inline_think_tag}"
    )
    return content


def embed_text(model: str, text: str, keep_alive: str | int | None = None) -> list[float]:
    """Get an embedding vector for a single piece of text (used for one-off
    query embeddings at question time, where batching doesn't apply).
    keep_alive: pass e.g. "30m" during a long ingestion run so the embedding
    model doesn't unload and reload between books; leave None for normal
    one-off query embeddings at chat time."""
    body = {"model": model, "prompt": text}
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    wall_start = time.perf_counter()
    try:
        resp = _session.post(
            f"{OLLAMA_HOST}/api/embeddings",
            json=body,
            timeout=MODEL_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Could not reach Ollama at {OLLAMA_HOST} for embeddings. "
            "Is 'ollama serve' running, and have you run "
            f"'ollama pull {model}'?"
        ) from e
    except requests.exceptions.Timeout as e:
        raise OllamaError(f"Ollama timed out generating an embedding with '{model}'.") from e
    except requests.exceptions.HTTPError as e:
        raise OllamaError(f"Ollama rejected the embedding request for '{model}': {_error_body(resp)}") from e
    wall_s = time.perf_counter() - wall_start

    data = resp.json()
    if "embedding" not in data:
        raise OllamaError(f"Unexpected embeddings response from Ollama: {data}")
    load_s = data.get("load_duration", 0) / 1e9
    total_s = data.get("total_duration", 0) / 1e9
    log.info(
        f"[timing] embed_text({model}): wall={wall_s:.2f}s | ollama_total={total_s:.2f}s | load={load_s:.2f}s"
    )
    return data["embedding"]


def embed_texts(model: str, texts: list[str], keep_alive: str | int | None = None) -> list[list[float]]:
    """Batch-embed many texts in ONE HTTP call via Ollama's newer /api/embed
    endpoint (as opposed to /api/embeddings, which only ever does one text
    per call). This is the single biggest lever on ingestion speed -- for a
    1500-chunk book, it's the difference between 1500 round trips and ~50.

    Requires a reasonably recent Ollama version. If /api/embed isn't
    available (older Ollama), raises OllamaError -- callers should catch
    this and fall back to embed_text() one at a time.
    """
    if not texts:
        return []
    body = {"model": model, "input": texts}
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    wall_start = time.perf_counter()
    try:
        resp = _session.post(
            f"{OLLAMA_HOST}/api/embed",
            json=body,
            timeout=MODEL_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Could not reach Ollama at {OLLAMA_HOST} for batch embeddings. "
            "Is 'ollama serve' running?"
        ) from e
    except requests.exceptions.Timeout as e:
        raise OllamaError(f"Ollama timed out generating batch embeddings with '{model}'.") from e
    except requests.exceptions.HTTPError as e:
        raise OllamaError(
            f"Ollama's batch /api/embed endpoint returned an error ({_error_body(resp)}) -- "
            "your Ollama version may be too old to support it."
        ) from e
    wall_s = time.perf_counter() - wall_start

    data = resp.json()
    embeddings = data.get("embeddings")
    if not embeddings or len(embeddings) != len(texts):
        raise OllamaError(f"Unexpected batch embeddings response shape from Ollama: {data}")
    load_s = data.get("load_duration", 0) / 1e9
    log.info(f"[timing] embed_texts({model}, {len(texts)} texts): wall={wall_s:.2f}s | load={load_s:.2f}s")
    return embeddings
