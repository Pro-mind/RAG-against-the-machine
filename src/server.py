"""Local HTTP API (standard library only) to query the index.

Endpoints (JSON in, JSON out)::

    GET  /health
    GET  /search?query=...&k=5&mode=bm25
    POST /search   {"query": "...", "k": 5, "mode": "bm25"}
    GET  /answer?query=...&k=5&mode=bm25
    POST /answer   {"query": "...", "k": 5, "mode": "bm25"}

``mode`` is optional (``bm25``, ``semantic`` or ``hybrid``).
"""
import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Type
from urllib.parse import parse_qs, urlparse

from .answering import passages_for
from .config import (
    DEFAULT_HOST, DEFAULT_MODE, DEFAULT_PORT, DEFAULT_PROCESSED_DIR,
    HYBRID_SEMANTIC_WEIGHT, MAX_REQUEST_BYTES, RETRIEVAL_MODES,
)
from .corpus import TextReader
from .embeddings import Embedder, EmbeddingError, EmbeddingIndex
from .generator import AnswerGenerator, GenerationError
from .models import AnswerResponse, SearchResponse
from .retriever import Retriever

MAX_K = 100


class ApiError(Exception):
    """An error that maps to an HTTP status code."""

    def __init__(self, status: int, message: str) -> None:
        """Store the HTTP ``status`` and a client-facing ``message``."""
        super().__init__(message)
        self.status = status
        self.message = message


class RagService:
    """Transport-independent logic behind the HTTP endpoints."""

    def __init__(
        self,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        default_mode: str = DEFAULT_MODE,
        use_cache: bool = True,
        generator: Optional[AnswerGenerator] = None,
        embedder: Optional[Embedder] = None,
        semantic_weight: float = HYBRID_SEMANTIC_WEIGHT,
    ) -> None:
        """Prepare the service; indexes and the model load lazily.

        Raises:
            ValueError: unknown ``default_mode``.
        """
        if default_mode not in RETRIEVAL_MODES:
            raise ValueError(f"unknown mode {default_mode!r}")
        self.processed_dir = processed_dir
        self.default_mode = default_mode
        self.use_cache = use_cache
        self.embedder = embedder
        self.semantic_weight = semantic_weight
        self._generator = generator
        self._retrievers: Dict[str, Retriever] = {}
        self._lock = threading.Lock()
        self._generation_lock = threading.Lock()
        self._reader = TextReader()
        self._misses = 0

    def _retriever(self, mode: str) -> Retriever:
        """The (shared, loaded once) retriever for ``mode``."""
        with self._lock:
            retriever = self._retrievers.get(mode)
            if retriever is None:
                try:
                    retriever = Retriever(
                        self.processed_dir, mode=mode,
                        use_cache=self.use_cache, embedder=self.embedder,
                        semantic_weight=self.semantic_weight)
                    retriever.load_search_index()
                except FileNotFoundError as exc:
                    raise ApiError(503, str(exc)) from exc
                except (ValueError, EmbeddingError) as exc:
                    raise ApiError(500, str(exc)) from exc
                self._retrievers[mode] = retriever
            return retriever

    def _check(self, query: Any, k: Any, mode: Any) -> Dict[str, Any]:
        """Validate the request parameters."""
        if not isinstance(query, str) or not query.strip():
            raise ApiError(400, "'query' must be a non-empty string")
        if isinstance(k, bool) or not isinstance(k, int) \
                or not 1 <= k <= MAX_K:
            raise ApiError(400, f"'k' must be an integer in [1, {MAX_K}]")
        mode = self.default_mode if mode is None else mode
        if mode not in RETRIEVAL_MODES:
            raise ApiError(
                400, f"'mode' must be one of {', '.join(RETRIEVAL_MODES)}")
        return {"query": query.strip(), "k": k, "mode": mode}

    def search(self, query: Any, k: Any = 5,
               mode: Any = None) -> SearchResponse:
        """Top-k sources for ``query``."""
        p = self._check(query, k, mode)
        try:
            sources, cached = self._retriever(
                p["mode"]).search_with_info(p["query"], p["k"])
        except EmbeddingError as exc:
            raise ApiError(503, str(exc)) from exc
        if not cached:
            with self._lock:
                self._misses += 1
                flush = self._misses % 20 == 0
            if flush:
                self._retriever(p["mode"]).save_query_cache()
        return SearchResponse(
            question=p["query"], k=p["k"], mode=p["mode"], cached=cached,
            retrieved_sources=sources)

    def answer(self, query: Any, k: Any = 5,
               mode: Any = None) -> AnswerResponse:
        """Retrieve, then generate an answer with the local model."""
        found = self.search(query, k, mode)
        try:
            with self._generation_lock:
                if self._generator is None:
                    self._generator = AnswerGenerator()
                passages = passages_for(
                    found.retrieved_sources, self._reader)
                text = self._generator.answer(found.question, passages)
        except GenerationError as exc:
            raise ApiError(503, str(exc)) from exc
        return AnswerResponse(
            question=found.question, k=found.k, mode=found.mode,
            cached=found.cached, retrieved_sources=found.retrieved_sources,
            answer=text)

    def health(self) -> Dict[str, Any]:
        """Cheap status report (does not load any index)."""
        modes = ["bm25"]
        if EmbeddingIndex.exists(self.processed_dir):
            modes += ["semantic", "hybrid"]
        return {"status": "ok", "default_mode": self.default_mode,
                "available_modes": modes, "cache": self.use_cache}

    def close(self) -> None:
        """Persist the query caches."""
        with self._lock:
            for retriever in self._retrievers.values():
                retriever.save_query_cache()


def make_handler(service: RagService) -> Type[BaseHTTPRequestHandler]:
    """Build a request handler class bound to ``service``."""

    class Handler(BaseHTTPRequestHandler):
        """Routes requests to the service and always answers in JSON."""

        server_version = "RagAPI/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            """Log one line per request to stderr."""
            sys.stderr.write(f"[api] {self.address_string()} "
                             f"{format % args}\n")

        def _send(self, status: int, payload: Dict[str, Any]) -> None:
            """Write a JSON response."""
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _dispatch(self, path: str, params: Dict[str, Any]) -> None:
            """Run the endpoint ``path`` and send its result."""
            try:
                if path == "/health":
                    self._send(200, service.health())
                elif path == "/search":
                    res = service.search(
                        params.get("query"), params.get("k", 5),
                        params.get("mode"))
                    self._send(200, json.loads(res.model_dump_json()))
                elif path == "/answer":
                    ans = service.answer(
                        params.get("query"), params.get("k", 5),
                        params.get("mode"))
                    self._send(200, json.loads(ans.model_dump_json()))
                else:
                    raise ApiError(404, f"unknown endpoint {path!r}")
            except ApiError as exc:
                self._send(exc.status, {"error": exc.message})
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self._send(500, {"error": "internal server error"})

        def do_GET(self) -> None:
            """Handle GET: parameters come from the query string."""
            url = urlparse(self.path)
            raw = {key: values[0] for key, values
                   in parse_qs(url.query).items()}
            params: Dict[str, Any] = dict(raw)
            if "query" not in params and "q" in params:
                params["query"] = params["q"]
            if "k" in params:
                try:
                    params["k"] = int(params["k"])
                except ValueError:
                    self._send(400, {"error": "'k' must be an integer"})
                    return
            self._dispatch(url.path, params)

        def do_POST(self) -> None:
            """Handle POST: parameters come from a JSON object body."""
            url = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send(400, {"error": "invalid or too large body"})
                return
            try:
                params = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._send(400, {"error": "body must be valid JSON"})
                return
            if not isinstance(params, dict):
                self._send(400, {"error": "body must be a JSON object"})
                return
            self._dispatch(url.path, params)

    return Handler


def make_server(
    service: RagService, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Create (but do not start) the HTTP server; ``port=0`` = any free."""
    server = ThreadingHTTPServer((host, port), make_handler(service))
    server.daemon_threads = True
    return server


def serve(
    service: RagService, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
) -> None:
    """Serve until interrupted (Ctrl+C), then flush the caches."""
    server = make_server(service, host, port)
    port = server.server_address[1]
    print(f"Serving on http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
        service.close()
