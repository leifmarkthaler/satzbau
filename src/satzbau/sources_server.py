"""The source endpoint: Satzbau serves its sources to Gleitzeit runs.

    GET /v1/sources/sha256:<64 lowercase hex>

A draft run's first tasks fetch their sources here by digest (Gleitzeit
`http` tasks, `save_as`), so each source becomes a Gleitzeit file - stored by
its SHA-256, staged for the writer, covered by the run's seal.

- The digest is validated before it becomes a path (the source store's own
  check); the bytes are checked against it when read: corruption is a 500 -
  never other bytes. Unknown or deleted: 404. No redirects, no listing, no
  other routes.
- **Authorization is an interface** (`Authorizer`: request, digest -> allowed).
  There is no default: `create_app` refuses to start without one, unless
  explicitly in the development mode (`development_unauthenticated=True`) -
  synthetic data only. Binding to 127.0.0.1 is not an authorization boundary
  (other local processes and containers reach it).
- No credential in URLs or recorded parameters (production design, later):
  short-lived run-scoped credentials injected at run time, validated here.
"""

import logging
from typing import Callable, Optional

from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse

from .store import SourceStore
from .store.sources import InvalidDigest, SourceCorrupt, SourceMissing

log = logging.getLogger(__name__)

Authorizer = Callable[[Request, str], bool]
PREFIX = "/v1/sources/"


class Unauthorized(RuntimeError):
    pass


def create_app(store: SourceStore, media_types: Optional[Callable[[str], Optional[str]]] = None,
               authorizer: Optional[Authorizer] = None,
               development_unauthenticated: bool = False) -> FastAPI:
    """The endpoint over a source store. `media_types`: digest -> media type
    (default `application/octet-stream`). Fails closed: no authorizer and not
    the explicit development mode -> refuses to start."""
    if authorizer is None:
        if not development_unauthenticated:
            raise Unauthorized("no authorizer: the source endpoint does not start without one "
                               "(development_unauthenticated=True for synthetic data only)")
        log.warning("source endpoint WITHOUT authorization - development, synthetic data only")
        authorizer = lambda request, digest: True       # noqa: E731

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get(PREFIX + "{digest}")
    def source(digest: str, request: Request) -> Response:
        try:
            store._path(digest)                                     # validates the address
        except InvalidDigest:
            return PlainTextResponse("not a source address", status_code=400)
        if not authorizer(request, digest):
            return PlainTextResponse("forbidden", status_code=403)
        try:
            data = store.get(digest)                                # checks the bytes against the address
        except SourceMissing:
            return PlainTextResponse("no such source", status_code=404)
        except SourceCorrupt:
            log.error("source %s: stored bytes do not match their address", digest)
            return PlainTextResponse("source corrupt", status_code=500)
        media = (media_types(digest) if media_types else None) or "application/octet-stream"
        return Response(content=data, media_type=media, headers={"Cache-Control": "no-store",
                                                                 "X-Content-Type-Options": "nosniff"})

    return app


class Running:
    """A source endpoint served in a background thread (tests, the example)."""

    def __init__(self, server, thread, port: int):
        self._server, self._thread, self.port = server, thread, port

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)


def serve_in_thread(app: FastAPI, host: str = "127.0.0.1", port: int = 0) -> Running:
    """Serve the app on host:port (0 = a free port) until `stop()`."""
    import threading
    import time
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("the source endpoint did not start")
        time.sleep(0.02)
    bound = server.servers[0].sockets[0].getsockname()[1]
    return Running(server, thread, bound)
