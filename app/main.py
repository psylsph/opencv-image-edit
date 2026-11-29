"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.api import (
    blur,
    faces,
    generate,
    health,
    inpaint,
    matte,
    models,
    presets,
    process,
    segment,
    tattoo,
)
from app.config import get_settings
from app.exceptions import AppError
from app.monitoring import metrics_response, start_metrics_server


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown hooks."""
    settings = get_settings()
    if settings.enable_metrics:
        start_metrics_server(settings.metrics_port)
    # Image generation (GPU builds only): fetch the weights now, so the first Generate doesn't wait ~16 GB.
    from app.models.imagegen import start_download

    start_download()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )

    # Exception handlers — return JSON instead of HTML
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "message": exc.message},
        )

    # API routes
    app.include_router(health.router)
    app.include_router(presets.router)
    app.include_router(process.router)
    app.include_router(inpaint.router)
    app.include_router(blur.router)
    app.include_router(segment.router)
    app.include_router(matte.router)
    app.include_router(faces.router)
    app.include_router(tattoo.router)
    app.include_router(models.router)
    app.include_router(generate.router)

    # Metrics
    @app.get("/metrics")
    def metrics():
        body, content_type = metrics_response()
        # Prometheus exposition format is plain text, NOT JSON — return the raw
        # bytes with the correct content type (previously this was wrapped in
        # JSONResponse, which quoted/escaped the text and broke scrapers).
        return Response(content=body, media_type=content_type)

    # Without a Cache-Control header Safari reuses its stored copy of the page and scripts for a long time (and
    # plain-http origins get no service worker), so a rebuilt app never reaches the phone. A plain ASGI middleware, not
    # @app.middleware("http"): that one wraps ``receive`` so endpoints can't see the client disconnect, and an abandoned
    # /process run then kept its place in the queue.
    app.add_middleware(RevalidateStatic)

    # Static files (web/) at root
    web_dir = Path(__file__).parent.parent / "web"
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


class RevalidateStatic:
    """Add ``Cache-Control: no-cache`` to successful non-API responses that don't set one."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].startswith(("/api/", "/metrics")):
            await self.app(scope, receive, send)
            return

        async def send_with_header(message):
            if message["type"] == "http.response.start" and message["status"] in (200, 304):
                headers = list(message.get("headers", []))
                if not any(k.lower() == b"cache-control" for k, _ in headers):
                    headers.append((b"cache-control", b"no-cache"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_header)


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        workers=1,
    )
