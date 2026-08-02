"""FastAPI application entry point.

Run with:
    uvicorn web.main:app --reload

Server-rendered Jinja2 pages rather than a JSON API + SPA: the whole product is
forms, tables and images, and one template layer is far less machinery than a
second build system would be.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import HTTPException as FastAPIHTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.sessions import SessionMiddleware

from web.config import settings
from web.database import init_database
from web.routers import admin, auth, dashboard, inspection, public, reports, review
from web.templating import templates

settings.validate()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Create the schema and data directories before serving the first request.

    Model weights are deliberately *not* loaded here: startup would block for
    seconds, and a deployment with no trained models should still serve the public
    pages. web.services.inference loads them on first use instead.
    """
    init_database()
    yield


app = FastAPI(
    title=f"{settings.app_name} — {settings.app_tagline}",
    description="Role-based surface inspection platform for steel manufacturing.",
    docs_url="/api/docs",
    redoc_url=None,
    lifespan=lifespan,
)

# Signed session cookie. https_only is off in development so the app works over
# plain http on localhost; in production the cookie must never travel in clear.
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.secret_key,
    session_cookie=settings.session_cookie,
    max_age=settings.session_max_age,
    same_site="lax",
    https_only=settings.is_production,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

app.include_router(public.router)
app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(inspection.router)
app.include_router(review.router)
app.include_router(reports.router)
app.include_router(admin.router)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> HTMLResponse:
    """Render friendly pages instead of raw JSON for browser navigation.

    A 303 carrying a Location header is how ``require_user`` asks for a redirect
    to the login form, preserving the originally requested path so the user lands
    where they meant to go after signing in.
    """
    if exc.status_code == status.HTTP_303_SEE_OTHER and exc.headers:
        location = exc.headers.get("Location", "/login")
        if location == "/login" and request.url.path not in ("/", "/login"):
            location = f"/login?next={request.url.path}"
        return RedirectResponse(location, status_code=status.HTTP_303_SEE_OTHER)

    if exc.status_code in (status.HTTP_403_FORBIDDEN, status.HTTP_404_NOT_FOUND):
        return templates.TemplateResponse(
            request,
            "error.html",
            {
                "status_code": exc.status_code,
                "title": "Access denied" if exc.status_code == 403 else "Not found",
                "message": exc.detail,
            },
            status_code=exc.status_code,
        )

    return templates.TemplateResponse(
        request,
        "error.html",
        {
            "status_code": exc.status_code,
            "title": "Something went wrong",
            "message": str(exc.detail),
        },
        status_code=exc.status_code,
    )


@app.exception_handler(FastAPIHTTPException)
async def fastapi_exception_handler(
    request: Request, exc: FastAPIHTTPException
) -> HTMLResponse:
    return await http_exception_handler(request, exc)


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"status": "ok"}
