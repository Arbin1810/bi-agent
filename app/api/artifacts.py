"""
Artifact download endpoints (Phase C5).

    GET /api/v1/reports            -> list tenant's report files
    GET /api/v1/reports/{name}     -> download one report
    GET /api/v1/charts             -> list tenant's chart files
    GET /api/v1/charts/{name}      -> download one chart

Auth: Depends(get_current_tenant) — every request resolves the tenant
from the bearer key, and the filesystem root is registry.reports_dir(tenant_id)
or registry.charts_dir(tenant_id). Cross-tenant access is impossible
because the file simply doesn't exist at the resolved path.

Path-traversal defense is layered:
  1. Regex whitelist — filename must match ^[A-Za-z0-9._-]+$
  2. Resolved-path check — after Path.resolve(), the target must be
     inside the tenant dir. Catches symlinks and anything the regex
     might miss.
  3. Extension whitelist per endpoint — .md for reports, .png for
     charts (rejects HTML/SVG/JS that could be rendered)
"""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.api.auth import AuthError, get_current_tenant
from app.api.schemas import ArtifactListResponse, ArtifactMeta
from app.tenancy import registry

router = APIRouter(tags=["artifacts"])

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

_REPORT_EXTS = {".md"}
_CHART_EXTS = {".png"}

_CTYPE_BY_EXT = {
    ".md": "text/markdown; charset=utf-8",
    ".png": "image/png",
}


def _validate_name(name: str, allowed_exts: set[str]) -> str:
    """
    Reject traversal, null bytes, disallowed extensions, and anything
    that isn't a plain filename. Raises AuthError(400) on failure —
    the caller never sees which check failed (uniform error).
    """
    if not name or not _SAFE_NAME.match(name):
        raise AuthError("artifact_invalid_name", "Invalid artifact name", status=400)
    suffix = Path(name).suffix.lower()
    if suffix not in allowed_exts:
        raise AuthError(
            "artifact_unsupported_type",
            f"Unsupported artifact type: {suffix or '(none)'}",
            status=415,
        )
    return name


def _resolve_inside_dir(base: Path, name: str) -> Path:
    """
    Resolve base/name and verify it stays inside base. Raises
    AuthError(400) if not. Called after _validate_name so the regex
    already rejected obvious traversal — this catches symlinks and
    anything else.
    """
    target = (base / name).resolve()
    base_resolved = base.resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError:
        raise AuthError(
            "artifact_path_escape",
            "Path escapes tenant directory",
            status=400,
        )
    return target


def _list_dir(base: Path, allowed_exts: set[str], url_prefix: str) -> list[ArtifactMeta]:
    if not base.exists():
        return []
    items: list[ArtifactMeta] = []
    for p in sorted(base.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_file():
            continue
        if p.suffix.lower() not in allowed_exts:
            continue
        items.append(ArtifactMeta(
            name=p.name,
            size_bytes=p.stat().st_size,
            modified_at=p.stat().st_mtime,
            download_url=f"{url_prefix}/{p.name}",
        ))
    return items


def _paginate(items: list[ArtifactMeta], limit: int, offset: int) -> ArtifactListResponse:
    total = len(items)
    page = items[offset:offset + limit]
    return ArtifactListResponse(
        items=page,
        total=total,
        limit=limit,
        offset=offset,
    )


# ----------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------
@router.get("/reports", response_model=ArtifactListResponse)
def list_reports(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    tenant_id: str = Depends(get_current_tenant),
) -> ArtifactListResponse:
    base = registry.reports_dir(tenant_id)
    items = _list_dir(base, _REPORT_EXTS, "/api/v1/reports")
    return _paginate(items, limit, offset)


@router.get("/reports/{name}")
def download_report(
    name: str,
    tenant_id: str = Depends(get_current_tenant),
):
    _validate_name(name, _REPORT_EXTS)
    base = registry.reports_dir(tenant_id)
    target = _resolve_inside_dir(base, name)
    if not target.exists() or not target.is_file():
        raise AuthError("artifact_not_found", f"Report {name!r} not found", status=404)
    return FileResponse(
        path=str(target),
        media_type=_CTYPE_BY_EXT.get(target.suffix.lower(), "application/octet-stream"),
        filename=name,  # FastAPI sets Content-Disposition: attachment; filename="..."
    )


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------
@router.get("/charts", response_model=ArtifactListResponse)
def list_charts(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    tenant_id: str = Depends(get_current_tenant),
) -> ArtifactListResponse:
    base = registry.charts_dir(tenant_id)
    items = _list_dir(base, _CHART_EXTS, "/api/v1/charts")
    return _paginate(items, limit, offset)


@router.get("/charts/{name}")
def download_chart(
    name: str,
    tenant_id: str = Depends(get_current_tenant),
):
    _validate_name(name, _CHART_EXTS)
    base = registry.charts_dir(tenant_id)
    target = _resolve_inside_dir(base, name)
    if not target.exists() or not target.is_file():
        raise AuthError("artifact_not_found", f"Chart {name!r} not found", status=404)
    return FileResponse(
        path=str(target),
        media_type=_CTYPE_BY_EXT.get(target.suffix.lower(), "application/octet-stream"),
        filename=name,
    )