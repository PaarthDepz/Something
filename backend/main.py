"""FastAPI app: REST endpoints + serves the dashboard."""
from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .engine.builder import analyze_fixture, scan_value
from .providers.datahub import datahub

app = FastAPI(title="Football Bet Builder", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")


@app.get("/api/health")
def health():
    return {"status": "ok", "version": app.version, "data": datahub.status()}


@app.get("/api/config")
def config():
    return {
        "min_edge": settings.min_edge,
        "min_ev": settings.min_ev,
        "kelly_fraction": settings.kelly_fraction,
        "bankroll": settings.bankroll,
        "data": datahub.status(),
    }


@app.get("/api/leagues")
def leagues():
    return {"leagues": datahub.list_leagues()}


@app.get("/api/leagues/{league_id}/fixtures")
def fixtures(league_id: int):
    return {"league_id": league_id, "fixtures": datahub.list_fixtures(league_id)}


@app.get("/api/fixtures/{fixture_id}/analysis")
def fixture_analysis(fixture_id: int, bankroll: Optional[float] = Query(None)):
    fixture = datahub.get_fixture(fixture_id)
    if not fixture:
        raise HTTPException(status_code=404, detail="Fixture not found")
    return analyze_fixture(fixture, bankroll=bankroll)


@app.get("/api/leagues/{league_id}/value")
def league_value(league_id: int, max_fixtures: int = Query(12, ge=1, le=30),
                 bankroll: Optional[float] = Query(None)):
    return scan_value(league_id, max_fixtures=max_fixtures, bankroll=bankroll)


# ── static dashboard ────────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
