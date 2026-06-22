#!/usr/bin/env python3
"""Entry point: launch the Football Bet Builder dashboard + API.

Usage:
    python run.py            # serve on http://localhost:8000
    PORT=9000 python run.py  # custom port
"""
import os

import uvicorn

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("backend.main:app", host=host, port=port, reload=bool(os.getenv("RELOAD")))
