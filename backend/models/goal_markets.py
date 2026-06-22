"""Derive every goals-based market from a Dixon-Coles score matrix."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

# Standard lines we price out of the box.
TOTAL_LINES = [0.5, 1.5, 2.5, 3.5, 4.5]
TEAM_TOTAL_LINES = [0.5, 1.5, 2.5]
HANDICAP_LINES = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]


def result_1x2(m: np.ndarray) -> Dict[str, float]:
    n = m.shape[0]
    home = away = draw = 0.0
    for x in range(n):
        for y in range(n):
            if x > y:
                home += m[x, y]
            elif x < y:
                away += m[x, y]
            else:
                draw += m[x, y]
    return {"home": float(home), "draw": float(draw), "away": float(away)}


def double_chance(m: np.ndarray) -> Dict[str, float]:
    r = result_1x2(m)
    return {
        "home_or_draw": r["home"] + r["draw"],
        "away_or_draw": r["away"] + r["draw"],
        "home_or_away": r["home"] + r["away"],
    }


def draw_no_bet(m: np.ndarray) -> Dict[str, float]:
    r = result_1x2(m)
    denom = r["home"] + r["away"]
    if denom <= 0:
        return {"home": 0.5, "away": 0.5}
    return {"home": r["home"] / denom, "away": r["away"] / denom}


def btts(m: np.ndarray) -> Dict[str, float]:
    yes = float(m[1:, 1:].sum())
    return {"yes": yes, "no": 1.0 - yes}


def totals(m: np.ndarray, lines: List[float] = TOTAL_LINES) -> Dict[str, Dict[str, float]]:
    n = m.shape[0]
    totgoals = np.add.outer(np.arange(n), np.arange(n))
    out: Dict[str, Dict[str, float]] = {}
    for line in lines:
        over = float(m[totgoals > line].sum())
        under = float(m[totgoals < line].sum())
        push = float(m[totgoals == line].sum()) if abs(line - round(line)) < 1e-9 else 0.0
        if push > 0:
            denom = over + under
            if denom > 0:
                over, under = over / denom, under / denom
        out[_fmt(line)] = {"over": over, "under": under, "push": push}
    return out


def team_totals(m: np.ndarray, side: str, lines: List[float] = TEAM_TOTAL_LINES) -> Dict[str, Dict[str, float]]:
    n = m.shape[0]
    axis_sum = m.sum(axis=1) if side == "home" else m.sum(axis=0)
    out: Dict[str, Dict[str, float]] = {}
    ks = np.arange(n)
    for line in lines:
        over = float(axis_sum[ks > line].sum())
        under = float(axis_sum[ks < line].sum())
        out[_fmt(line)] = {"over": over, "under": under, "push": 0.0}
    return out


def asian_handicap(m: np.ndarray, lines: List[float] = HANDICAP_LINES) -> Dict[str, Dict[str, float]]:
    """Asian handicap applied to the home team. Handles quarter lines by
    splitting the stake across the two adjacent half/whole lines."""
    out: Dict[str, Dict[str, float]] = {}
    for line in lines:
        out[_fmt_signed(line)] = _ah_single(m, line)
    return out


def _ah_single(m: np.ndarray, line: float) -> Dict[str, float]:
    # quarter line -> average of the two neighbouring lines
    if abs((line * 2) - round(line * 2)) > 1e-9:
        lo, hi = line - 0.25, line + 0.25
        a = _ah_single(m, lo)
        b = _ah_single(m, hi)
        return {
            "home": (a["home"] + b["home"]) / 2,
            "away": (a["away"] + b["away"]) / 2,
            "push": (a.get("push", 0.0) + b.get("push", 0.0)) / 2,
        }
    n = m.shape[0]
    diff = np.subtract.outer(np.arange(n), np.arange(n)).astype(float) + line
    home = float(m[diff > 0].sum())
    away = float(m[diff < 0].sum())
    push = float(m[np.abs(diff) < 1e-9].sum())
    if push > 0:  # whole-line push removes stake -> renormalise
        denom = home + away
        if denom > 0:
            home, away = home / denom, away / denom
    return {"home": home, "away": away, "push": push}


def correct_score(m: np.ndarray, top: int = 8) -> List[Dict[str, float]]:
    n = m.shape[0]
    scores = []
    for x in range(min(n, 6)):
        for y in range(min(n, 6)):
            scores.append({"score": f"{x}-{y}", "prob": float(m[x, y])})
    scores.sort(key=lambda s: s["prob"], reverse=True)
    return scores[:top]


def odd_even_goals(m: np.ndarray) -> Dict[str, float]:
    n = m.shape[0]
    totgoals = np.add.outer(np.arange(n), np.arange(n))
    odd = float(m[totgoals % 2 == 1].sum())
    return {"odd": odd, "even": 1.0 - odd}


def _fmt(line: float) -> str:
    return f"{line:g}"


def _fmt_signed(line: float) -> str:
    return f"{line:+g}"
